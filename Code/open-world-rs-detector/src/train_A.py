"""Stage A: train YOLOv8s from scratch (random init, nc=50) on dataset A.

Usage (Kaggle, both T4s in parallel):
  python src/train_A.py --data /kaggle/working/yolo/A.yaml    --device 0 --time 6    # submission lineage (all 30 classes)
  python src/train_A.py --data /kaggle/working/yolo/A_pu.yaml --device 1 --time 4.5  # tuning proxy only (12/24/27 held out)
Resume after a crash / new session: rerun the same command (resumes from <project>/<name>/weights/last.pt);
in a new Kaggle session pass --resume_from /kaggle/input/<prev-output>/runs/A/weights/last.pt.
"""
import argparse
import gc
import shutil
import sys
from pathlib import Path

from common import YOLO_DIR, seed_everything


def no_download_guard():
    """Disable the AMP self-check: it downloads a pretrained yolo*n.pt, which the rules forbid."""
    import ultralytics.engine.trainer as tr
    from ultralytics.utils import SETTINGS
    tr.check_amp = lambda *a, **k: True
    # no telemetry / third-party loggers
    SETTINGS.update(sync=False, wandb=False, mlflow=False, clearml=False, comet=False, dvc=False, raytune=False)


def pt_files():
    """All .pt files in places ultralytics could download to."""
    from ultralytics.utils import SETTINGS
    dirs = [Path.cwd(), Path(SETTINGS.get("weights_dir", "weights"))]
    return {p.resolve() for d in dirs if d.exists() for p in d.glob("*.pt")}


def is_oom(e):
    # DDP (device=0,1) runs in a subprocess: an OOM there surfaces only as CalledProcessError
    return ("out of memory" in str(e).lower() or type(e).__name__ in ("OutOfMemoryError", "CalledProcessError"))


def finished(ckpt):
    """ultralytics stores epoch=-1 in a checkpoint once training has completed."""
    import torch
    return torch.load(ckpt, map_location="cpu", weights_only=False).get("epoch", -1) == -1


def epoch_stats(plan_hours, fraction):
    """Callbacks printing per-epoch train/val time, peak GPU memory, RAM, and how many full-data epochs fit."""
    import time

    import psutil
    import torch

    t = {}

    def start(tr):
        t["start"] = time.time()
        if torch.cuda.is_available() and tr.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(tr.device)

    def train_end(tr):
        t["train"] = time.time() - t["start"]
        t["val_start"] = time.time()

    def fit_end(tr):
        tr_s, val_s = t.get("train", 0.0), time.time() - t.get("val_start", time.time())
        full = tr_s / fraction + val_s  # one epoch on 100% of the training tiles
        gpu = (torch.cuda.max_memory_reserved(tr.device) / 1e9
               if torch.cuda.is_available() and tr.device.type == "cuda" else 0.0)
        vm = psutil.virtual_memory()
        rss = psutil.Process().memory_info().rss / 1e9
        msg = (f"[epoch-stats] epoch {tr.epoch + 1}: train {tr_s:.0f}s val {val_s:.0f}s | gpu_peak {gpu:.1f}GB | "
               f"ram proc {rss:.1f}GB, system used {vm.used / 1e9:.1f}/{vm.total / 1e9:.1f}GB")
        if fraction < 1:
            msg += f" | est. full-data epoch {full:.0f}s"
        for h in plan_hours:
            msg += f" | {h:g}h cap -> ~{h * 3600 / max(full, 1e-9):.1f} epochs"
        print(msg, flush=True)

    return {"on_train_epoch_start": start, "on_train_epoch_end": train_end, "on_fit_epoch_end": fit_end}


def train(model_src, data, project, name, batch, resume=True, resume_from=None, plan_hours=(), callbacks=None, **kw):
    """Train with resume; on OOM resume from last.pt with a smaller batch. model_src: 'yolov8s.yaml' or a checkpoint path."""
    import torch
    from ultralytics import YOLO

    no_download_guard()
    before = pt_files()
    project = str(Path(project).resolve())  # ultralytics mangles relative paths like ../runs
    run = Path(project) / name
    last = run / "weights" / "last.pt"
    if resume_from and not last.exists():
        last.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(resume_from, last)
        print(f"copied {resume_from} -> {last}")

    if resume and last.exists() and finished(last):
        print(f"{run} already finished; nothing to do (use --no_resume to retrain)")
    else:
        if not resume and run.exists():
            shutil.rmtree(run)  # --no_resume: start clean
        # resumable overrides (ultralytics only accepts these on resume; time is kept so the cap stays the same)
        res_kw = {k: kw[k] for k in ("device", "workers", "time") if k in kw}
        while True:
            model = None
            try:
                if last.exists() and not finished(last):
                    print(f"resuming from {last} with batch={batch}")
                    model = YOLO(str(last))
                    for k, f in epoch_stats(plan_hours, 1.0).items():
                        model.add_callback(k, f)
                    model.train(resume=True, batch=batch, **res_kw)
                else:
                    model = YOLO(model_src)
                    for k, f in epoch_stats(plan_hours, kw.get("fraction", 1.0)).items():
                        model.add_callback(k, f)
                    for k, f in (callbacks or {}).items():
                        model.add_callback(k, f)
                    model.train(data=data, project=project, name=name, exist_ok=True, batch=batch, **kw)
                break
            except Exception as e:
                if not is_oom(e) or batch <= 2:
                    raise
                old, batch = batch, max(2, batch * 2 // 3)  # 8->5, 6->4, 4->2
                print(f"OOM at batch={old} -> resuming from last.pt (if saved) with batch={batch}", flush=True)
            # outside the except block so the traceback no longer pins GPU tensors
            del model
            gc.collect()
            torch.cuda.empty_cache()

    new = pt_files() - before
    if new:
        print("WARNING: unexpected .pt files appeared (possible weight download):", new, file=sys.stderr)
    else:
        print("check: no external weights were downloaded")
    return run


def common_args(ap, time_h, name=None):
    ap.add_argument("--data", default=None, help="dataset yaml (default: <yolo>/A.yaml)")
    ap.add_argument("--project", default="/kaggle/working/runs")
    ap.add_argument("--name", default=name, help="run name (default: data yaml stem, e.g. A or A_pu)")
    ap.add_argument("--time", type=float, default=time_h, help="hours cap (ultralytics adapts epochs)")
    ap.add_argument("--epochs", type=int, default=300, help="upper bound; --time usually ends training first")
    ap.add_argument("--batch", type=int, default=6, help="total batch; 6 per T4 at 1024 (8 peaks ~15.4GB of 16GB)")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="0", help="0 | 1 | 0,1 (DDP, then --batch 12) | cpu")
    ap.add_argument("--workers", type=int, default=2, help="2 per process when two runs share Kaggle's 4 CPUs")
    ap.add_argument("--cache", default="false",
                    help="false (default: A at 1024 needs ~30GB RAM per process) | ram | disk")
    ap.add_argument("--fraction", type=float, default=1.0, help="fraction of train tiles (smoke test: 0.1)")
    ap.add_argument("--plan_hours", type=float, nargs="*", default=None,
                    help="print how many full-data epochs fit in these caps (default: --time)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume_from", default=None)
    ap.add_argument("--no_resume", action="store_true")


def hyp(args):
    cache = False if str(args.cache).lower() in ("false", "none", "0") else args.cache
    return dict(fraction=args.fraction, epochs=args.epochs, time=args.time if args.time > 0 else None, imgsz=args.imgsz, device=args.device,
                workers=args.workers, cache=cache, seed=args.seed, deterministic=True, amp=True, save_period=5,
                plots=True, val=True, max_det=1000,  # dense tiles: val keeps up to 1000 boxes
                # aerial imagery: no canonical orientation; keep objects from shrinking too much
                flipud=0.5, fliplr=0.5, scale=0.3, mosaic=1.0, mixup=0.0)


def plan(args):
    return args.plan_hours if args.plan_hours is not None else ([args.time] if args.time > 0 else [])


def main():
    ap = argparse.ArgumentParser()
    common_args(ap, time_h=6.0)
    ap.add_argument("--model", default="yolov8s.yaml")
    args = ap.parse_args()
    args.data = args.data or f"{YOLO_DIR}/A.yaml"
    args.name = args.name or Path(args.data).stem  # A -> submission lineage, A_pu -> tuning proxy only
    seed_everything(args.seed)
    assert args.model.endswith(".yaml"), "stage A must start from a yaml (random init)"
    train(args.model, args.data, args.project, args.name, args.batch, resume=not args.no_resume,
          resume_from=args.resume_from, plan_hours=plan(args), pretrained=False, **hyp(args))


if __name__ == "__main__":
    main()
