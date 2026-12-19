"""Stage B: continue from the stage-A checkpoint (never re-init) on B + pseudo labels + A replay.

Builds <data_dir>/B_mix:
  train = B train tiles (labels_pseudo if present) oversampled, plus a random --replay fraction of A train tiles
  val   = B val tiles + the same fraction of A val tiles

Usage: python src/train_B.py --weights runs/A/weights/best.pt --data_dir /kaggle/working/yolo --project runs --name B
"""
import argparse
import random
from collections import Counter
from pathlib import Path

import yaml

from common import YOLO_DIR, link, read_yolo_txt, seed_everything
from train_A import common_args, hyp, plan, train


def add(src_img, src_lbl, dst_dir, split, new_stem):
    link(src_img, dst_dir / "images" / split / f"{new_stem}{src_img.suffix}")
    lbl = dst_dir / "labels" / split / f"{new_stem}.txt"
    lbl.write_text(src_lbl.read_text() if src_lbl.exists() else "")


def build_mix(data_dir, replay, oversample, rare_thresh, seed):
    data_dir = Path(data_dir)
    a, b, mix = data_dir / "A", data_dir / "B", data_dir / "B_mix"
    lbl_b = "labels_pseudo" if (b / "labels_pseudo").exists() else "labels"
    print(f"B labels from: {lbl_b}")
    for split in ["train", "val"]:
        (mix / "images" / split).mkdir(parents=True, exist_ok=True)
        (mix / "labels" / split).mkdir(parents=True, exist_ok=True)
        for f in list((mix / "images" / split).iterdir()) + list((mix / "labels" / split).iterdir()):
            f.unlink()

    # few-shot class counts (classes 30-39) on B train, from the real GT labels
    counts = Counter()
    for p in (b / "labels" / "train").glob("*.txt"):
        counts.update(c for c, *_ in read_yolo_txt(p) if c >= 30)
    print("few-shot box counts:", dict(sorted(counts.items())))

    rng = random.Random(seed)
    n = Counter()
    for split in ["train", "val"]:
        for img in sorted((b / "images" / split).iterdir()):
            fs = {c for c, *_ in read_yolo_txt(b / "labels" / split / f"{img.stem}.txt") if c >= 30}
            reps = 1
            if split == "train" and fs:
                reps = oversample * (2 if min(counts[c] for c in fs) < rare_thresh else 1)
            for k in range(reps):
                add(img, b / lbl_b / split / f"{img.stem}.txt", mix, split, f"B__{img.stem}__{k}")
                n[f"B_{split}"] += 1
        a_imgs = sorted((a / "images" / split).iterdir())
        for img in rng.sample(a_imgs, int(round(len(a_imgs) * replay))):
            add(img, a / "labels" / split / f"{img.stem}.txt", mix, split, f"A__{img.stem}")
            n[f"A_{split}"] += 1
    print("B_mix tiles:", dict(n))

    cfg = yaml.safe_load((data_dir / "B.yaml").read_text())
    cfg["path"] = str(mix.resolve())
    (data_dir / "B_mix.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return data_dir / "B_mix.yaml"


def main():
    ap = argparse.ArgumentParser()
    common_args(ap, time_h=2.0, name="B")
    ap.add_argument("--weights", required=True, help="stage-A checkpoint (best.pt)")
    ap.add_argument("--data_dir", default=YOLO_DIR)
    ap.add_argument("--replay", type=float, default=0.25, help="fraction of A tiles replayed")
    ap.add_argument("--oversample", type=int, default=3, help="repeat factor for B tiles with few-shot labels")
    ap.add_argument("--rare_thresh", type=int, default=30, help="tiles with a class rarer than this repeat 2x more")
    ap.add_argument("--lr0", type=float, default=0.002)
    args = ap.parse_args()
    seed_everything(args.seed)
    assert args.weights.endswith(".pt"), "stage B must continue from the stage-A checkpoint"

    data = build_mix(args.data_dir, args.replay, args.oversample, args.rare_thresh, args.seed)
    train(args.weights, str(data), args.project, args.name, args.batch, resume=not args.no_resume,
          resume_from=args.resume_from, plan_hours=plan(args), optimizer="SGD", lr0=args.lr0, lrf=0.1, warmup_epochs=1,
          close_mosaic=2, **hyp(args))


if __name__ == "__main__":
    main()
