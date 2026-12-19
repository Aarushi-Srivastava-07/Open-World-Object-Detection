"""Local replica of the metric (mAP_K, U-Rec, U-Prec, U-F1, OE) on a val split + search of the unknown post-processing.

Use the pseudo-unknown split (A_pu: 3 base classes held out as 'unknown') with the model trained on A_pu.yaml.
Raw predictions are computed once and cached (--raw_cache), so the search only re-runs the post-processing.

Search = coordinate descent (deterministic): starting from --config, each parameter group is grid-searched in turn
with the others fixed, a value is taken only if it strictly improves OE, and the passes repeat (--rounds).
Groups: unknown band (lo, hi) / keep_below_known / dense-class exclusion / min size / max size /
agnostic NMS among unknowns / overlap with knowns / top-k unknowns per image.
The best config is saved to --save (configs/infer.yaml).

Usage: python src/score.py --weights /kaggle/working/runs/A_pu/weights/best.pt --raw_cache /kaggle/working/raw_A_pu.pkl
"""
import argparse
import csv
import json
import pickle
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from common import DATA_ROOT, YOLO_DIR, read_class_list
from infer import load_cfg
from owod import assign_rows, evaluate, post_rows, predict_raw

ROOT = Path(__file__).resolve().parent.parent
STAGE1 = ("unk_lo", "unk_hi", "keep_below_known", "unk_exclude_classes")
_G = {}


def _init(raw, gt, names):
    _G.update(raw=raw, gt=gt, names=names, key=None, rows=None)


def score_cfg(cfg, keep_matches=False):
    """OE etc. for one config; stage-1 rows are cached per process for the last stage-1 key."""
    key = json.dumps([cfg[k] for k in STAGE1])
    if _G["key"] != key:
        _G["rows"] = {p: assign_rows(*r, _G["names"], cfg) for p, r in _G["raw"].items()}
        _G["key"] = key
    preds = []
    for p, rows in _G["rows"].items():
        tid = Path(p).stem
        preds += [(tid, *row) for row in post_rows(rows, cfg)]
    res = evaluate(preds, _G["gt"])
    if not keep_matches:
        res.pop("unk_matched")
        res.pop("per_class_AP")
    return res


def fmt(r):
    return (f"OE={r['OE']:.3f} mAP_K={r['mAP_K']:.4f} U_F1={r['U_F1']:.4f} "
            f"U_Rec={r['U_Rec']:.4f} U_Prec={r['U_Prec']:.4f} n_unk_pred={r['n_unk_pred']}")


def short(c):
    keys = ["unk_lo", "unk_hi", "keep_below_known", "unk_exclude_classes", "unk_min_size", "unk_max_size",
            "unk_nms_iou", "unk_known_iou", "unk_topk"]
    return " ".join(f"{k.replace('unk_', '')}={c[k]}" for k in keys)


def size_stats(gt):
    """Percentiles of sqrt(box area) for known and unknown GT."""
    out = {}
    for kind in ("known", "unknown"):
        s = np.array([np.sqrt((g[4] - g[2]) * (g[5] - g[3])) for g in gt if (g[1] == "unknown") == (kind == "unknown")])
        if len(s):
            out[kind] = {f"p{q}": round(float(np.percentile(s, q)), 1) for q in (1, 5, 10, 25, 50, 75, 90, 95, 99)}
    return out


def load_gt(path):
    with open(path, encoding="utf-8") as f:
        return [(r["image_id"], r["class_name"], *(float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")))
                for r in csv.DictReader(f)]


def unknown_tags(data_dir, split, gt):
    """Original class name of every unknown GT box (A_pu val_gt.csv rows align 1:1 with A val_gt.csv rows)."""
    full = Path(data_dir) / "A" / "val_gt.csv"
    if split != "A_pu" or not full.exists():
        return None
    ref = load_gt(full)
    if len(ref) != len(gt) or any(a[0] != b[0] or a[2:] != b[2:] for a, b in zip(ref, gt)):
        print("WARNING: A and A_pu val_gt.csv do not align; skipping per-class unknown recall")
        return None
    tags = {}
    for a, b in zip(ref, gt):
        if b[1] == "unknown":
            tags.setdefault(b[0], []).append(a[1])
    return tags


def per_class_recall(matched, tags):
    hit, tot = {}, {}
    for img, names in tags.items():
        m = matched.get(img, np.zeros(len(names), bool))
        for n, ok in zip(names, m):
            tot[n] = tot.get(n, 0) + 1
            hit[n] = hit.get(n, 0) + int(ok)
    return {n: (hit[n] / tot[n], hit[n], tot[n]) for n in sorted(tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="needed only if --raw_cache does not exist yet")
    ap.add_argument("--data_dir", default=YOLO_DIR)
    ap.add_argument("--split", default="A_pu")
    ap.add_argument("--class_list", default=f"{DATA_ROOT}/class_list.csv")
    ap.add_argument("--config", default=str(ROOT / "configs" / "infer.yaml"), help="starting point")
    ap.add_argument("--save", default=str(ROOT / "configs" / "infer.yaml"), help="'' to not save")
    ap.add_argument("--raw_cache", default=None, help="pickle of raw predictions (reused if it exists)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--jobs", type=int, default=4, help="parallel worker processes (Kaggle: 4 CPUs)")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--no_search", action="store_true", help="only score --config")
    ap.add_argument("--lo", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2])
    ap.add_argument("--hi", type=float, nargs="+", default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5])
    ap.add_argument("--dense_classes", type=int, nargs="*", default=[28, 29])
    ap.add_argument("--topk", type=int, nargs="+", default=[0, 1, 3, 5, 10, 20, 50])
    ap.add_argument("--known_iou", type=float, nargs="+", default=[1.0, 0.5, 0.4, 0.3, 0.2, 0.1])
    ap.add_argument("--unk_nms", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.3])
    args = ap.parse_args()

    names = read_class_list(args.class_list)
    cfg = load_cfg(args.config)
    d = Path(args.data_dir) / args.split
    paths = [Path(p) for p in (d / "val_images.txt").read_text().split()]
    gt = load_gt(d / "val_gt.csv")
    print(f"{len(paths)} val tiles, {len(gt)} GT boxes ({sum(g[1] == 'unknown' for g in gt)} unknown)")

    if args.raw_cache and Path(args.raw_cache).exists():
        raw = pickle.loads(Path(args.raw_cache).read_bytes())
        print(f"loaded raw predictions for {len(raw)} tiles from {args.raw_cache}")
    else:
        assert args.weights, "--weights is required when there is no raw cache"
        raw = predict_raw(args.weights, paths, cfg, device=args.device)
        if args.raw_cache:
            Path(args.raw_cache).write_bytes(pickle.dumps(raw))
    stems = {p.stem for p in paths}
    raw = {k: v for k, v in sorted(raw.items()) if Path(k).stem in stems}  # fixed order, val tiles only
    if not raw:
        raise SystemExit("raw cache has no val tiles of this split")
    if any(len(v[1]) and v[1].min() < cfg["conf_min"] - 1e-9 for v in raw.values()):
        print("note: raw cache holds boxes below conf_min; they are used as cached")

    st = size_stats(gt)
    print("GT sqrt(area) px:", json.dumps(st))
    k = st.get("known", {})
    min_sizes = sorted({0.0, *(k.get(q, 0.0) for q in ("p1", "p5", "p10", "p25"))})
    max_sizes = [0.0] + sorted({k[q] for q in ("p75", "p90", "p95", "p99") if q in k}, reverse=True)

    _init(raw, gt, names)
    pool = Pool(args.jobs, _init, (raw, gt, names)) if args.jobs > 1 else None
    run = (lambda cs: pool.map(score_cfg, cs, chunksize=1)) if pool else (lambda cs: [score_cfg(c) for c in cs])

    best_c = cfg
    best_r = run([cfg])[0]
    print("start:", fmt(best_r), "|", short(best_c))

    groups = [
        ("band", lambda c: [dict(c, unk_lo=lo, unk_hi=hi) for lo in args.lo for hi in args.hi if lo < hi]),
        ("keep_below", lambda c: [dict(c, keep_below_known=v) for v in (True, False)]),
        ("dense_excl", lambda c: [dict(c, unk_exclude_classes=v) for v in ([], list(args.dense_classes))]),
        ("min_size", lambda c: [dict(c, unk_min_size=v) for v in min_sizes]),
        ("max_size", lambda c: [dict(c, unk_max_size=v) for v in max_sizes]),
        ("unk_nms", lambda c: [dict(c, unk_nms_iou=v) for v in args.unk_nms]),
        ("known_iou", lambda c: [dict(c, unk_known_iou=v) for v in args.known_iou]),
        ("topk", lambda c: [dict(c, unk_topk=v) for v in args.topk]),
    ]
    for rnd in range(0 if args.no_search else args.rounds):
        improved = False
        for name, gen in groups:
            # stage-1 groups first-sorted so each worker rebuilds its cache as rarely as possible
            cands = gen(best_c)
            res = run(cands)
            order = sorted(range(len(cands)), key=lambda i: -res[i]["OE"])
            i = order[0]
            print(f"[round {rnd + 1}] {name:10s} best {fmt(res[i])} | {short(cands[i])}")
            if res[i]["OE"] > best_r["OE"] + 1e-9:
                best_c, best_r, improved = cands[i], res[i], True
        if not improved:
            break
    if pool:
        pool.close()
        pool.join()

    final = score_cfg(best_c, keep_matches=True)
    print("BEST:", fmt(final))
    print("     ", short(best_c))
    tags = unknown_tags(args.data_dir, args.split, gt)
    if tags:
        print("unknown recall per held-out class:")
        for n, (r, h, t) in per_class_recall(final["unk_matched"], tags).items():
            print(f"  {n}: {r:.4f} ({h}/{t})")
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save).write_text(yaml.safe_dump(best_c, sort_keys=False))
        print("saved", args.save)


if __name__ == "__main__":
    main()
