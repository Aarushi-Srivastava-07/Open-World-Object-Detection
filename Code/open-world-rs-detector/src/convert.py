"""Convert round1 JSON labels to a YOLO dataset layout.

Creates under --out:
  A/, B/          images/{train,val} (symlinks) + labels/{train,val} (YOLO txt)
  A_pu/           same images as A, but --n_holdout base classes stripped from labels
                  (pseudo-unknown split for tuning unknown detection)
  A.yaml, B.yaml, A_pu.yaml   (nc=50, names 0-39 from class_list.csv, 40-49 spare_*)
  {A,B,A_pu}/val_gt.csv       image_id,class_name,xmin,ymin,xmax,ymax (A_pu: held-out -> "unknown")
  {A,B,A_pu}/val_images.txt   val image paths (original files), used by score.py
  A_pu/holdout.json

Usage: python src/convert.py   (defaults: --root DATA_ROOT --out /kaggle/working/yolo)
"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from common import DATA_ROOT, NC, YOLO_DIR, find_images, link, load_label_json, names50, read_class_list, write_yolo_txt


def split_ids(ids, val_frac, seed):
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n_val = max(1, int(round(len(ids) * val_frac)))
    return sorted(ids[n_val:]), sorted(ids[:n_val])


def write_split(out_dir, split, ids, labels, images, drop=frozenset(), unknown=frozenset(), classes=None):
    (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    gt_rows = []
    for tid in ids:
        src = images[tid]
        link(src, out_dir / "images" / split / src.name)
        w, h, anns = labels[tid]
        write_yolo_txt(out_dir / "labels" / split / f"{src.stem}.txt", [a for a in anns if a[0] not in drop], w, h)
        if split == "val":
            for c, _, x1, y1, x2, y2 in anns:
                name = "unknown" if c in unknown else classes[c]
                gt_rows.append([tid, name, x1, y1, x2, y2])
    if split == "val":
        with open(out_dir / "val_gt.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
            w.writerows(gt_rows)
        (out_dir / "val_images.txt").write_text("\n".join(str(images[t]) for t in ids) + "\n")


def write_yaml(path, ds_dir, names):
    cfg = {"path": str(ds_dir.resolve()), "train": "images/train", "val": "images/val", "nc": NC,
           "names": {i: n for i, n in enumerate(names)}}
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))


def load_dataset(ds_root, classes):
    images = find_images(ds_root / "images")
    labels, missing, bad = {}, 0, Counter()
    for jp in sorted((ds_root / "labels").glob("*.json")):
        tid, w, h, anns = load_label_json(jp)
        stem = jp.stem
        if stem not in images:
            missing += 1
            continue
        for c, lab, *_ in anns:
            if c not in classes or (lab and lab != classes[c]):
                bad[(c, lab)] += 1
        labels[stem] = (w, h, [a for a in anns if a[0] in classes])
    if missing:
        print(f"  WARNING {ds_root.name}: {missing} label files without an image")
    no_json = [s for s in images if s not in labels]
    if no_json:  # keep them as empty tiles (e.g. B tiles still get pseudo-labelled)
        print(f"  WARNING {ds_root.name}: {len(no_json)} images without a label json -> kept as empty tiles")
        for s in no_json:
            labels[s] = (1024, 1024, [])
    if bad:
        print(f"  WARNING {ds_root.name}: class_id/label mismatches {dict(bad)}")
    return labels, images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DATA_ROOT)
    ap.add_argument("--out", default=YOLO_DIR)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_holdout", type=int, default=3)
    ap.add_argument("--holdout", type=int, nargs="*", default=None, help="explicit held-out base class ids")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    classes = read_class_list(root / "class_list.csv")
    names = names50(root / "class_list.csv")
    print(f"{len(classes)} known classes; nc={NC}")

    stats = {}
    for name in ["A", "B"]:
        labels, images = load_dataset(root / f"dataset_{name}", classes)
        train, val = split_ids(labels, args.val_frac, args.seed)
        for split, ids in [("train", train), ("val", val)]:
            write_split(out / name, split, ids, labels, images, classes=classes)
        write_yaml(out / f"{name}.yaml", out / name, names)
        cnt = Counter(a[0] for _, _, anns in labels.values() for a in anns)
        empty = sum(1 for _, _, anns in labels.values() if not anns)
        per_tile = np.array([len(anns) for _, _, anns in labels.values()])
        dens = dict(max=int(per_tile.max()), p99=float(np.percentile(per_tile, 99)),
                    p95=float(np.percentile(per_tile, 95)), mean=float(per_tile.mean()),
                    tiles_over_1000=int((per_tile > 1000).sum()), tiles_over_300=int((per_tile > 300).sum()))
        stats[name] = dict(train=len(train), val=len(val), empty=empty, boxes=sum(cnt.values()), density=dens,
                           per_class=dict(sorted(cnt.items())))
        print(f"{name}: train={len(train)} val={len(val)} empty_tiles={empty} boxes={sum(cnt.values())}")
        print(f"   boxes/tile: max={dens['max']} p99={dens['p99']:.0f} p95={dens['p95']:.0f} mean={dens['mean']:.1f} "
              f"tiles>300={dens['tiles_over_300']} tiles>1000={dens['tiles_over_1000']}")
        print(f"   per class: {dict(sorted(cnt.items()))}")
        if name == "A":
            a_labels, a_images, a_train, a_val = labels, images, train, val

    # Pseudo-unknown split: same A split, held-out base classes removed from labels, kept as "unknown" in val GT.
    base = sorted(c for c in classes if c < 30)
    holdout = args.holdout if args.holdout else sorted(random.Random(args.seed).sample(base, args.n_holdout))
    hold = frozenset(holdout)
    for split, ids in [("train", a_train), ("val", a_val)]:
        write_split(out / "A_pu", split, ids, a_labels, a_images, drop=hold, unknown=hold, classes=classes)
    write_yaml(out / "A_pu.yaml", out / "A_pu", names)
    (out / "A_pu" / "holdout.json").write_text(json.dumps({"holdout": holdout, "labels": [classes[c] for c in holdout]}))
    print(f"A_pu: held-out classes {holdout} -> {[classes[c] for c in holdout]}")
    stats["holdout"] = holdout
    (out / "stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
