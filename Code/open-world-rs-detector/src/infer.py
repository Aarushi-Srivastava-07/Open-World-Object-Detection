"""Deterministic test-set prediction -> submission CSV (works on .jpg and original .tif tiles).

.tif/.tiff tiles get the same in-memory JPEG q95 round-trip the Kaggle JPGs were made with (see owod.load_image),
so predictions on the original .tif equal those on the Kaggle .jpg.

Usage:
  python src/infer.py --weights final_model.pt --test_dir <round1>/test --config configs/infer.yaml --out submission.csv
  (--test_dir holds tiles.csv and images/; class_list.csv and validate_predictions.py are read from its parent.
   --images / --tiles / --class_list / --validator override those paths.)
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

import yaml

from common import DATA_ROOT, find_images, read_class_list, read_tile_ids
from owod import DEFAULT_CFG, predict_raw, to_rows

HEADER = ["image_id", "class_name", "score", "xmin", "ymin", "xmax", "ymax"]


def load_cfg(path):
    cfg = dict(DEFAULT_CFG)
    if path and Path(path).exists():
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--test_dir", default=f"{DATA_ROOT}/test")
    ap.add_argument("--images", default=None, help="image folder (default: <test_dir>/images); .jpg or .tif")
    ap.add_argument("--tiles", default=None, help="tiles.csv (default: <test_dir>/tiles.csv)")
    ap.add_argument("--class_list", default=None, help="default: <test_dir>/../class_list.csv")
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "configs" / "infer.yaml"))
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--validator", default=None, help="default: <test_dir>/../validate_predictions.py")
    ap.add_argument("--validator_classes", nargs="+", default=None,
                    help="class list file(s) given to the validator (default: --class_list); Round 2 may need two")
    ap.add_argument("--allow_missing", action="store_true",
                    help="skip tiles listed in tiles.csv that have no image (local sample only)")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    test_dir = Path(args.test_dir)
    class_list = Path(args.class_list or test_dir.parent / "class_list.csv")
    names = read_class_list(class_list)
    cfg = load_cfg(args.config)
    print("config:", cfg)

    images = find_images(Path(args.images) if args.images else test_dir / "images")
    tiles_csv = Path(args.tiles) if args.tiles else test_dir / "tiles.csv"
    tile_ids = read_tile_ids(tiles_csv) if tiles_csv.exists() else sorted(images)
    missing = [t for t in tile_ids if t not in images]
    if missing and not args.allow_missing:
        sys.exit(f"ERROR: {len(missing)} tiles in tiles.csv have no image, e.g. {missing[:5]}")
    if missing:
        print(f"WARNING: skipping {len(missing)} tiles without an image")
        tile_ids = [t for t in tile_ids if t in images]
    paths = [images[t] for t in tile_ids]
    print(f"{len(paths)} test tiles")

    raw = predict_raw(args.weights, paths, cfg, device=args.device)
    n_rows, n_unk = 0, 0
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for tid, p in zip(tile_ids, paths):
            for name, s, x1, y1, x2, y2 in to_rows(*raw[str(p)], names, cfg):
                w.writerow([tid, name, f"{s:.6f}", f"{x1:.2f}", f"{y1:.2f}", f"{x2:.2f}", f"{y2:.2f}"])
                n_rows += 1
                n_unk += name == "unknown"
    print(f"wrote {out}: {n_rows} rows, {n_unk} unknown")
    if n_unk == 0:
        print("WARNING: zero unknown predictions -> OE would be 0", file=sys.stderr)

    validator = Path(args.validator or test_dir.parent / "validate_predictions.py")
    if validator.exists():
        vcls = [Path(c) for c in args.validator_classes] if args.validator_classes else [class_list]
        cmd = [sys.executable, str(validator.resolve()), str(out.resolve()), "--tiles", str(tiles_csv.resolve()),
               "--classes", *(str(c.resolve()) for c in vcls)]
        print("running:", " ".join(cmd))
        r = subprocess.run(cmd, cwd=validator.parent)
        if r.returncode != 0:
            sys.exit(f"VALIDATION FAILED (exit {r.returncode})")
    else:
        print(f"validator not found at {validator}; skipped")


if __name__ == "__main__":
    main()
