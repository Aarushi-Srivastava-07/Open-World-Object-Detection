"""Pseudo-label the unlabelled base-class (0-29) objects in dataset B with the stage-A model.

Writes <data>/B/labels_pseudo/{train,val}/*.txt = B ground truth + confident base-class predictions
that do not overlap any B GT box.

Usage: python src/pseudo_B.py --weights runs/A/weights/best.pt --data_dir /kaggle/working/yolo
"""
import argparse
from pathlib import Path

import numpy as np

from common import YOLO_DIR, iou_matrix, read_yolo_txt, write_yolo_txt
from owod import DEFAULT_CFG, predict_raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data_dir", default=YOLO_DIR)
    ap.add_argument("--conf", type=float, default=0.5, help="min score for a pseudo-label")
    ap.add_argument("--overlap_iou", type=float, default=0.3, help="drop pseudo boxes overlapping GT at IoU >= this")
    ap.add_argument("--n_base", type=int, default=30)
    ap.add_argument("--max_det", type=int, default=1000)
    ap.add_argument("--device", default=None, help="single device, e.g. 0")
    args = ap.parse_args()

    b = Path(args.data_dir) / "B"
    cfg = dict(DEFAULT_CFG, conf_min=args.conf, max_det=args.max_det)
    total, tiles_with, n_tiles, n_empty = 0, 0, 0, 0
    for split in ["train", "val"]:
        imgs = sorted(p for p in (b / "images" / split).iterdir())  # every B tile, incl. empty-GT ones
        out_dir = b / "labels_pseudo" / split
        out_dir.mkdir(parents=True, exist_ok=True)
        raw = predict_raw(args.weights, imgs, cfg, device=args.device)
        for p in imgs:
            boxes, conf, cls, (h, w) = raw[str(p)]
            gt = read_yolo_txt(b / "labels" / split / f"{p.stem}.txt", w, h)
            n_tiles += 1
            n_empty += not gt
            keep = (cls < args.n_base) & (conf >= args.conf)
            if gt and keep.any():
                ov = iou_matrix(boxes, np.array([g[1:] for g in gt])).max(1)
                keep &= ov < args.overlap_iou
            pseudo = [(int(c), "", *bx) for bx, c in zip(boxes[keep], cls[keep])]
            total += len(pseudo)
            tiles_with += bool(pseudo)
            write_yolo_txt(out_dir / f"{p.stem}.txt", [(c, "", *bx) for c, *bx in gt] + pseudo, w, h)
    print(f"processed {n_tiles} B tiles ({n_empty} with empty GT)")
    print(f"pseudo-labels: {total} boxes on {tiles_with} tiles (conf>={args.conf}, max_det={args.max_det})")


if __name__ == "__main__":
    main()
