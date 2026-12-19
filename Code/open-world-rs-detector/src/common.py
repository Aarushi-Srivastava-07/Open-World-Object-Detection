"""Shared helpers: class list, image lookup, label IO, IoU."""
import csv
import json
import os
import random
from pathlib import Path

import numpy as np

DATA_ROOT = "/kaggle/input/datasets/mrithikakumar/rs-round1-jpg"  # class_list.csv, dataset_A/B, test/
YOLO_DIR = "/kaggle/working/yolo"  # writable: YOLO labels, symlinks, yamls
NC = 50  # fixed forever: 0-39 real classes, 40-49 spare slots for Round 2
IMG_EXTS = (".jpg", ".jpeg", ".tif", ".tiff", ".png")


def seed_everything(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def read_class_list(path):
    """Return {class_id: label} for the known classes (the 'unknown' row is skipped)."""
    classes = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            label = row["label"].strip()
            if label.lower() == "unknown":
                continue
            classes[int(row["class_id"])] = label
    return classes


def names50(class_list_path):
    """Names list of length NC for the dataset yaml."""
    classes = read_class_list(class_list_path)
    return [classes.get(i, f"spare_{i}") for i in range(NC)]


def find_images(img_dir):
    """Map tile_id (file stem) -> image path, for any supported extension."""
    out = {}
    for p in sorted(Path(img_dir).iterdir()):
        if p.suffix.lower() in IMG_EXTS:
            out.setdefault(p.stem, p)
    return out


def read_tile_ids(tiles_csv):
    with open(tiles_csv, newline="", encoding="utf-8-sig") as f:
        return [row["tile_id"].strip() for row in csv.DictReader(f)]


def load_label_json(path):
    """Return (tile_id, w, h, [(class_id, label, x1, y1, x2, y2), ...]) with boxes clipped to the tile."""
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    w, h = int(d.get("width", 1024)), int(d.get("height", 1024))
    assert d.get("bbox_format", "xyxy") == "xyxy", f"unexpected bbox_format in {path}"
    anns = []
    for a in d.get("annotations") or []:
        x1, y1, x2, y2 = (float(v) for v in a["bbox"])
        x1, x2 = max(0.0, min(x1, x2)), min(float(w), max(x1, x2))
        y1, y2 = max(0.0, min(y1, y2)), min(float(h), max(y1, y2))
        if x2 - x1 < 1 or y2 - y1 < 1:
            continue
        anns.append((int(a["class_id"]), str(a.get("label", "")), x1, y1, x2, y2))
    return str(d.get("tile_id", Path(path).stem)), w, h, anns


def write_yolo_txt(path, anns, w, h):
    lines = []
    for c, _, x1, y1, x2, y2 in anns:
        lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


def read_yolo_txt(path, w=1024, h=1024):
    """Return list of (class_id, x1, y1, x2, y2) in pixels."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        v = line.split()
        if len(v) != 5:
            continue
        c, cx, cy, bw, bh = int(v[0]), *map(float, v[1:])
        out.append((c, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return out


def link(src, dst):
    """Symlink dst -> src (copy if symlinks are not allowed, e.g. Windows without dev mode)."""
    src, dst = Path(src).resolve(), Path(dst)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        import shutil
        shutil.copyfile(src, dst)


def iou_matrix(a, b):
    """IoU between boxes a (N,4) and b (M,4), xyxy."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)
