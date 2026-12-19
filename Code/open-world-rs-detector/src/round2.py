"""Round 2: continue the verified Round 1 checkpoint on Round 2 data and predict the Round 2 test set.

The Round 1 checkpoint (nc=50) is only COPIED into <work>/ckpt and read; it is never modified. Training always starts
from that copy (never re-init). The 10 new Round 2 labels go to the reserved slots 40-49.

Steps (python src/round2.py <step> [args]; 'all' runs them in order). Each step is timed into <work>/timings.json.
  classes   check the Round 2 class list against Round 1 (prints a diff, fails loudly), map new labels -> 40-49,
            copy the Round 1 checkpoint
  prepare   Round 1 A/B -> YOLO (convert.py) and Round 2 JSON -> YOLO (same logic, seeded 90/10 split)
  fallback  valid CSV from the UNCHANGED Round 1 model (no new classes) as a safety net; run it on the free GPU
  pseudo    Round 1 model pseudo-labels classes 0-39 on Round 2 tiles and B tiles (conf >= 0.5, IoU < 0.3 with GT)
  train     from the Round 1 checkpoint on Round 2 (+ pseudo labels, new-class tiles oversampled) + replay of A/B,
            SGD low LR, no warmup, --time cap (default 3 h), save_period 5, OOM -> resume at a smaller batch
  tune      keep the tuned Round 1 unknown config; check each new class on Round 2 val and add it to
            unk_exclude_classes if its in-band boxes are more often right than an unknown is
  infer     infer.py on the Round 2 test images twice + validator (Round 2 class list) + byte-identical check
  package   <work>/submit_r2/: submission.csv, final_model_r2.pt, infer.yaml, data.yaml, class_map.csv, logs

--rehearsal builds a FAKE Round 2 from Round 1 data (B tiles of classes 30-39 relabelled as 10 "new" classes,
all other boxes dropped as unlabelled; A tiles as the test set) under a scratch folder
(default /kaggle/working/r2_rehearsal), to test every step end to end and time it. Its weights and CSV are never
used for submission (marker file; a real run refuses a rehearsal work dir).

Usage (Kaggle):
  python src/round2.py all --ckpt <r1>/final_model.pt --r2_root <round2 data root>
  python src/round2.py all --rehearsal --ckpt <r1>/final_model.pt --time 0.25
"""
import argparse
import csv
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from common import (DATA_ROOT, NC, find_images, iou_matrix, link, load_label_json, read_class_list, read_tile_ids,
                    read_yolo_txt, seed_everything, write_yolo_txt)
from convert import split_ids, write_split, write_yaml
from infer import load_cfg
from owod import DEFAULT_CFG, greedy_tp, evaluate, predict_raw, to_rows
from score import load_gt
from train_A import common_args, hyp, train

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
R2_ROOT = "/kaggle/input/datasets/mrithikakumar/rs-round2-jpg"
WORK = "/kaggle/working/r2"
REHEARSAL_WORK = "/kaggle/working/r2_rehearsal"
N_OLD = 40
NEW_SLOTS = list(range(40, NC))
MARKER = "REHEARSAL_DO_NOT_SUBMIT.txt"
STEPS = ["classes", "prepare", "fallback", "pseudo", "train", "tune", "infer", "package"]


class Paths:
    def __init__(self, work):
        w = self.work = Path(work).resolve()
        self.ckpt = w / "ckpt" / "r1_final_model.pt"   # read-only copy of the Round 1 checkpoint
        self.lineage = w / "ckpt" / "lineage.json"
        self.meta = w / "classes.json"
        self.class_map = w / "class_map.csv"           # internal: slot id -> label (0-49) + unknown
        self.yolo = w / "yolo"
        self.r1 = self.yolo / "r1"                     # convert.py output for Round 1 (A, B)
        self.r2 = self.yolo / "R2"
        self.mix = self.yolo / "R2_mix"
        self.runs = w / "runs"
        self.best = self.runs / "R2" / "weights" / "best.pt"
        self.cfg = w / "infer_r2.yaml"
        self.submit = w / ("submit_r2_REHEARSAL" if (w / MARKER).exists() else "submit_r2")
        self.fake = w / "fake_r2"


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sh(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run([str(c) for c in cmd])
    if r.returncode != 0:
        sys.exit(f"FAILED (exit {r.returncode}): {cmd[1] if len(cmd) > 1 else cmd[0]}")


# ---------------------------------------------------------------- step: classes

def read_list_strict(path):
    """[(class_id, label)] of a class list in the Round 1 format (header exactly class_id,label)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    header = [h.strip() for h in rows[0]] if rows else []
    if header != ["class_id", "label"]:
        sys.exit(f"CLASS LIST FORMAT ERROR {path}: header {header}, Round 1 format is ['class_id', 'label']")
    out = []
    for i, r in enumerate(rows[1:], 2):
        if not any(x.strip() for x in r):
            continue
        if len(r) != 2 or not r[0].strip().isdigit() or not r[1].strip():
            sys.exit(f"CLASS LIST FORMAT ERROR {path} line {i}: {r} (expected <int>,<label>)")
        out.append((int(r[0]), r[1].strip()))
    return out


def map_classes(r1_list, r2_lists):
    """Compare the Round 2 class list(s) with Round 1, print the diff, map the new labels to slots 40-49."""
    r1 = {lab: cid for cid, lab in read_list_strict(r1_list) if lab.lower() != "unknown"}
    errors, seen = [], {}
    for p in r2_lists:
        for cid, lab in read_list_strict(p):
            if lab in seen and seen[lab] != cid:
                errors.append(f"label {lab} has two ids: {seen[lab]} and {cid}")
            seen[lab] = cid
    has_unknown = any(lab.lower() == "unknown" for lab in seen)
    r2 = {lab: cid for lab, cid in seen.items() if lab.lower() != "unknown"}
    dup = [c for c, n in Counter(r2.values()).items() if n > 1]
    old = {lab: cid for lab, cid in r2.items() if lab in r1}
    new = {lab: cid for lab, cid in r2.items() if lab not in r1}
    missing = sorted((lab for lab in r1 if lab not in r2), key=r1.get)
    moved = {lab: (r1[lab], cid) for lab, cid in old.items() if cid != r1[lab]}

    print(f"Round 1 list: {len(r1)} known classes (ids {min(r1.values())}-{max(r1.values())})")
    print(f"Round 2 list(s) {[str(p) for p in r2_lists]}: {len(r2)} known labels, unknown row: {has_unknown}")
    print("diff vs Round 1:")
    print(f"  same label + id : {len(old) - len(moved)}")
    print(f"  missing in R2   : {len(missing)} {missing[:10]}{' ...' if len(missing) > 10 else ''}")
    print(f"  id changed      : {len(moved)} {moved}")
    print(f"  new labels      : {len(new)} {dict(sorted(new.items(), key=lambda kv: kv[1]))}")
    if dup:
        errors.append(f"duplicate class ids in Round 2 list: {dup}")
    if old and missing:
        errors.append(f"Round 2 list has some Round 1 labels but not all ({len(missing)} missing)")
    if moved:
        errors.append(f"Round 1 labels changed id: {moved}")
    if not new:
        errors.append("no new labels found")
    if len(new) > len(NEW_SLOTS):
        errors.append(f"{len(new)} new labels but only {len(NEW_SLOTS)} spare slots (40-49)")
    low = {lab: cid for lab, cid in new.items() if cid < N_OLD}
    if low:
        errors.append(f"new labels use ids < {N_OLD} (Round 1 range): {low}")
    if errors:
        for e in errors:
            print("ERROR:", e)
        sys.exit("CLASS LIST CHECK FAILED: the Round 2 class list differs from the Round 1 format (see diff above)")
    if len(new) < len(NEW_SLOTS):
        print(f"WARNING: only {len(new)} new labels (expected {len(NEW_SLOTS)}); remaining slots stay spare")
    if not has_unknown:
        print("WARNING: no 'unknown' row in the Round 2 class list(s)")

    order = sorted(new, key=lambda lab: (new[lab], lab))
    if all(new[lab] in NEW_SLOTS for lab in order):
        slot = {lab: new[lab] for lab in order}
        print("new labels already use ids 40-49: slot = id")
    else:
        slot = {lab: NEW_SLOTS[i] for i, lab in enumerate(order)}
        print("new labels REMAPPED by (id, label) order:", {lab: f"{new[lab]} -> {slot[lab]}" for lab in order})
    slots = {cid: lab for lab, cid in r1.items()} | {s: lab for lab, s in slot.items()}
    id2slot = {cid: cid for cid in old.values()} | {new[lab]: slot[lab] for lab in order}
    vcls = [str(p) for p in r2_lists] if old else [str(r1_list)] + [str(p) for p in r2_lists]
    return dict(slots={int(k): v for k, v in sorted(slots.items())}, new_slots=sorted(slot.values()),
                id2slot={int(k): v for k, v in id2slot.items()}, label2slot={**r1, **slot},
                validator_classes=vcls, r2_new_ids={lab: new[lab] for lab in order})


def step_classes(p, a):
    if a.rehearsal and p.work.exists() and any(p.work.iterdir()) and not (p.work / MARKER).exists():
        sys.exit(f"{p.work} holds a real run; use another --work for the rehearsal")
    p.work.mkdir(parents=True, exist_ok=True)
    if a.rehearsal:
        (p.work / MARKER).write_text("Rehearsal outputs (fake Round 2 built from Round 1 data). Never submit.\n")
        p.submit = p.work / "submit_r2_REHEARSAL"
        build_fake_r2(Path(a.r1_root), p.fake, a.rehearsal_per_class, a.rehearsal_test, a.seed)
    meta = map_classes(Path(a.r1_root) / "class_list.csv", r2_class_lists(a, p))
    p.meta.write_text(json.dumps(meta, indent=1))
    with open(p.class_map, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "label"])
        w.writerows(sorted(meta["slots"].items()))
        w.writerow([NC, "unknown"])
    print(f"wrote {p.meta} and {p.class_map}: slots {meta['new_slots'][0]}-{meta['new_slots'][-1]} = "
          f"{[meta['slots'][s] for s in meta['new_slots']]}")

    # copy (never move or modify) the Round 1 checkpoint and record its md5 for the lineage check
    src = Path(a.ckpt)
    if not src.exists():
        sys.exit(f"Round 1 checkpoint not found: {src}")
    if "r2_rehearsal" in str(src.resolve()) or (src.resolve().parent / MARKER).exists():
        sys.exit("refusing a rehearsal checkpoint as the Round 1 checkpoint")
    src_md5 = md5(src)
    if not p.ckpt.exists() or md5(p.ckpt) != src_md5:
        p.ckpt.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, p.ckpt)
    import torch
    ck = torch.load(p.ckpt, map_location="cpu", weights_only=False)
    model = ck.get("ema") if ck.get("ema") is not None else ck.get("model")
    nc = int(model.yaml.get("nc", -1)) if hasattr(model, "yaml") else -1
    if nc != NC:
        sys.exit(f"Round 1 checkpoint has nc={nc}, expected {NC}")
    p.lineage.write_text(json.dumps({"r1_checkpoint": str(src.resolve()), "r1_md5": src_md5, "nc": nc}, indent=1))
    print(f"Round 1 checkpoint copied: {src} (md5 {src_md5}, nc={nc}) -> {p.ckpt}")


def r2_class_lists(a, p):
    if a.rehearsal:
        return [p.fake / "class_list.csv"]
    return [Path(x) for x in a.r2_class_list] if a.r2_class_list else [Path(a.r2_root) / "class_list.csv"]


def r2_root(a, p):
    return p.fake if a.rehearsal else Path(a.r2_root)


def load_meta(p):
    if not p.meta.exists():
        sys.exit(f"{p.meta} missing: run the 'classes' step first")
    m = json.loads(p.meta.read_text())
    m["slots"] = {int(k): v for k, v in m["slots"].items()}
    m["id2slot"] = {int(k): v for k, v in m["id2slot"].items()}
    return m


def check_ckpt(p):
    """The Round 1 copy must still be byte-identical to the verified checkpoint."""
    lin = json.loads(p.lineage.read_text())
    if md5(p.ckpt) != lin["r1_md5"]:
        sys.exit(f"{p.ckpt} changed (md5 != {lin['r1_md5']}): rerun the 'classes' step")
    return lin


# ---------------------------------------------------------------- rehearsal: fake Round 2 from Round 1 data

def build_fake_r2(r1_root, fake, per_class, n_test, seed):
    """B tiles with classes 30-39 -> 'new' classes 40-49 (only those boxes kept: everything else is unlabelled,
    like Round 2); a sample of A tiles -> test set. Images are symlinks to the Round 1 files."""
    classes = read_class_list(r1_root / "class_list.csv")
    if fake.exists():
        shutil.rmtree(fake)
    for d in ["dataset_R2/images", "dataset_R2/labels", "test/images"]:
        (fake / d).mkdir(parents=True)
    new_lab = {c: f"rh{c - 30}_{classes[c]}" for c in range(30, 40)}
    with open(fake / "class_list.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class_id", "label"])
        w.writerows([(c, classes[c]) for c in sorted(classes)] + [(c + 10, new_lab[c]) for c in range(30, 40)])
        w.writerow([NC, "unknown"])
    shutil.copyfile(r1_root / "validate_predictions.py", fake / "validate_predictions.py")

    rng = random.Random(seed)
    b_imgs = find_images(r1_root / "dataset_B" / "images")
    anns = {}
    for jp in sorted((r1_root / "dataset_B" / "labels").glob("*.json")):
        if jp.stem in b_imgs:
            anns[jp.stem] = load_label_json(jp)
    chosen = set()
    fs_tiles = sorted(t for t, (_, _, _, an) in anns.items() if any(30 <= x[0] < 40 for x in an))
    for c in range(30, 40):
        tiles = sorted(t for t, (_, _, _, an) in anns.items() if any(x[0] == c for x in an))
        rng.shuffle(tiles)
        chosen |= set(tiles[:per_class])
    # the other B tiles with classes 30-39: held-out eval set for the "new" classes (never trained on, never replayed)
    eval_tiles = [t for t in fs_tiles if t not in chosen]
    with open(fake / "eval_gt.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "class_name", "xmin", "ymin", "xmax", "ymax"])
        for t in eval_tiles:
            w.writerows([t, new_lab[x[0]], *x[2:]] for x in anns[t][3] if 30 <= x[0] < 40)
    (fake / "eval_images.txt").write_text("\n".join(str(b_imgs[t]) for t in eval_tiles) + "\n")
    with open(fake / "dataset_R2" / "tiles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "width", "height"])
        for t in sorted(chosen):
            tid, wd, ht, an = anns[t]
            link(b_imgs[t], fake / "dataset_R2" / "images" / b_imgs[t].name)
            keep = [{"label": new_lab[x[0]], "class_id": x[0] + 10, "obj_id": i, "bbox": list(x[2:])}
                    for i, x in enumerate(an) if 30 <= x[0] < 40]
            (fake / "dataset_R2" / "labels" / f"{t}.json").write_text(json.dumps(
                {"tile_id": tid, "width": wd, "height": ht, "bbox_format": "xyxy", "annotations": keep}))
            w.writerow([t, wd, ht])

    a_imgs = find_images(r1_root / "dataset_A" / "images")
    test = sorted(rng.sample(sorted(a_imgs), min(n_test, len(a_imgs))))
    with open(fake / "test" / "tiles.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tile_id", "width", "height"])
        for t in test:
            jp = r1_root / "dataset_A" / "labels" / f"{t}.json"
            wd, ht = (load_label_json(jp)[1:3] if jp.exists() else (1024, 1024))
            link(a_imgs[t], fake / "test" / "images" / a_imgs[t].name)
            w.writerow([t, wd, ht])
    (fake / "rehearsal.json").write_text(json.dumps({"b_tiles_used_as_r2": sorted(chosen),
                                                     "b_tiles_with_30_39": fs_tiles, "test_tiles": len(test)}))
    print(f"REHEARSAL fake Round 2 at {fake}: {len(chosen)} train tiles (B, classes 30-39 -> 40-49), "
          f"{len(eval_tiles)} held-out eval tiles, {len(test)} test tiles (A)")


REHEARSAL_DROP = frozenset(range(30, 40))  # rehearsal: the old ids of the fake new classes, removed from all labels


def drop_classes(a):
    return REHEARSAL_DROP if a.rehearsal else frozenset()


# ---------------------------------------------------------------- step: prepare

def find_train_dirs(root, names):
    if names:
        dirs = [root / n for n in names]
    else:
        dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and d.name != "test" and (d / "images").is_dir()
                and d.name not in ("dataset_A", "dataset_B")]
    for d in dirs:
        if not (d / "images").is_dir():
            sys.exit(f"no images/ in {d}")
    if not dirs:
        sys.exit(f"no Round 2 training folders (with images/) under {root}; pass --r2_train")
    print("Round 2 training folders:", [d.name for d in dirs])
    return dirs


def load_r2(dirs, meta):
    labels, images, drop, no_json, mismatch = {}, {}, Counter(), 0, 0
    for d in dirs:
        jsons = {jp.stem: jp for jp in (d / "labels").glob("*.json")} if (d / "labels").is_dir() else {}
        for stem, img in find_images(d / "images").items():
            if stem in images:
                sys.exit(f"duplicate tile id {stem} in {d} and {images[stem].parent.parent}")
            if stem in jsons:
                _, w, h, anns = load_label_json(jsons[stem])
            else:
                w, h, anns, no_json = 1024, 1024, [], no_json + 1
            out = []
            for c, lab, *box in anns:
                s = meta["label2slot"].get(lab) if lab else meta["id2slot"].get(c)
                if lab and s is not None and meta["id2slot"].get(c, s) != s:
                    mismatch += 1  # the label wins
                if s is None:
                    drop[f"{c}:{lab}"] += 1
                    continue
                out.append((s, lab, *box))
            labels[stem], images[stem] = (w, h, out), img
    if no_json:
        print(f"  {no_json} Round 2 images without a label json -> empty tiles (pseudo-labelled later)")
    if mismatch:
        print(f"  WARNING: {mismatch} boxes whose class_id disagrees with the label (label used)")
    if drop:
        print(f"  dropped boxes with labels outside the class list (e.g. unknown): {dict(drop)}")
    return labels, images


def step_prepare(p, a):
    meta = load_meta(p)
    sh([sys.executable, SRC / "convert.py", "--root", a.r1_root, "--out", p.r1, "--seed", a.seed])
    labels, images = load_r2(find_train_dirs(r2_root(a, p), a.r2_train), meta)
    train_ids, val_ids = split_ids(labels, a.val_frac, a.seed)
    new = set(meta["new_slots"])
    # a new class must keep at least one train tile: move its val tiles to train if it has none
    for c in sorted(new):
        has = lambda t: any(x[0] == c for x in labels[t][2])
        if not any(has(t) for t in train_ids) and any(has(t) for t in val_ids):
            mv = [t for t in val_ids if has(t)]
            train_ids, val_ids = sorted(train_ids + mv), [t for t in val_ids if t not in mv]
            print(f"  class {c}: no train tile -> moved {len(mv)} val tiles to train")
    if p.r2.exists():
        shutil.rmtree(p.r2)
    for split, ids in [("train", train_ids), ("val", val_ids)]:
        write_split(p.r2, split, ids, labels, images, classes=meta["slots"])
    names = [meta["slots"].get(i, f"spare_{i}") for i in range(NC)]
    write_yaml(p.yolo / "R2.yaml", p.r2, names)
    cnt = {s: Counter() for s in ("train", "val")}
    for s, ids in [("train", train_ids), ("val", val_ids)]:
        for t in ids:
            cnt[s].update(x[0] for x in labels[t][2])
    empty = sum(1 for _, _, an in labels.values() if not an)
    print(f"R2: train={len(train_ids)} val={len(val_ids)} empty_tiles={empty} "
          f"boxes={sum(cnt['train'].values()) + sum(cnt['val'].values())}")
    print("  new-class boxes train:", {c: cnt["train"][c] for c in sorted(new)})
    print("  new-class boxes val  :", {c: cnt["val"][c] for c in sorted(new)})
    other = {c: n for c, n in (cnt["train"] + cnt["val"]).items() if c not in new}
    if other:
        print("  Round 1 classes labelled in R2:", dict(sorted(other.items())))


# ---------------------------------------------------------------- step: pseudo

def pseudo_dir(weights, ds, split, conf, overlap_iou, max_det, device, drop=frozenset()):
    """GT + confident Round 1 class (0-39, minus drop) predictions not overlapping any GT box -> ds/labels_pseudo/split.
    GT boxes of the drop classes are removed too."""
    imgs = sorted((ds / "images" / split).iterdir())
    out_dir = ds / "labels_pseudo" / split
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = predict_raw(weights, imgs, dict(DEFAULT_CFG, conf_min=conf, max_det=max_det), device=device)
    n = 0
    for img in imgs:
        boxes, sc, cls, (h, w) = raw[str(img)]
        gt = [g for g in read_yolo_txt(ds / "labels" / split / f"{img.stem}.txt", w, h) if g[0] not in drop]
        keep = (cls < N_OLD) & (sc >= conf) & ~np.isin(cls, list(drop))
        if gt and keep.any():
            keep &= iou_matrix(boxes, np.array([g[1:] for g in gt])).max(1) < overlap_iou
        ps = [(int(c), "", *bx) for bx, c in zip(boxes[keep], cls[keep])]
        n += len(ps)
        write_yolo_txt(out_dir / f"{img.stem}.txt", [(c, "", *bx) for c, *bx in gt] + ps, w, h)
    print(f"  {ds.name}/{split}: {len(imgs)} tiles, {n} pseudo boxes")
    return len(imgs), n


def step_pseudo(p, a):
    check_ckpt(p)
    for ds in (p.r2, p.r1 / "B"):  # Round 2 tiles + B tiles (B replay uses these labels)
        for split in ("train", "val"):
            pseudo_dir(p.ckpt, ds, split, a.pseudo_conf, a.overlap_iou, 1000, a.device, drop_classes(a))


# ---------------------------------------------------------------- step: train

def add(img, lbl, mix, split, stem, drop=frozenset()):
    link(img, mix / "images" / split / f"{stem}{img.suffix}")
    lines = lbl.read_text().splitlines() if lbl.exists() else []
    lines = [ln for ln in lines if ln.split() and int(ln.split()[0]) not in drop]
    (mix / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))


def build_mix(p, a, meta):
    mix, new = p.mix, set(meta["new_slots"])
    if mix.exists():
        shutil.rmtree(mix)
    for split in ("train", "val"):
        (mix / "images" / split).mkdir(parents=True)
        (mix / "labels" / split).mkdir(parents=True)
    exclude_b, drop = set(), drop_classes(a)
    if a.rehearsal:  # no B tile with the fake new classes is replayed (fake Round 2 + held-out eval tiles)
        exclude_b = set(json.loads((p.fake / "rehearsal.json").read_text())["b_tiles_with_30_39"])
    counts = Counter()
    for f in (p.r2 / "labels" / "train").glob("*.txt"):
        counts.update(c for c, *_ in read_yolo_txt(f) if c in new)
    print("new-class box counts (R2 train):", {c: counts[c] for c in sorted(new)})

    rng, n = random.Random(a.seed), Counter()
    for split in ("train", "val"):
        lbl_dir = p.r2 / ("labels_pseudo" if (p.r2 / "labels_pseudo" / split).exists() else "labels") / split
        for img in sorted((p.r2 / "images" / split).iterdir()):
            cs = {c for c, *_ in read_yolo_txt(p.r2 / "labels" / split / f"{img.stem}.txt") if c in new}
            reps = 1
            if split == "train" and cs:
                reps = a.oversample * (2 if min(counts[c] for c in cs) < a.rare_thresh else 1)
            for k in range(reps):
                add(img, lbl_dir / f"{img.stem}.txt", mix, split, f"R2__{img.stem}__{k}", drop)
                n[f"R2_{split}"] += 1
        frac = a.replay if split == "train" else a.val_replay
        for name, lbl in (("A", "labels"), ("B", "labels_pseudo")):
            ds = p.r1 / name
            lbl = lbl if (ds / lbl / split).exists() else "labels"
            imgs = [i for i in sorted((ds / "images" / split).iterdir()) if i.stem not in exclude_b]
            for img in rng.sample(imgs, int(round(len(imgs) * frac))):
                add(img, ds / lbl / split / f"{img.stem}.txt", mix, split, f"{name}__{img.stem}", drop)
                n[f"{name}_{split}"] += 1
    print("R2_mix tiles:", dict(n), f"| classes removed from all labels: {sorted(drop)}" if drop else "")
    cfg = yaml.safe_load((p.yolo / "R2.yaml").read_text())
    cfg["path"] = str(mix)
    (p.yolo / "R2_mix.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p.yolo / "R2_mix.yaml"


def keep_all_head_rows():
    """ultralytics 8.4 remaps cls-head rows by class NAME when names differ; renaming slots 40-49 would then leave
    those 10 rows freshly initialised. Disable the remap so every tensor is copied 1:1 from the checkpoint."""
    import ultralytics.nn.tasks as t
    for obj in vars(t).values():
        if isinstance(obj, type) and "_remap_cls_by_names" in vars(obj):
            obj._remap_cls_by_names = lambda self, *args, **kw: 0


def same_as_ckpt(ckpt):
    """on_train_start callback: before the first step, the model must equal the Round 1 checkpoint tensor for tensor."""
    import torch

    def check(tr):
        if tr.start_epoch > 0:  # resumed run: weights come from last.pt
            return
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        src = (ck.get("ema") if ck.get("ema") is not None else ck["model"]).float().state_dict()
        dst = tr.model.module.state_dict() if hasattr(tr.model, "module") else tr.model.state_dict()
        bad = [k for k, v in src.items() if k not in dst or dst[k].shape != v.shape
               or not torch.equal(dst[k].detach().cpu().float(), v)]
        if bad or len(src) != len(dst):
            raise RuntimeError(f"model differs from the Round 1 checkpoint in {len(bad)} tensors, e.g. {bad[:3]}")
        print(f"check: all {len(src)} tensors equal the Round 1 checkpoint at start (no re-init)", flush=True)

    return check


def step_train(p, a):
    meta = load_meta(p)
    check_ckpt(p)
    data = build_mix(p, a, meta)
    keep_all_head_rows()
    extra = {}
    if a.freeze_backbone:  # head-only: freeze every layer before the Detect layer
        import torch
        ck = torch.load(p.ckpt, map_location="cpu", weights_only=False)
        layers = (ck.get("ema") if ck.get("ema") is not None else ck["model"]).model
        det = next(i for i, m in enumerate(layers) if type(m).__name__ == "Detect")
        extra = dict(freeze=det)
        print(f"freeze_backbone: layers 0-{det - 1} frozen, only Detect (layer {det}) trains, lr0 {a.lr0}", flush=True)
    train(str(p.ckpt), str(data), str(p.runs), "R2", a.batch, resume=not a.no_resume, resume_from=a.resume_from,
          plan_hours=[a.time] if a.time > 0 else [], callbacks={"on_train_start": same_as_ckpt(p.ckpt)},
          optimizer="SGD", lr0=a.lr0, lrf=0.1, momentum=0.9, warmup_epochs=0, close_mosaic=2, **extra, **hyp(a))
    if not p.best.exists():
        sys.exit(f"training produced no {p.best}")
    check_ckpt(p)  # the Round 1 copy is untouched


# ---------------------------------------------------------------- step: tune

def at_conf(raw, thr):
    """raw predictions restricted to score >= thr (= predicting at thr: NMS is per class, top-k by score)."""
    out = {}
    for k, (b, s, c, hw) in raw.items():
        m = s >= thr
        out[k] = (b[m], s[m], c[m], hw)
    return out


def new_class_report(raw, gt, names, new, cfg):
    """Per new class: AP50 (R1 config), raw preds with score >= unk_hi and in [unk_lo, unk_hi) and how many of
    each match a GT box (IoU >= 0.5)."""
    lo, hi = cfg["unk_lo"], cfg["unk_hi"]
    gts = {}
    for img, name, *box in gt:
        gts.setdefault(name, {}).setdefault(img, []).append(box)
    rows = [(Path(k).stem, *r) for k, v in raw.items() for r in to_rows(*v, names, cfg)]
    aps = evaluate(rows, gt)["per_class_AP"]
    out, n_band = {}, 0
    for c in new:
        g = {k: np.array(v) for k, v in gts.get(names[c], {}).items()}
        pr = [(Path(k).stem, s, list(b)) for k, (bx, sc, cl, _) in raw.items() for b, s, k2 in zip(bx, sc, cl) if k2 == c]
        hi_p = [x for x in pr if x[1] >= hi]
        band = [x for x in pr if lo <= x[1] < hi]
        tp = lambda ps: int(greedy_tp(ps, g)[0].sum()) if ps else 0
        out[c] = dict(gt=sum(len(v) for v in g.values()), ap50=aps.get(names[c]), hi=len(hi_p), hi_tp=tp(hi_p),
                      band=len(band), band_tp=tp(band), below=len(pr) - len(hi_p) - len(band))
        n_band += len(band)
    return out, n_band


def step_tune(p, a):
    """Keeps the tuned Round 1 unknown config (re-tuning would need a held-out proxy model trained through Round 2 too:
    hours; re-scoring the cached Round 1 A_pu predictions returns the same config). Checks the new classes: per-class
    AP50, score >= unk_hi vs in the unknown band. If the band turns new-class boxes into 'unknown', the new classes are
    exempted (unk_exclude_classes: they stay known at any score >= conf_min); --exempt_new on/off forces it."""
    meta = load_meta(p)
    cfg = load_cfg(a.r1_cfg)
    names, new = meta["slots"], meta["new_slots"]
    paths = [Path(x) for x in (p.r2 / "val_images.txt").read_text().split()]
    gt = load_gt(p.r2 / "val_gt.csv")
    sets = "R2 val"
    if a.rehearsal and (p.fake / "eval_gt.csv").exists():  # + held-out B tiles of the fake new classes
        paths += [Path(x) for x in (p.fake / "eval_images.txt").read_text().split()]
        gt += load_gt(p.fake / "eval_gt.csv")
        sets += " + rehearsal held-out tiles"
    floor = dict(low_conf_classes=list(new), low_conf_min=a.new_floor) if a.new_floor > 0 else {}
    raw = predict_raw(p.best, paths, dict(cfg, **floor), device=a.device)  # at the floor; no-floor rows use >= conf_min
    rep, n_band = new_class_report(at_conf(raw, cfg["conf_min"]), gt, names, new, cfg)
    lo, hi = cfg["unk_lo"], cfg["unk_hi"]
    print(f"new classes on {sets} ({len(paths)} tiles), R1 config (unknown band [{lo}, {hi})):")
    print(f"  {'slot':>4} {'label':<20} {'GT':>4} {'AP50':>6} | {'>=' + str(hi):>7} {'TP':>4} | "
          f"{'band':>5} {'TP':>4} | {'<' + str(lo):>6}")
    for c, r in rep.items():
        ap = "  n/a" if r["ap50"] is None else f"{r['ap50']:.3f}"
        print(f"  {c:>4} {names[c]:<20} {r['gt']:>4} {ap:>6} | {r['hi']:>7} {r['hi_tp']:>4} | "
              f"{r['band']:>5} {r['band_tp']:>4} | {r['below']:>6}")
    aps = [r["ap50"] for r in rep.values() if r["ap50"] is not None]
    print(f"  mean new-class AP50 (R1 config): {np.mean(aps) if aps else 0:.4f} over {len(aps)} classes with GT")

    exempt = a.exempt_new == "on" or (a.exempt_new == "auto" and n_band > 0)
    excl = set(cfg["unk_exclude_classes"] or []) | (set(new) if exempt else set())
    new_cfg = dict(cfg, unk_exclude_classes=sorted(excl), **floor)
    print(f"unknown band holds {n_band} new-class boxes -> "
          f"{'EXEMPT slots 40-49 from unknown conversion' if exempt else 'no exemption'} (--exempt_new {a.exempt_new})")
    if exempt or floor:
        rep2, _ = new_class_report(raw, gt, names, new, new_cfg)
        aps2 = [r["ap50"] for r in rep2.values() if r["ap50"] is not None]
        print(f"  mean new-class AP50 with exemption/floor {a.new_floor if floor else 'off'}: {np.mean(aps2) if aps2 else 0:.4f} | per class "
              f"{({names[c]: round(r['ap50'], 3) for c, r in rep2.items() if r['ap50'] is not None})}")

    # effect on the test set: rows per config
    td = test_dir(a, p)
    imgs = find_images(td / "images")
    tiles = [t for t in read_tile_ids(td / "tiles.csv") if t in imgs] if (td / "tiles.csv").exists() else sorted(imgs)
    raw_t = predict_raw(p.best, [imgs[t] for t in tiles], dict(cfg, **floor), device=a.device)
    nn = {names[s] for s in new}
    for tag, c, rt in (("R1 config", cfg, at_conf(raw_t, cfg["conf_min"])), ("final config", new_cfg, raw_t)):
        rows = [r for v in rt.values() for r in to_rows(*v, names, c)]
        print(f"  test ({len(tiles)} tiles) {tag}: {len(rows)} rows, {sum(r[0] in nn for r in rows)} new-class rows, "
              f"{sum(r[0] == 'unknown' for r in rows)} unknown")
    p.cfg.write_text("# Round 1 tuned unknown config; new classes checked on Round 2 val (src/round2.py tune)\n"
                     + yaml.safe_dump(new_cfg, sort_keys=False))
    print(f"saved {p.cfg}: unk_exclude_classes={new_cfg['unk_exclude_classes']}")


# ---------------------------------------------------------------- steps: fallback / infer / package

def test_dir(a, p):
    return Path(a.r2_test) if a.r2_test and not a.rehearsal else r2_root(a, p) / "test"


def infer_cmd(p, a, meta, weights, cfg, out):
    root = r2_root(a, p)
    test = test_dir(a, p)
    validator = root / "validate_predictions.py"
    if not validator.exists():
        validator = Path(a.r1_root) / "validate_predictions.py"
        print(f"WARNING: no validator in {root}; using the Round 1 validator {validator}")
    cmd = [sys.executable, SRC / "infer.py", "--weights", weights, "--test_dir", test, "--class_list", p.class_map,
           "--validator_classes", *meta["validator_classes"], "--validator", validator, "--config", cfg,
           "--out", out, "--device", a.infer_device or a.device]
    return cmd + (["--allow_missing"] if a.allow_missing else [])


def csv_stats(path):
    with open(path, encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    n = Counter(x["image_id"] for x in r)
    return dict(rows=len(r), unknown=sum(x["class_name"] == "unknown" for x in r), images=len(n),
                max_rows_per_image=max(n.values()) if n else 0, per_class=Counter(x["class_name"] for x in r))


def step_fallback(p, a):
    """Safety net: the unchanged Round 1 model + tuned Round 1 config on the Round 2 test set (valid CSV, but it
    never predicts the new classes). Run on the free GPU while training."""
    meta = load_meta(p)
    check_ckpt(p)
    out = p.work / "fallback" / "submission_fallback_r1model.csv"
    sh(infer_cmd(p, a, meta, p.ckpt, a.r1_cfg, out))
    print(f"FALLBACK ready: {out} (md5 {md5(out)})")


def step_infer(p, a):
    meta = load_meta(p)
    if not p.best.exists() or not p.cfg.exists():
        sys.exit("run the train and tune steps first")
    out1, out2 = p.submit / "submission.csv", p.work / "submission_run2.csv"
    p.submit.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sh(infer_cmd(p, a, meta, p.best, p.cfg, out1))
    t1 = time.time()
    sh(infer_cmd(p, a, meta, p.best, p.cfg, out2))
    same = out1.read_bytes() == out2.read_bytes()
    m1, m2 = md5(out1), md5(out2)
    print(f"md5 run1 {m1} | run2 {m2} -> {'DETERMINISTIC: byte-identical' if same else 'NOT IDENTICAL'}")
    if not same:
        sys.exit("the two inference runs differ")
    st = csv_stats(out1)
    new_names = {meta["slots"][s] for s in meta["new_slots"]}
    print(f"{st['rows']} rows | {st['unknown']} unknown | {st['images']} images | max rows/image "
          f"{st['max_rows_per_image']} | new-class rows {sum(v for k, v in st['per_class'].items() if k in new_names)}")
    tiles_csv = test_dir(a, p) / "tiles.csv"
    n_tiles = max(sum(1 for _ in open(tiles_csv)) - 1 if tiles_csv.exists() else st["images"], 1)  # all tiles, incl. empty
    print(f"inference: {t1 - t0:.0f}s per run, {n_tiles} tiles, {(t1 - t0) / n_tiles:.3f}s per tile")
    (p.work / "infer_stats.json").write_text(json.dumps(dict(md5=m1, sec_per_run=t1 - t0, tiles=n_tiles,
                                                             rows=st["rows"], unknown=st["unknown"])))


def step_package(p, a):
    meta = load_meta(p)
    lin = check_ckpt(p)
    sub = p.submit
    sub.mkdir(parents=True, exist_ok=True)
    if not (sub / "submission.csv").exists():
        sys.exit("run the infer step first")
    shutil.copyfile(p.best, sub / "final_model_r2.pt")
    shutil.copyfile(p.cfg, sub / "infer.yaml")
    shutil.copyfile(p.yolo / "R2_mix.yaml", sub / "data.yaml")
    shutil.copyfile(p.class_map, sub / "class_map.csv")
    shutil.copyfile(ROOT / "requirements.txt", sub / "requirements.txt")
    for f in ("timings.json", "classes.json"):
        if (p.work / f).exists():
            shutil.copyfile(p.work / f, sub / f)
    lin = dict(lin, r2_model_md5=md5(sub / "final_model_r2.pt"), submission_md5=md5(sub / "submission.csv"),
               trained_from="Round 1 checkpoint (copy, md5 above); slots 40-49 = Round 2 new labels")
    (sub / "lineage.json").write_text(json.dumps(lin, indent=1))
    import cv2
    import torch
    import ultralytics
    (sub / "versions.txt").write_text(f"python {sys.version.split()[0]} ultralytics {ultralytics.__version__} "
                                      f"torch {torch.__version__} cv2 {cv2.__version__}\n")
    try:
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True)
        (sub / "code_commit.txt").write_text(commit.stdout)
    except OSError:
        pass
    if a.rehearsal:
        shutil.copyfile(p.work / MARKER, sub / MARKER)
    for f in sorted(sub.iterdir()):
        print(f"  {f.stat().st_size:>12,}  {f.name}")
    print(("REHEARSAL package (do NOT submit): " if a.rehearsal else "SUBMISSION package: ") + str(sub))


# ---------------------------------------------------------------- main

def timed(p, step, fn, a):
    t0 = time.time()
    print(f"\n===== {step} =====", flush=True)
    fn(p, a)
    dt = time.time() - t0
    tf = p.work / "timings.json"
    t = json.loads(tf.read_text()) if tf.exists() else {}
    t[step] = round(dt, 1)
    tmp = tf.with_suffix(f".{step}.tmp")  # fallback may run in parallel with other steps: atomic replace
    tmp.write_text(json.dumps(t, indent=1))
    tmp.replace(tf)
    print(f"===== {step} done in {dt / 60:.1f} min =====", flush=True)


def report(p, a):
    tf = p.work / "timings.json"
    if not tf.exists():
        return
    t = json.loads(tf.read_text())
    print("\ntimings (min):", {k: round(v / 60, 1) for k, v in t.items()}, f"| total {sum(t.values()) / 60:.1f}")
    sf = p.work / "infer_stats.json"
    if a.rehearsal and sf.exists():
        s = json.loads(sf.read_text())
        per = s["sec_per_run"] / max(s["tiles"], 1)
        print(f"extrapolated inference for {a.expect_test_tiles} test tiles: {per * a.expect_test_tiles / 60:.1f} min "
              f"per run (x2 runs)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=STEPS + ["all"])
    ap.add_argument("--rehearsal", action="store_true", help="fake Round 2 from Round 1 data, scratch work dir")
    ap.add_argument("--ckpt", default=None, help="verified Round 1 final_model.pt (copied, never modified)")
    ap.add_argument("--r1_root", default=DATA_ROOT, help="Round 1 data root (class_list.csv, dataset_A/B)")
    ap.add_argument("--r2_root", default=R2_ROOT, help="Round 2 data root (class_list.csv, training folders, test/)")
    ap.add_argument("--r2_class_list", nargs="*", default=None, help="default: <r2_root>/class_list.csv")
    ap.add_argument("--r2_train", nargs="*", default=None,
                    help="training folder names under r2_root (default: every folder with images/ except test)")
    ap.add_argument("--r2_test", default=None, help="default: <r2_root>/test (tiles.csv + images/)")
    ap.add_argument("--work", default=None, help=f"default: {WORK} ({REHEARSAL_WORK} with --rehearsal)")
    ap.add_argument("--r1_cfg", default=str(ROOT / "configs" / "infer.yaml"), help="tuned Round 1 infer.yaml")
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--pseudo_conf", type=float, default=0.5)
    ap.add_argument("--overlap_iou", type=float, default=0.3)
    ap.add_argument("--replay", type=float, default=0.3, help="fraction of A and B train tiles replayed")
    ap.add_argument("--val_replay", type=float, default=0.1, help="fraction of A and B val tiles in the val set")
    ap.add_argument("--oversample", type=int, default=8, help="repeat factor of Round 2 tiles with new classes")
    ap.add_argument("--rare_thresh", type=int, default=0,
                    help="tiles with a new class rarer than this repeat x2 more (0 = off: exactly --oversample)")
    ap.add_argument("--lr0", type=float, default=0.005, help="rehearsal v2: 0.005 beat 0.001 for the new classes")
    ap.add_argument("--freeze_backbone", action="store_true",
                    help="head-only training: freeze all layers before Detect (use with --lr0 0.02)")
    ap.add_argument("--new_floor", type=float, default=0.0,
                    help="score floor for the new classes 40-49, e.g. 0.001 (others keep conf_min); 0 = off. Off by "
                         "default: in rehearsal v2 no new-class box reached 0.001, so it added nothing (but is safe)")
    ap.add_argument("--exempt_new", choices=["auto", "on", "off"], default="auto",
                    help="exempt the new classes from unknown conversion (auto: if the band holds new-class boxes)")
    ap.add_argument("--infer_device", default=None, help="device for fallback/infer (default --device)")
    ap.add_argument("--allow_missing", action="store_true", help="infer: skip tiles without an image (local only)")
    ap.add_argument("--rehearsal_per_class", type=int, default=8, help="B tiles per class used as fake Round 2")
    ap.add_argument("--rehearsal_test", type=int, default=300, help="A tiles used as the fake test set")
    ap.add_argument("--expect_test_tiles", type=int, default=1636, help="for the rehearsal runtime extrapolation")
    common_args(ap, time_h=3.0, name="R2")
    a = ap.parse_args()
    seed_everything(a.seed)
    p = Paths(a.work or (REHEARSAL_WORK if a.rehearsal else WORK))
    if not a.rehearsal and (p.work / MARKER).exists():
        sys.exit(f"{p.work} is a rehearsal work dir; a real run needs its own --work")
    if a.rehearsal and a.step not in ("classes", "all") and not (p.work / MARKER).exists():
        sys.exit(f"{p.work} is not a rehearsal work dir (run the classes step with --rehearsal first)")
    if a.step in ("classes", "all") and not a.ckpt:
        sys.exit("--ckpt (the Round 1 final_model.pt) is required")
    steps = STEPS if a.step == "all" else [a.step]
    fns = {s: globals()[f"step_{s}"] for s in STEPS}
    for s in steps:
        timed(p, s, fns[s], a)
        p.submit = Paths(p.work).submit  # picks up the rehearsal marker
    report(p, a)


if __name__ == "__main__":
    main()
