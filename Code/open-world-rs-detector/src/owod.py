"""Open-world logic shared by infer.py and score.py: raw prediction, unknown assignment, conflict rule, metrics."""
import cv2
import numpy as np

from common import iou_matrix, seed_everything

DEFAULT_CFG = dict(
    conf_min=0.01, nms_iou=0.6, max_det=1000, agnostic_nms=False,
    unk_lo=0.05, unk_hi=0.25, keep_below_known=True, max_rows=1000,
    # unknown post-processing (all off by default = previous behaviour)
    unk_exclude_classes=[],  # class ids whose in-band boxes stay known (e.g. dense classes 28, 29)
    unk_min_size=0.0,        # min sqrt(box area) in px for an unknown (0 = off)
    unk_max_size=0.0,        # max sqrt(box area) in px for an unknown (0 = off)
    unk_nms_iou=1.0,         # class-agnostic NMS among unknowns (1.0 = off)
    unk_known_iou=1.0,       # drop an unknown overlapping any kept known at IoU > this (1.0 = off)
    unk_topk=0,              # keep only the top-k unknowns per image (0 = off)
    # score floor for listed classes (Round 2: new classes 40-49 learn slowly, their scores stay < conf_min)
    low_conf_classes=[],     # class ids kept down to low_conf_min (all others keep conf_min)
    low_conf_min=0.001,      # these "floor rows" rank last for the row cap, after the unknowns
)
KEY = lambda r: (-r[1], r[2], r[3], r[4], r[5], r[0])  # deterministic row order: score desc, box, name


JPEG_QUALITY = 95  # the Kaggle training/test JPGs were made from the .tif tiles with exactly this round-trip


def load_image(path):
    """BGR uint8 image. .tif/.tiff goes through an in-memory JPEG (q95) round-trip so the pixels are identical to
    the Kaggle JPGs the model was trained on; .jpg (already compressed once) is loaded as-is."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    if str(path).lower().endswith((".tif", ".tiff")):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise RuntimeError(f"JPEG encode failed: {path}")
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def predict_conf(cfg):
    """Prediction threshold: conf_min, or the lower floor when low_conf_classes is set. NMS is per class and keeps the
    top max_det by score, so boxes >= conf_min are the same either way (lower boxes rank below them)."""
    c = {**DEFAULT_CFG, **cfg}
    return min(c["conf_min"], c["low_conf_min"]) if c["low_conf_classes"] else c["conf_min"]


def predict_raw(weights, paths, cfg, device=None, imgsz=1024):
    """Deterministic prediction (batch 1, fp32, no TTA). Returns {path: (boxes Nx4, conf N, cls N, (h, w))}."""
    import torch
    from ultralytics import YOLO
    from ultralytics.utils import SETTINGS

    SETTINGS.update(sync=False)
    seed_everything(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    if device is None:
        device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(weights))
    conf = predict_conf(cfg)
    out = {}
    for i, p in enumerate(paths):
        img = load_image(p)
        r = model.predict(img, imgsz=imgsz, conf=conf, iou=cfg["nms_iou"], max_det=cfg["max_det"],
                          agnostic_nms=cfg["agnostic_nms"], augment=False, device=device, verbose=False)[0]
        b = r.boxes
        out[str(p)] = (b.xyxy.cpu().numpy().astype(np.float64), b.conf.cpu().numpy().astype(np.float64),
                       b.cls.cpu().numpy().astype(int), img.shape[:2])
        if (i + 1) % 200 == 0:
            print(f"  predicted {i + 1}/{len(paths)}")
    return out


def to_rows(boxes, conf, cls, hw, names, cfg):
    """Turn raw detections of one image into [(class_name, score, x1, y1, x2, y2)].

    conf in [unk_lo, unk_hi)  -> 'unknown' (unless the class is in unk_exclude_classes: then it stays known)
    conf >= unk_hi            -> known class
    conf <  unk_lo            -> known class (low-score tail, helps mAP recall) if keep_below_known else dropped
    Then the unknown filters (size, agnostic NMS, overlap with knowns, top-k), the official conflict rule,
    dedupe, and the max_rows cap (knowns first, then unknowns), sorted by score.
    """
    c = {**DEFAULT_CFG, **cfg}
    c["_low_names"] = {names[k] for k in c["low_conf_classes"] or [] if k in names}
    return post_rows(assign_rows(boxes, conf, cls, hw, names, c), c)


def assign_rows(boxes, conf, cls, hw, names, c):
    """Stage 1 (depends only on unk_lo/unk_hi/keep_below_known/unk_exclude_classes): label, clip, dedupe, sort."""
    excl = set(c["unk_exclude_classes"] or [])
    low = set(c.get("low_conf_classes") or [])
    h, w = hw
    rows = []
    for (x1, y1, x2, y2), s, k in zip(boxes, conf, cls):
        if k not in names:  # spare slots 40-49 are never emitted
            continue
        if low and s < c["conf_min"] and (k not in low or s < c.get("low_conf_min", 0.001)):
            continue  # only low_conf_classes go below conf_min (predict ran at the floor)
        if c["unk_lo"] <= s < c["unk_hi"] and k not in excl:
            name = "unknown"
        elif s >= c["unk_lo"] or c["keep_below_known"]:
            name = names[k]
        else:
            continue
        x1, x2 = round(min(max(x1, 0.0), w), 2), round(min(max(x2, 0.0), w), 2)
        y1, y2 = round(min(max(y1, 0.0), h), 2), round(min(max(y2, 0.0), h), 2)
        if x2 <= x1 or y2 <= y1:
            continue
        rows.append((name, round(float(min(max(s, 0.0), 1.0)), 6), x1, y1, x2, y2))
    return sorted(set(rows), key=KEY)  # set() order depends on string hashing, so always re-sort


def post_rows(rows, c):
    """Stage 2: unknown filters, conflict rule, row cap."""
    known = [r for r in rows if r[0] != "unknown"]
    unk = filter_unknowns([r for r in rows if r[0] == "unknown"], known, c)
    rows = conflict_rule(sorted(known + unk, key=KEY))
    low_names, floor = c.get("_low_names") or set(), c["conf_min"]
    return cap_rows(rows, c["max_rows"], lambda r: r[0] in low_names and r[1] < floor)


def _never(_):
    return False


def filter_unknowns(unk, known, c):
    """unk, known: score-sorted rows. Returns the unknowns that survive the configured filters."""
    if not unk:
        return unk
    if c["unk_min_size"] > 0 or c["unk_max_size"] > 0:
        lo, hi = c["unk_min_size"], c["unk_max_size"] if c["unk_max_size"] > 0 else float("inf")
        unk = [r for r in unk if lo <= ((r[4] - r[2]) * (r[5] - r[3])) ** 0.5 <= hi]
    if c["unk_nms_iou"] < 1.0 and len(unk) > 1:
        iou = iou_matrix([r[2:] for r in unk], [r[2:] for r in unk])
        keep = np.ones(len(unk), bool)
        for i in range(len(unk)):
            if keep[i]:
                keep[i + 1:] &= iou[i, i + 1:] <= c["unk_nms_iou"]
        unk = [r for r, k in zip(unk, keep) if k]
    if c["unk_known_iou"] < 1.0 and known and unk:
        ov = iou_matrix([r[2:] for r in unk], [r[2:] for r in known]).max(1)
        unk = [r for r, o in zip(unk, ov) if o <= c["unk_known_iou"]]
    if c["unk_topk"] > 0:
        unk = unk[: int(c["unk_topk"])]
    return unk


def cap_rows(rows, max_rows, is_floor=_never):
    """<= max_rows per image: top-scoring knowns first, remaining slots filled with top-scoring unknowns, then with
    floor rows (low_conf_classes below conf_min), so floor rows never push out a known or an unknown row.
    rows are score-sorted; dropping rows never creates new known/unknown conflicts."""
    known = [r for r in rows if r[0] != "unknown" and not is_floor(r)][:max_rows]
    unk = [r for r in rows if r[0] == "unknown"][: max_rows - len(known)]
    flo = [r for r in rows if r[0] != "unknown" and is_floor(r)][: max_rows - len(known) - len(unk)]
    return sorted(known + unk + flo, key=KEY)


def conflict_rule(rows):
    """Known vs unknown with IoU >= 0.5: only the higher score survives (tie -> earlier row).
    rows must be in CSV order; processed by (score desc, row index asc). Only rows that take part in a
    known/unknown overlap can be dropped, so only those are walked."""
    unk = np.array([r[0] == "unknown" for r in rows], bool)
    ku, uu = np.where(~unk)[0], np.where(unk)[0]
    if len(ku) == 0 or len(uu) == 0:
        return rows
    boxes = np.array([r[2:] for r in rows], dtype=np.float64)
    ov = iou_matrix(boxes[ku], boxes[uu]) >= 0.5
    if not ov.any():
        return rows
    pos = {int(i): j for j, i in enumerate(ku)} | {int(i): j for j, i in enumerate(uu)}
    involved = sorted(set(ku[ov.any(1)].tolist()) | set(uu[ov.any(0)].tolist()), key=lambda i: (-rows[i][1], i))
    kept, keep = set(), np.ones(len(rows), bool)
    for i in involved:
        nb = ku[ov[:, pos[i]]] if unk[i] else uu[ov[pos[i]]]
        if any(int(j) in kept for j in nb):
            keep[i] = False
        else:
            kept.add(i)
    return [r for i, r in enumerate(rows) if keep[i]]


# ---------------------------------------------------------------- metrics

def voc_ap(rec, prec):
    """VOC all-point interpolated AP."""
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([0.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def greedy_tp(preds, gts, thr=0.5):
    """preds: list of (image_id, score, box); gts: {image_id: Nx4}. Greedy by descending score (stable); each GT
    used once; each pred takes the best-IoU unmatched GT. Matching only interacts within an image, so it is done
    per image on one IoU matrix. Returns (tp in score order, scores, {image_id: matched-GT mask})."""
    preds = sorted(preds, key=lambda p: -p[1])
    tp = np.zeros(len(preds))
    by_img = {}
    for j, p in enumerate(preds):
        by_img.setdefault(p[0], []).append(j)
    matched = {k: np.zeros(len(v), bool) for k, v in gts.items()}
    for img, idx in by_img.items():
        g = gts.get(img)
        if g is None or len(g) == 0:
            continue
        iou = iou_matrix([preds[j][2] for j in idx], g)
        used = matched[img]
        for r in np.where(iou.max(1) >= thr)[0]:
            row = np.where(used, -1.0, iou[r])
            k = int(np.argmax(row))
            if row[k] >= thr:
                used[k] = True
                tp[idx[r]] = 1
    return tp, np.array([p[1] for p in preds]), matched


def evaluate(pred_rows, gt_rows):
    """pred_rows: [(image_id, class_name, score, x1, y1, x2, y2)] (conflict rule already applied);
    gt_rows: [(image_id, class_name, x1, y1, x2, y2)]. Returns dict with mAP_K, U_Rec, U_Prec, U_F1, OE."""
    gt_by = {}
    for img, name, *box in gt_rows:
        gt_by.setdefault(name, {}).setdefault(img, []).append(box)
    gt_by = {n: {k: np.array(v) for k, v in d.items()} for n, d in gt_by.items()}
    pr_by = {}
    for img, name, s, *box in pred_rows:
        pr_by.setdefault(name, []).append((img, s, box))

    aps = {}
    for name, g in gt_by.items():
        if name == "unknown":
            continue
        n_gt = sum(len(v) for v in g.values())
        tp, _, _ = greedy_tp(pr_by.get(name, []), g)
        if len(tp) == 0:
            aps[name] = 0.0
            continue
        ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
        aps[name] = voc_ap(ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9))
    m = float(np.mean(list(aps.values()))) if aps else 0.0

    res = dict(mAP_K=m, per_class_AP=aps)
    g_unk = gt_by.get("unknown", {})
    n_unk_gt = sum(len(v) for v in g_unk.values())
    p_unk = pr_by.get("unknown", [])
    tp, _, unk_matched = greedy_tp(p_unk, g_unk)
    rec = tp.sum() / n_unk_gt if n_unk_gt else 0.0
    prec = tp.sum() / len(p_unk) if p_unk else 0.0
    f1 = 2 * rec * prec / (rec + prec) if rec + prec > 0 else 0.0
    oe = 100 * 2 * m * f1 / (m + f1) if m + f1 > 0 else 0.0
    res.update(U_Rec=float(rec), U_Prec=float(prec), U_F1=float(f1), OE=float(oe),
               n_unk_gt=int(n_unk_gt), n_unk_pred=len(p_unk), unk_matched=unk_matched)
    return res
