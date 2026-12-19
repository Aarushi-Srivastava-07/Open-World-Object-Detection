# Open-world object detection for satellite imagery

YOLOv8s trained **from scratch** (random init, no pretrained weights), `nc=50` fixed
(0–39 = classes from `class_list.csv`, 40–49 = spare slots for Round 2). One lineage: dataset A → dataset B → Round 2.
Low-confidence detections are reported as `unknown`.

## Setup
```
pip install -r requirements.txt        # ultralytics==8.4.220 (pinned)
```
Data root (Kaggle default): `/kaggle/input/datasets/mrithikakumar/rs-round1-jpg/`
(`class_list.csv`, `validate_predictions.py`, `dataset_A/`, `dataset_B/`, `test/`). All paths are CLI args.

## Pipeline
| step | script | output |
|---|---|---|
| data prep | `src/convert.py` | `/kaggle/working/yolo/{A,B,A_pu}` YOLO labels + image symlinks, `A.yaml`, `B.yaml`, `A_pu.yaml` |
| train A | `src/train_A.py --data .../A.yaml` | `runs/A/weights/best.pt` (full A, all 30 base classes) |
| tuning proxy | `src/train_A.py --data .../A_pu.yaml` | `runs/A_pu` (3 base classes held out as pseudo-unknown) |
| unknown tuning | `src/score.py --weights runs/A_pu/.../best.pt` | `configs/infer.yaml` (unknown band + filters) |
| pseudo labels | `src/pseudo_B.py --weights runs/A/.../best.pt` | base-class pseudo boxes on B |
| train B | `src/train_B.py --weights runs/A/.../best.pt` | `runs/B/weights/best.pt` (**submitted model**) |
| inference | `src/infer.py --weights runs/B/.../best.pt` | `submission.csv`, checked by `validate_predictions.py` |

Exact Kaggle cells: training [notebooks/kaggle_run.md](notebooks/kaggle_run.md); unknown tuning + final submission
[notebooks/kaggle_final.md](notebooks/kaggle_final.md).

## Results (pseudo-unknown val: A_pu, 966 tiles, classes 12/24/27 held out as `unknown`)
| config | OE | mAP_K | U_F1 | U_Rec | U_Prec |
|---|---|---|---|---|---|
| Version 1 (band only: lo 0.15, hi 0.25) | 5.63 | 0.2475 | 0.032 | 0.155 | 0.018 |
| **tuned `configs/infer.yaml`** | **21.48** | 0.233 | 0.199 | 0.201 | 0.197 |

Tuned config: `unk_lo 0.1`, `unk_hi 0.3`, `keep_below_known true`, `unk_exclude_classes [28, 29]`,
`unk_max_size 42.1`, `unk_nms_iou 0.3` (other filters off). Most of the gain comes from unknown precision (0.018 → 0.197).

Final test submission (`final_model.pt` = B best.pt + tuned `infer.yaml`): 269640 rows, 4164 `unknown`,
`validate_predictions.py` OK, two runs byte-identical.

## Reproduce submission.csv on the original .tif test tiles
```
pip install -r requirements.txt
python src/infer.py --weights final_model.pt --test_dir <round1>/test --config configs/infer.yaml \
       --device 0 --out submission.csv
md5sum submission.csv     # expected: f1597010c629ecddf6a36e11e38ec1fc
```
`--test_dir` must contain `tiles.csv` and `images/` (the .tif tiles); `class_list.csv` and `validate_predictions.py`
are read from its parent (override with `--images`, `--tiles`, `--class_list`, `--validator`). infer.py runs the
official validator at the end and exits non-zero if the CSV is invalid.
The expected md5 was produced on Kaggle (Tesla T4, fp32, batch 1) from the JPG copies of the tiles; .tif inputs are
round-tripped to identical pixels (see below). The versions used are in `submit/versions.txt`; a different GPU, CPU
or PyTorch/CUDA build can change low-order float bits and therefore the md5, but not the validity of the CSV.

### Preprocessing (.tif vs .jpg)
The model was trained, and the submission CSV produced, on Kaggle JPGs made from the original tiles as
`cv2.imread(tif, cv2.IMREAD_COLOR)` → `cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 95])`.
`owod.load_image` (used by infer.py, pseudo_B.py and score.py) therefore does:
- `.tif/.tiff`: `cv2.imread(p, IMREAD_COLOR)` → in-memory `imencode('.jpg', q=95)` → `imdecode(IMREAD_COLOR)`
- `.jpg`: `cv2.imread(p, IMREAD_COLOR)` as-is (no second compression)

Verified on the sample test tiles: the round-tripped .tif equals the Kaggle .jpg pixel for pixel
(`np.array_equal`, max diff 0) with OpenCV 4.14.0 (Kaggle, pinned in requirements.txt) and 5.0.0. infer.py on .tif
and on .jpg gives byte-identical CSVs. Without the round-trip the raw .tif differs from the .jpg by up to 42 grey levels.

### Unknown rule (`src/owod.py`)
Max class score `s`: `s ≥ unk_hi` → known class; `unk_lo ≤ s < unk_hi` → `unknown`; `s < unk_lo` → low-score known
(if `keep_below_known`). Then the conflict rule (known vs unknown with IoU ≥ 0.5 → keep higher score, tie → earlier
row), dedupe, ≤ 1000 rows per image (top-scoring knowns first, remaining slots filled with unknowns).
Unknown filters, applied before the conflict rule (all tuned by score.py, all off by default):
`unk_exclude_classes` (in-band boxes of the dense classes 28/29 stay known), `unk_min_size`/`unk_max_size`
(sqrt(area) bounds, grid from known-GT size percentiles), `unk_nms_iou` (class-agnostic NMS among unknowns),
`unk_known_iou` (drop an unknown overlapping any kept known above this IoU, stricter than 0.5), `unk_topk`
(top-k unknowns per image).
`max_det=1000` for prediction, pseudo-labelling and validation during training (dataset A has very dense tiles).

## Method
- **A**: YOLOv8s from `yolov8s.yaml`, `pretrained=False`, imgsz 1024 (objects are 25–60 px; no downscaling),
  AMP, flips (up/down and left/right), mosaic, time-capped (6 h), no image caching (RAM), 2 dataloader workers per process. The AMP self-check is disabled and the run checks that no
  `.pt` was downloaded.
- **B**: continue from A's `best.pt` (all 355/355 tensors transferred, same architecture), lr0 0.002, on B train
  (few-shot tiles oversampled ×3, ×6 if a class has < 30 boxes), B's unlabelled base objects pseudo-labelled by A
  (score ≥ 0.5, not overlapping B GT), plus a 25 % replay of A tiles against forgetting.
- **Unknown post-processing**: tuned on a pseudo-unknown split. A proxy model is trained without 3 base classes
  (seeded pick: 12, 24, 27) and evaluated with those objects as `unknown` GT (`src/score.py`, a local replica of
  mAP_K / U-Rec / U-Prec / U-F1 / OE). The raw proxy predictions are cached once, then a deterministic coordinate
  descent searches band, dense-class exclusion, size bounds, unknown NMS, overlap with knowns, and top-k.
  It also reports unknown recall per held-out class.

## Round 2 (`src/round2.py`, cells in [notebooks/kaggle_round2.md](notebooks/kaggle_round2.md))
Continues the verified Round 1 checkpoint (`final_model.pt`, md5 `54764db8be97193eab6fda897afd32cd`). The checkpoint
is copied and never modified. Training starts from it with no re-init: all 355 tensors are checked equal at the first
step, and the class-name head remap of ultralytics is disabled.
1. `classes`: checks the Round 2 class list against Round 1 (format, ids, diff; fails loudly) and maps the 10 new
   labels to the reserved slots 40-49.
2. `prepare`: converts Round 1 and Round 2 JSON to YOLO with the same logic as `convert.py`.
3. `pseudo`: the Round 1 model labels classes 0-39 on Round 2 and B tiles (score ≥ 0.5, IoU < 0.3 with GT), so
   unlabelled old objects are not learned as background.
4. `train`: Round 2 data with pseudo labels, new-class tiles oversampled ×8, plus 30 % A/B replay.
   SGD lr0 0.005, no warmup, `--time` cap (default 3 h), save_period 5; on OOM it resumes at a smaller batch.
   (Rehearsal v2: lr0 0.005 + ×8 moved the new-class head rows 4-5× more than lr0 0.001 + ×3, with better val mAP.)
5. `tune`: keeps the tuned Round 1 unknown config and reports new-class AP50 and score bands on Round 2 val. If the
   unknown band holds new-class boxes, slots 40-49 are exempted from unknown conversion (`unk_exclude_classes`).
   `--new_floor 0.001` keeps new-class boxes down to 0.001 (others stay ≥ 0.01). It is off by default: it
   added nothing in the rehearsal, but it is safe. Floor rows fill the 1000-row cap only after all known and unknown
   rows, and the conflict rule still applies.
6. `infer`: two inference runs, the validator with the Round 2 class list, and a byte-identical check.
7. `package`: `submit_r2/`.

`fallback` writes a valid CSV from the unchanged Round 1 model as a safety net. `--rehearsal` builds a fake Round 2
from Round 1 data in a scratch folder to test and time every step; its outputs are never submitted.

## Reproducibility
- Seeds fixed (`seed=0`, `deterministic=True`, cuDNN deterministic); 90/10 splits seeded.
- Inference: batch 1, fp32, no TTA, deterministic row order: two runs produce byte-identical CSVs.
- .tif and .jpg inputs give identical pixels and identical CSVs (see Preprocessing).
- Versions: ultralytics 8.4.220, opencv-python-headless 4.14.0.94, Python 3.11, PyTorch as on Kaggle
  (written to `submit/versions.txt`).
