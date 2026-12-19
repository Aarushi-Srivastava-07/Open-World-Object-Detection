# Open-World Object Detection for Remote Sensing Imagery

An incremental, from-scratch **Open-World Object Detection (OWOD)** pipeline built on **YOLOv8s** for high-resolution satellite and aerial imagery. Designed to detect **50 object classes** (40 base classes + 10 incrementally learned few-shot classes) while simultaneously flagging unseen objects as **`unknown`**—without relying on pretrained weights or suffering catastrophic forgetting.

> **Recognition:** Developed for and placed **8th** at *Anveshak: Open-World Object Detection for Remote Sensing* (Techfest, IIT Bombay).

---

## Key Highlights

* **Zero Pretrained Weights & Verified Single Lineage:** Trained entirely from scratch with 50 pre-allocated class slots (`0–39` base, `40–49` incremental). Automated MD5 and tensor checks verified **355 / 355 weight tensors** transferred identically before incremental fine-tuning.
* **Anti-Forgetting Incremental Pipeline:** Combines **45,650 old-class pseudo-labels** (`conf >= 0.5`, `IoU < 0.3` vs. ground truth) with **30% base-set replay** and **8× oversampling** of new-class tiles to learn 10 rare classes from just 176 training tiles.
* **Open-World Filter Re-Tuning (+54% AP50, Zero Retraining):** Exempted incremental class slots (`40–49`) from low-confidence `unknown` conversion down to a `0.001` score floor while respecting conflict rules (`IoU 0.5`) and per-image caps (`1,000` rows)—boosting new-class AP50 from **`0.357` → `0.550`** with all **`6,955` unknown detections** unchanged.
* **100% Deterministic & Fast Inference:** Fixed random seed, pinned software versions, and deterministic execution produce **byte-identical CSV outputs** (`MD5: bf19b71abfe31d796c16ea5f4f35670c`) at **`0.071 s` per tile** (`2,059` tiles in `147 s` on an NVIDIA T4 GPU).

---

## Repository Structure

```text
├── README.md                              Project overview, methodology, and usage
├── Code/
│   ├── open-world-rs-detector_code/       Core source code (src/round2.py, src/infer.py, src/convert.py, src/owod.py, configs, requirements.txt)
│   ├── 01_train_57epochs.ipynb            Stage 1: setup, tensor check, pseudo-labelling, 57-epoch fine-tuning
│   └── 02_tune_infer_val.ipynb            Stage 2: open-world tuning, deterministic inference, validation
├── Checkpoint/
│   ├── best.pt                            Trained YOLOv8s checkpoint (nc=50, 11.1M params)
│   ├── infer.yaml                         Open-world inference & post-processing config
│   ├── data.yaml                          Mixed training & validation dataset config
│   ├── class_map.csv                      Class slot mapping (0–49 + unknown)
│   └── lineage.json                       Model lineage & MD5 integrity checksums
└── CSV/
    └── prediction.csv                     Validated deterministic test predictions (362,598 rows)
```

---

## Methodology

The pipeline follows a five-stage incremental learning workflow:

1. **Pre-Allocated Single Lineage:** Initialize a `YOLOv8s` (`nc=50`) detector from scratch on the 40 base classes (`0–39`), reserving slots `40–49`. Verify checkpoint MD5 (`54764db8be97193eab6fda897afd32cd`) and confirm **355 / 355 tensors** match prior to Stage 2 training.
2. **Pseudo-Labelling:** Run the frozen base model on new-class training tiles to auto-label unannotated base objects (`45,650` boxes total: `7,046` on new train tiles + `38,604` on Set B train tiles), preventing the detector from treating existing objects as background.
3. **Replay & Oversampling:** Construct a balanced **`4,080`-tile training set** and **`124`-tile validation set** by mixing **30% replay** of base tiles with **8× oversampling** of the `176` new-class training tiles (`569` new-class boxes).
4. **Full-Network Fine-Tuning:** Fine-tune the unfrozen network at full **`1024 px`** resolution for **57 epochs** on an NVIDIA Tesla T4 GPU (`batch=6`, mixed precision `amp=True`, SGD `lr 0.005 → 0.0005`, momentum `0.9`, mosaic/flips/scale/translate augmentations, `seed=0`).
5. **Open-World Post-Processing:** Exempt incremental slots (`40–49`) from low-score conversion to `unknown` and allow new-class predictions down to a `0.001` score floor—recovering rare-class recall without retraining or degrading unknown detection.

---

## Performance Summary

### Overall Metrics

| Metric | Value | Notes |
| --- | --- | --- |
| **New-Class mAP50 (Slots 40–49)** | **`0.5076`** | 10 incremental classes (`124`-tile mixed val) |
| **Old-Class mAP50 (Slots 0–39)** | **`0.2699`** | 28 active base classes (`124`-tile mixed val) |
| **All-Class mAP50 / mAP50-95** | **`0.332` / `0.218`** | `5,884` instances across `124` val tiles |
| **Post-Processing AP50 Gain** | **`0.3573` → `0.5502`** | **+54%** on 20 new-class val tiles (no retraining) |
| **Test Predictions** | **`362,598` rows** | `13,886` new-class · `6,955` unknown (`2,059` tiles) |
| **Inference Speed** | **`0.071 s / tile`** | `147 s` total on NVIDIA Tesla T4 |
| **Reproducibility Check** | **Byte-identical** | MD5: `bf19b71abfe31d796c16ea5f4f35670c` |

### Incremental Class Breakdown (Slots 40–49)

| Slot | Class ID | Train / Val Boxes | Tuned AP50 | Val AP50 (`R2_mix`) | Test Predictions |
| ---: | --- | ---: | ---: | ---: | ---: |
| 40 | `krd64jrnct8` | 38 / 3 | 0.333 | 0.343 | 3,055 |
| 41 | `s86rk5iw2u2` | 35 / 5 | 1.000 | 1.000 | 750 |
| 42 | `y6hspgof3xh` | 13 / 2 | 0.577 | 0.533 | 1,278 |
| 43 | `zx3bz1jtcfi` | 74 / 1 | 1.000 | 0.125 | 1,165 |
| 44 | `fneh2j6ci3h` | 26 / 2 | 0.500 | 0.505 | 464 |
| 45 | `wq33yugta29` | 25 / 1 | 0.000 | 0.0196 | 1,355 |
| 46 | `p8fy1lab7qj` | 45 / 8 | 0.290 | 0.260 | 1,279 |
| 47 | `7kjpnprzgx5` | 81 / 3 | 1.000 | 1.000 | 2,512 |
| 48 | `2tuo5np9wei` | 180 / 16 | 0.801 | 0.785 | 1,967 |
| 49 | `34ui4l7npjz` | 9 / 2 | 0.000 | 0.505 | 61 |

*Note: All 10 incremental classes are actively predicted on the test set; 8/10 exceed 0.25 AP50 and 6/10 achieve ≥ 0.50 AP50 on validation.*

---

## Reproducing Inference

From the repository root, install dependencies inside the extracted source directory and run inference:

```bash
cd Code/open-world-rs-detector_code
pip install -r requirements.txt

python src/infer.py \
  --weights ../../Checkpoint/best.pt \
  --test_dir <path_to_test_tiles> \
  --class_list ../../Checkpoint/class_map.csv \
  --config ../../Checkpoint/infer.yaml \
  --device 0 \
  --out run1.csv

md5sum run1.csv   # expected: bf19b71abfe31d796c16ea5f4f35670c (Tesla T4, pinned versions)
```

### Environment & Dependencies

* **Model:** YOLOv8s (`11,154,950` un-fused / `11,144,934` fused parameters)
* **Software:** Python `3.13.18`, PyTorch `2.14.1+cu130`, Ultralytics `8.4.220`, OpenCV `4.14.0`
* **Hardware:** NVIDIA Tesla T4 (15 GB VRAM)