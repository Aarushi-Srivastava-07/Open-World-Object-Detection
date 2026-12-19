# Kaggle notebook: Round 2 (2x T4, headless: Save Version → Save & Run All)

`src/round2.py` continues the **verified Round 1 checkpoint** (`final_model.pt`, md5 `54764db8be97193eab6fda897afd32cd`,
nc=50) on Round 2 data. The 10 new labels go to the reserved slots 40-49. The checkpoint is only copied, never
modified. Training starts from that copy, and at the first step all 355 tensors are checked to equal it (no re-init).

Notebook settings: Accelerator **GPU T4 x2**, Internet **ON**, secret `GH_TOKEN`. Inputs:
- dataset `mrithikakumar/rs-round1-jpg` (Round 1 data, for the A/B replay)
- the **Round 2 data** (class_list.csv, validate_predictions.py, training folder(s) with images/ + labels/*.json, test/)
- the **Round 1 checkpoint**: a private dataset made from `SatelliteHunters_Anveshak_R1/checkpoint/`
  (final_model.pt, infer.yaml, data.yaml), or the final-submit notebook output (`submit/final_model.pt`)

Runtime on T4 x2, **measured** in the rehearsal of 15 Dec (kernel r2-rehearsal v1, 27.5 min total with `--time 0.25`):

| cell | what | measured | real run (est.) |
|---|---|---|---|
| 1-2 | install, locate inputs, md5 check | 0.4 min | 0.5 min |
| 3 | class check + checkpoint copy (0.7) + convert R1/R2 (6.7) | 7.4 min | ~7.5 min |
| 4 | pseudo-labels (GPU0) | 1.4 min (750 tiles) | ~1.5-3 min (depends on R2 size) |
| 4 | fallback CSV, R1 model (GPU1, in parallel) | 0.9 min (300 tiles) | ~2.5 min (off the critical path) |
| 4 | train (GPU0): `--time` + dataset scan/final val | 16.5 min for 0.25 h | `--time` + ~1.5 min |
| 5 | tune + inference ×2 + validator + package | 0.8 min (300 tiles) | ~5 min (1636 tiles: 0.071 s/tile, 1.9 min per run) |
| | **total** | **27.5 min** | **`--time` + ~16 min** (3 h 16 min with `--time 3`) |

Training throughput: 113-118 s per epoch for 3,123 mixed tiles (372 R2 + 2,588 A + 163 B), with gpu_peak ≤ 11.8 GB at
batch 6 (no OOM). A 3 h cap gives ~90 epochs at that mix size. The fallback CSV, ready ~12 min after the start, is a valid
submission from the unchanged Round 1 model, but it has no new classes. See `round2_day_checklist.md` for `--time`.

---

### Cell 1: clone private repo + install
```python
import subprocess
from kaggle_secrets import UserSecretsClient

t = UserSecretsClient().get_secret("GH_TOKEN")
r = subprocess.run(["git", "clone", "-q", f"https://{t}@github.com/Mrithikahub/open-world-rs-detector.git",
                    "/kaggle/working/repo"], capture_output=True, text=True)
print("clone ok" if r.returncode == 0 else r.stderr.replace(t, "***"))
subprocess.run(["git", "-C", "/kaggle/working/repo", "remote", "set-url", "origin",
                "https://github.com/Mrithikahub/open-world-rs-detector.git"], check=True)  # no token in output
del t
```
```bash
%%bash
cd /kaggle/working/repo && git log --oneline -1
pip install -q -r requirements.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python -c "import ultralytics, torch, cv2; print(ultralytics.__version__, torch.__version__, cv2.__version__)"
```

### Cell 2: locate inputs, verify the Round 1 checkpoint (writes /kaggle/working/paths.sh)
```python
import glob, hashlib, os, yaml

def hits(pattern):
    return sorted(glob.glob(pattern, recursive=True), key=lambda h: (len(h), h))

R1 = os.path.dirname(hits("/kaggle/input/**/rs-round1-jpg/class_list.csv")[0])
r2 = [os.path.dirname(h) for h in hits("/kaggle/input/**/class_list.csv") if "rs-round1-jpg" not in h
      and os.path.isdir(os.path.join(os.path.dirname(h), "test"))]
print("Round 2 candidates:", r2)
R2 = r2[0] if r2 else R1  # no Round 2 data yet (rehearsal): R1
CKPT = hits("/kaggle/input/**/final_model.pt")[0]
md5 = hashlib.md5(open(CKPT, "rb").read()).hexdigest()
print("Round 1 checkpoint:", CKPT, md5)
assert md5 == "54764db8be97193eab6fda897afd32cd", "not the verified Round 1 checkpoint"
cfg = [h for h in hits("/kaggle/input/**/infer.yaml") if os.path.dirname(h) == os.path.dirname(CKPT)]
R1CFG = cfg[0] if cfg else "/kaggle/working/repo/configs/infer.yaml"
repo_cfg = yaml.safe_load(open("/kaggle/working/repo/configs/infer.yaml"))
assert yaml.safe_load(open(R1CFG)) == repo_cfg, "checkpoint infer.yaml differs from the repo's tuned config"
print("R1 infer.yaml:", R1CFG)
print("R2 root:", R2, "->", sorted(os.listdir(R2)))
with open("/kaggle/working/paths.sh", "w") as f:
    for k, v in dict(R1=R1, R2=R2, CKPT=CKPT, R1CFG=R1CFG).items():
        f.write(f'export {k}="{v}"\n')
print(open("/kaggle/working/paths.sh").read())
```

### Cell 3: class list check (fails loudly, prints the diff) + convert Round 1 and Round 2 to YOLO
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
python src/round2.py classes --ckpt "$CKPT" --r1_root "$R1" --r2_root "$R2" 2>&1 | tee /kaggle/working/r2_log.txt
python src/round2.py prepare --r1_root "$R1" --r2_root "$R2" 2>&1 | grep -v "per class" | tee -a /kaggle/working/r2_log.txt
```
If the Round 2 class list is not the Round 1 format (`class_id,label`, Round 1 labels unchanged, ≤10 new labels with
ids ≥ 40), this cell stops with `CLASS LIST CHECK FAILED`. New ids other than 40-49 are remapped in (id, label) order
and the mapping is printed. Round 2 training folders are auto-detected (every folder with `images/` except `test/`);
pass `--r2_train <name> ...` to override.

### Cell 4: pseudo-labels + fallback CSV (GPU1, background) + training (GPU0)
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
nohup python src/round2.py fallback --r1_root "$R1" --r2_root "$R2" --r1_cfg "$R1CFG" --infer_device 1 \
      > /kaggle/working/r2_fallback_log.txt 2>&1 &
FB=$!
python src/round2.py pseudo --device 0 2>&1 | tee -a /kaggle/working/r2_log.txt
python src/round2.py train --r1_root "$R1" --r2_root "$R2" --device 0 --time 3 --batch 6 --workers 3 \
      > /kaggle/working/r2_train_log.txt 2>&1
wait $FB
grep -h "check:\|R2_mix\|new-class box\|OOM" /kaggle/working/r2_train_log.txt
grep "epoch-stats" /kaggle/working/r2_train_log.txt | tail -2
tail -3 /kaggle/working/r2_fallback_log.txt
```
- Training: SGD lr0 0.005, no warmup, close_mosaic 2, save_period 5. Round 2 tiles with new classes are oversampled
  ×8. The mix adds 30 % replay of A/B train tiles, plus 10 % of A/B val in val. These are the defaults from
  rehearsal v2; the old settings are `--lr0 0.001 --oversample 3 --rare_thresh 30`.
  On OOM it resumes from `last.pt` at batch 4, then 2.
- `check: all 355 tensors equal the Round 1 checkpoint at start (no re-init)` must appear.
- Crash or new session: rerun cells 1-3 and the same `train` command with
  `--resume_from /kaggle/input/<prev-output>/r2/runs/R2/weights/last.pt`.

### Cell 5: new-class unknown check, inference twice + validator + byte diff, package
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
python src/round2.py tune    --r1_root "$R1" --r2_root "$R2" --r1_cfg "$R1CFG" --device 0 2>&1 | tee -a /kaggle/working/r2_log.txt
python src/round2.py infer   --r1_root "$R1" --r2_root "$R2" --device 0 2>&1 | grep -v "predicted" | tee -a /kaggle/working/r2_log.txt
python src/round2.py package --r1_root "$R1" --r2_root "$R2" 2>&1 | tee -a /kaggle/working/r2_log.txt
cp /kaggle/working/r2_log.txt /kaggle/working/r2_train_log.txt /kaggle/working/r2/submit_r2/
md5sum /kaggle/working/r2/submit_r2/submission.csv; cat /kaggle/working/r2/timings.json
# ~24k image symlinks make the Output listing very slow to download: drop them once packaged
rm -rf /kaggle/working/r2/yolo /kaggle/working/r2/fake_r2
```
- `tune` keeps the tuned Round 1 unknown config. Re-tuning would need a held-out proxy model trained through Round 2 as
  well (hours), and re-scoring the cached A_pu predictions would give the same config. It prints a table for slots
  40-49 on Round 2 val: GT, AP50, boxes ≥ 0.3 and in the 0.10-0.30 unknown band. If the band holds any
  new-class box, slots 40-49 are exempted from unknown conversion (`--exempt_new auto`). `--new_floor 0.001` (off by
  default) keeps new-class boxes down to 0.001.
- Each infer run ends with `validate_predictions.py` on the Round 2 class list, which must print `OK`. Then
  `DETERMINISTIC: byte-identical` must appear.
- Deliverable: `/kaggle/working/r2/submit_r2/submission.csv`. The folder also holds final_model_r2.pt, infer.yaml,
  data.yaml, class_map.csv, lineage.json (Round 1 md5 → Round 2 md5), timings, versions and logs.

---

## Rehearsal (run before 17 Dec, separate notebook version, ~30 min)
This builds a fake Round 2 from Round 1 data. B tiles with classes 30-39 become "new" classes in slots 40-49, and all
other boxes are dropped, as if unlabelled. 300 A tiles form the test set. Everything goes to `/kaggle/working/r2_rehearsal`,
marked `REHEARSAL_DO_NOT_SUBMIT`. A real run refuses that folder. Inputs: rs-round1-jpg + the Round 1 checkpoint.

Run cells 1-2 above (with no Round 2 input, cell 2 sets `R2` to the Round 1 root), then:
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
python src/round2.py all --rehearsal --ckpt "$CKPT" --r1_root "$R1" --r1_cfg "$R1CFG" --device 0 \
       --time 0.25 --batch 6 --workers 4 --rehearsal_test 300 --expect_test_tiles 1636 2>&1 \
       | grep -v "predicted\|it/s\]" | tee /kaggle/working/rehearsal_log.txt
ls -la /kaggle/working/r2_rehearsal/submit_r2_REHEARSAL
rm -rf /kaggle/working/r2_rehearsal/yolo /kaggle/working/r2_rehearsal/fake_r2   # keep the Output listing small
```
The last lines print the time of every step and the extrapolated inference time for 1636 test tiles. Add
`--time 3` to get the real total. The rehearsal scores mean nothing, because the "new" classes are objects the Round 1
model already knows. It tests the code paths and the timings.
