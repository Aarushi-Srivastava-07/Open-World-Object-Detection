# Kaggle notebook 2: tune unknown post-processing + final submission (GPU, ~20 min)

Run this **after** train-pipeline Version 1 has finished (all cells, incl. train B and its `final_model.pt`).
No training happens here: the lineage stays A → B.

Notebook settings: Accelerator **GPU T4** (one is enough), Internet **ON**, secret `GH_TOKEN` attached. Inputs:
- dataset `mrithikakumar/rs-round1-jpg` (data root: class_list.csv, validate_predictions.py, dataset_A/, test/)
- the **output of train-pipeline Version 1** (Add Input → Notebook Output → your train notebook, Version 1)

Cells in order: 1 → 2 → 3 → 4 → 5 → 6. Everything is deterministic: same inputs give the same `infer.yaml` and
byte-identical CSVs.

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
python -c "import ultralytics, torch, cv2; print(ultralytics.__version__, torch.__version__, cv2.__version__)"
```

### Cell 2: locate inputs (checks with find, writes /kaggle/working/paths.sh)
```python
import glob, os

def one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True), key=lambda h: (len(h), h))  # shortest path first
    print(f"{what}: {hits if hits else 'NOT FOUND'}")
    return hits[0] if hits else ""

DATA = os.path.dirname(one("/kaggle/input/**/rs-round1-jpg/class_list.csv", "class_list.csv"))
A_PU = one("/kaggle/input/**/runs/A_pu/weights/best.pt", "A_pu best.pt")
FINAL = one("/kaggle/input/**/final_model.pt", "final_model.pt") or one("/kaggle/input/**/runs/B/weights/best.pt", "B best.pt")
V1CFG = one("/kaggle/input/**/infer.yaml", "V1 infer.yaml")
RAW = one("/kaggle/input/**/raw_A_pu.pkl", "raw_A_pu.pkl (optional)")
for name, v in [("DATA", DATA), ("A_PU", A_PU), ("FINAL", FINAL), ("V1CFG", V1CFG)]:
    assert v, f"{name} not found: check the notebook inputs"
assert os.path.exists(f"{DATA}/test/tiles.csv") and os.path.exists(f"{DATA}/validate_predictions.py")
print(len(os.listdir(f"{DATA}/test/images")), "test images")
with open("/kaggle/working/paths.sh", "w") as f:
    for k, v in dict(DATA=DATA, A_PU=A_PU, FINAL=FINAL, V1CFG=V1CFG, RAW=RAW).items():
        f.write(f'export {k}="{v}"\n')
print(open("/kaggle/working/paths.sh").read())
```
```bash
%%bash
find /kaggle/input -maxdepth 6 \( -name "*.pt" -o -name "infer.yaml" -o -name "raw_A_pu.pkl" -o -name "tiles.csv" \) | head -30
```

### Cell 3: rebuild the val splits (seeded → identical to Version 1)
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
python src/convert.py --root "$DATA" --out /kaggle/working/yolo | grep -v "per class"
```

### Cell 4: search unknown post-processing on A_pu val (raw predictions cached once)
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
[ -n "$RAW" ] && cp "$RAW" /kaggle/working/raw_A_pu.pkl   # reuse Version 1 predictions if present
python src/score.py --weights "$A_PU" --raw_cache /kaggle/working/raw_A_pu.pkl --class_list "$DATA/class_list.csv" \
       --config "$V1CFG" --save configs/infer.yaml --device 0 --jobs 4 2>&1 | tee /kaggle/working/score_log.txt
cat configs/infer.yaml
```
- The `start:` line re-scores the Version 1 config. It should show OE ≈ 5.63 (mAP_K 0.2475, U_F1 0.032).
- Each `[round r] <group>` line shows the best value of that parameter group.
- `BEST:` is followed by the unknown recall per held-out class.

### Cell 5: final inference on the test JPGs, twice, + validator + determinism diff
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
mkdir -p /kaggle/working/submit
python src/infer.py --weights "$FINAL" --test_dir "$DATA/test" --config configs/infer.yaml --device 0 \
       --out /kaggle/working/submit/submission.csv
python src/infer.py --weights "$FINAL" --test_dir "$DATA/test" --config configs/infer.yaml --device 0 \
       --out /kaggle/working/submission_run2.csv
if cmp -s /kaggle/working/submit/submission.csv /kaggle/working/submission_run2.csv; then
  echo "DETERMINISTIC: both runs byte-identical"; else echo "NOT IDENTICAL"; diff <(sort /kaggle/working/submit/submission.csv) <(sort /kaggle/working/submission_run2.csv) | head; fi
md5sum /kaggle/working/submit/submission.csv /kaggle/working/submission_run2.csv
python -c "
import csv, collections
r = list(csv.DictReader(open('/kaggle/working/submit/submission.csv')))
n = collections.Counter(x['image_id'] for x in r)
print(len(r), 'rows |', sum(x['class_name'] == 'unknown' for x in r), 'unknown |', len(n), 'images | max rows/image', max(n.values()))"
```
Each infer run ends with `validate_predictions.py --tiles test/tiles.csv --classes class_list.csv`; it must print `OK`.
`.tif` inputs go through the same JPEG q95 round-trip (verified pixel-exact), so the organisers' re-run on the
original .tif reproduces these rows.

### Cell 6: package /kaggle/working/submit
```bash
%%bash
source /kaggle/working/paths.sh
cd /kaggle/working/repo
cp "$FINAL" /kaggle/working/submit/final_model.pt
cp configs/infer.yaml /kaggle/working/submit/infer.yaml
cp /kaggle/working/yolo/B.yaml /kaggle/working/submit/data.yaml     # nc=50, names 0-39 + spare_40..49
cp /kaggle/working/score_log.txt requirements.txt /kaggle/working/submit/
git rev-parse HEAD > /kaggle/working/submit/code_commit.txt
python -c "import ultralytics, torch, cv2, sys; print('python', sys.version.split()[0], 'ultralytics', ultralytics.__version__, 'torch', torch.__version__, 'cv2', cv2.__version__)" > /kaggle/working/submit/versions.txt
ls -la /kaggle/working/submit; cat /kaggle/working/submit/versions.txt
```
To reproduce: `python src/infer.py --weights final_model.pt --test_dir <round1>/test --config infer.yaml --out submission.csv`.
