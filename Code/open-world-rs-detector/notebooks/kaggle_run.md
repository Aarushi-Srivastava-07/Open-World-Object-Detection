# Kaggle run: 2x T4, one 12 h session (~8.5 h used)

Notebook settings: Accelerator **GPU T4 x2**, Internet **ON**, input dataset `mrithikakumar/rs-round1-jpg`
(mounted read-only at `/kaggle/input/datasets/mrithikakumar/rs-round1-jpg`), and under
**Add-ons → Secrets** a secret named `GH_TOKEN` (GitHub token with read access to the private repo) attached to
this notebook.

Order:
1. **Interactive session**: run cells 1 → 2 → 3 (smoke test, ~12 min) and check the numbers.
2. **Full run**: delete cell 3 (or leave it, costs ~12 min), then **Save Version → Save & Run All (commit)**.
   Cells 1, 2, 4, 5, 6 run headless and `/kaggle/working` is kept as output.

Defaults: `cache=False` (RAM caching A at 1024 is ~30 GB per process, which crashes with 2 processes; disk cache
doesn't fit in /kaggle/working), `workers=2` per process (two runs share 4 CPUs).

| time | GPU 0 (submission lineage) | GPU 1 (tuning only) |
|---|---|---|
| 0 – 6 h | train **A** on full dataset_A (all 30 base classes) | train **A_pu** (12/24/27 held out), 4.5 h |
| ~4.6 h | | score.py on A_pu val → `configs/infer.yaml` |
| 6 – 8.3 h | pseudo_B → train **B** from A best.pt (2 h) | idle |
| ~8.4 h | infer.py → `submission.csv` + official validator | |

---

### Cell 1: setup (Python cell, private repo via Kaggle secret)
```python
import subprocess
from kaggle_secrets import UserSecretsClient

t = UserSecretsClient().get_secret("GH_TOKEN")
r = subprocess.run(["git", "clone", "-q", f"https://{t}@github.com/Mrithikahub/open-world-rs-detector.git",
                    "/kaggle/working/repo"], capture_output=True, text=True)
print("clone ok" if r.returncode == 0 else r.stderr.replace(t, "***"))
# strip the token from .git/config: /kaggle/working is saved as notebook output
subprocess.run(["git", "-C", "/kaggle/working/repo", "remote", "set-url", "origin",
                "https://github.com/Mrithikahub/open-world-rs-detector.git"], check=True)
del t
```
```bash
%%bash
cd /kaggle/working/repo && git log --oneline -1
pip install -q -r requirements.txt
nvidia-smi --query-gpu=index,name,memory.total --format=csv
free -g | head -2; nproc
python -c "import ultralytics, torch, cv2; print(ultralytics.__version__, torch.__version__, cv2.__version__)"
```

### Cell 2: convert (writes /kaggle/working/yolo)
```bash
%%bash
cd /kaggle/working/repo
python src/convert.py      # defaults: --root /kaggle/input/datasets/mrithikakumar/rs-round1-jpg --out /kaggle/working/yolo
```

### Cell 3: SMOKE TEST (~12 min): both runs in parallel, 10 % of train tiles, 10 min cap
```bash
%%bash
cd /kaggle/working/repo
# GPU / RAM monitor every 30 s
(while true; do echo "$(date +%T) $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ') \
 | RAM $(free -g | awk '/Mem/{print $3"/"$2" GB"}')"; sleep 30; done) > /kaggle/working/smoke_mon.txt 2>&1 &
MON=$!
python src/train_A.py --data /kaggle/working/yolo/A_pu.yaml --name A_pu_smoke --device 1 --time 0.17 \
       --fraction 0.1 --plan_hours 4.5 --no_resume > /kaggle/working/smoke_A_pu.txt 2>&1 &
PU=$!
python src/train_A.py --data /kaggle/working/yolo/A.yaml --name A_smoke --device 0 --time 0.17 \
       --fraction 0.1 --plan_hours 6 --no_resume > /kaggle/working/smoke_A.txt 2>&1
wait $PU; kill $MON
echo "=== A (GPU0) ===";    grep "epoch-stats\|OOM\|Error\|no external" /kaggle/working/smoke_A.txt
echo "=== A_pu (GPU1) ==="; grep "epoch-stats\|OOM\|Error\|no external" /kaggle/working/smoke_A_pu.txt
echo "=== monitor (peak) ==="; cat /kaggle/working/smoke_mon.txt
rm -rf /kaggle/working/runs/A_smoke /kaggle/working/runs/A_pu_smoke
```
What to look for:
- Each `[epoch-stats]` line shows the train and val seconds, `gpu_peak` (must stay below ~14.5 GB on a 15 GB T4) and RAM.
  It also shows `est. full-data epoch` and `6h cap -> ~N epochs` (A) / `4.5h cap -> ~N epochs` (A_pu).
  Trust epochs 2+ (epoch 1 includes warm-up and dataloader start).
- System RAM in the monitor must stay well under ~30 GB.
- GPU utilisation persistently < 60 % means the 2 CPU workers are the bottleneck (expected with 4 CPUs).
- Smoke test ran at batch 8: peak 15.0–15.4 GB of ~16 GB. Cells 4–5 use **`--batch 6`** (also the script default) for
  headroom on dense mosaics. If an OOM still happens mid-run, the script logs `OOM at batch=6 -> resuming ...` and
  **resumes from last.pt** at batch 4 (then 2). It keeps the epoch, optimizer and EMA state and loses at most the current epoch.

### Cell 4: full training: A (GPU0) ‖ A_pu then score.py (GPU1)
```bash
%%bash
cd /kaggle/working/repo
nohup sh -c "python src/train_A.py --data /kaggle/working/yolo/A_pu.yaml --device 1 --time 4.5 --batch 6 && \
             python src/score.py --weights /kaggle/working/runs/A_pu/weights/best.pt --split A_pu --device 1 \
                    --raw_cache /kaggle/working/raw_A_pu.pkl" > /kaggle/working/log_A_pu.txt 2>&1 &
python src/train_A.py --data /kaggle/working/yolo/A.yaml --device 0 --time 6 --batch 6 > /kaggle/working/log_A.txt 2>&1
wait
grep "epoch-stats" /kaggle/working/log_A.txt | tail -2
grep -A7 "top 5" /kaggle/working/log_A_pu.txt
grep -h "no external weights\|WARNING: unexpected" /kaggle/working/log_A*.txt
cat configs/infer.yaml
```

### Cell 5: pseudo-label B, train B (continues from A, never re-init; GPU1 is free so 4 workers)
```bash
%%bash
cd /kaggle/working/repo
python src/pseudo_B.py --weights /kaggle/working/runs/A/weights/best.pt --device 0
python src/train_B.py  --weights /kaggle/working/runs/A/weights/best.pt --device 0 --time 2 --batch 6 --workers 4 \
       > /kaggle/working/log_B.txt 2>&1
grep "epoch-stats" /kaggle/working/log_B.txt | tail -2; tail -2 /kaggle/working/log_B.txt
```

### Cell 6: inference + official validator
```bash
%%bash
cd /kaggle/working/repo
python src/infer.py --weights /kaggle/working/runs/B/weights/best.pt --device 0 --out /kaggle/working/submission.csv
cp /kaggle/working/runs/B/weights/best.pt /kaggle/working/final_model.pt
cp configs/infer.yaml /kaggle/working/infer.yaml
head -3 /kaggle/working/submission.csv; wc -l /kaggle/working/submission.csv
```
infer.py runs `validate_predictions.py --tiles test/tiles.csv --classes class_list.csv` and exits non-zero if invalid.

### Optional: known-class mAP of the final model on A val / B val
```bash
python src/score.py --weights /kaggle/working/runs/B/weights/best.pt --split A --save ''
python src/score.py --weights /kaggle/working/runs/B/weights/best.pt --split B --save ''
```

### New session / crash
Add the previous version's output as an input, rerun cells 1–2, then the same train command plus
`--resume_from /kaggle/input/<prev-output>/runs/A/weights/last.pt`. Finished runs are detected and skipped.
