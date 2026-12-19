# Round 2 day checklist (17 Dec, IIT Bombay)

Runtime measured in the rehearsal (15 Dec, T4 x2): **total = `--time` + ~16 min**. The fallback CSV is ready ~12 min
after the start.

Training defaults, from rehearsal v2: **lr0 0.005, new-class tiles ×8**, no warmup, 30 % A/B replay.

**Main risk: new classes learn slowly.** In rehearsal v2, 17 epochs (0.6 h) were not enough. New-class scores stayed
below 1e-4, so the CSV had 0 new-class rows (still valid). On the day **use the largest `--time` the window allows**:
3 h gives ~90 epochs, ~5× more. The new-class rows are then mainly a bonus; the old classes and unknowns are unchanged.

## `--time` for the training cap
`--time` (hours) = window − 16 min (pipeline) − 25 min (queue ~3, download + upload ~10, safety ~12) − time to upload
the Round 2 data, if that counts against the window.

| window (from Save & Run All to deadline) | `--time` |
|---|---|
| 3 h | 2.3 |
| 3 h 45 min or more | **3** (default) |
| 4 h | 3.3 |
| 5 h | 4.3 |

The pseudo, prepare and inference times grow with the Round 2 tile count. If Round 2 has more than ~2,000 train or test
tiles, take 10 min more off `--time`.

## The day before (16 Dec)
- [ ] Kaggle GPU quota has ≥ 5 h left (Settings → Accelerator quota).
- [ ] In the web UI, create notebook `r2-final` from `notebooks/kaggle_round2.md` cells 1-5:
  - Settings: GPU T4 x2, Internet ON, secret `GH_TOKEN` attached.
  - Inputs: `mrithikakumar/rs-round1-jpg`, `mrithikakumar/r1-checkpoint` (private, already created).
  - Quick Save only; don't run it.
- [ ] `git pull` is not needed: cell 1 clones `main` at run time.

## On the day
1. [ ] Get the Round 2 data. Check the layout:
   - `class_list.csv` with header `class_id,label`;
   - `validate_predictions.py`;
   - training folder(s) with `images/` + `labels/*.json`;
   - `test/` with `tiles.csv` + `images/`.

   If the tiles are .tif and too big to upload, convert them to JPG q95 exactly as in Round 1 (`cv2.imencode('.jpg', im,
   [cv2.IMWRITE_JPEG_QUALITY, 95])`). infer.py gives identical rows for .tif and that JPG.
2. [ ] Upload it as a **private** Kaggle dataset and add it as an input to `r2-final`. If the organisers provide it on
   Kaggle, just add it.
3. [ ] In cell 4 set `--time` from the table above. Then Save Version → **Save & Run All**. Write down the start time.
4. [ ] Watch the Logs tab. These lines must appear:
   - cell 2: `Round 1 checkpoint: … 54764db8be97193eab6fda897afd32cd`;
   - cell 3: the class diff with 10 `new labels` and no `CLASS LIST CHECK FAILED`. If it fails, fix the flags
     (`--r2_class_list`, `--r2_train`, `--r2_test`) and rerun;
   - cell 4: `check: all 355 tensors equal the Round 1 checkpoint at start (no re-init)`, no `OOM`, and
     `[epoch-stats]` lines every ~2 min;
   - after ~12 min: `FALLBACK ready` in `/kaggle/working/r2_fallback_log.txt`. That's the backup CSV.
5. [ ] When it finishes, cell 5 must show:
   - `OK: … The file is valid` twice;
   - `DETERMINISTIC: byte-identical`;
   - the `tune` table for slots 40-49 (AP50, boxes ≥ 0.3 / in the band) and `new-class rows` in the infer summary.
     If they are 0, the CSV is still valid, with the same old-class and unknown rows. Optionally rerun
     `tune --new_floor 0.001` + `infer` + `package` (~6 min). It can only add new-class rows: they come after all
     other rows under the 1000-row cap, and the conflict rule still applies.
6. [ ] Download `r2/submit_r2/submission.csv` from the Output tab, check its md5 against the cell 5 `md5sum` line, and
   submit it.
7. [ ] Keep the whole `submit_r2/` folder: final_model_r2.pt, infer.yaml, data.yaml, class_map.csv, lineage.json
   (Round 1 md5 → Round 2 md5), timings and logs.

## If something goes wrong
- **Class list format differs:** cell 3 stops with a diff. Pass the right files or folders with
  `--r2_class_list` / `--r2_train` / `--r2_test`.
- **The window will close before training ends:** submit the fallback CSV
  (`r2/fallback/submission_fallback_r1model.csv`, validated, Round 1 model). It has no new classes, but it is valid.
- **The session crashes during training:** new version with the previous output as an input, rerun cells 1-3, then
  cell 4 `train` with `--resume_from /kaggle/input/<prev-output>/r2/runs/R2/weights/last.pt` and a smaller
  `--time`.
- **OOM:** handled automatically: it resumes from last.pt at batch 4, then 2.
