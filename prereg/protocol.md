# Protocol - LOCKED as `prereg-v1` (2026-12-09), before any model training

## Fixed choices
| Item | Choice |
|---|---|
| Data | UBFC-rPPG Dataset 2, all 42 subjects (`splits/subjects.csv`) |
| Models | TS-CAN (72x72, chunk 180), PhysNet (72x72, chunk 128); toolbox UBFC train-config templates otherwise |
| Toolbox | rPPG-Toolbox commit b7500b8 + `patches/windows_lowmem.patch` + `patches/seed_from_env.patch` |
| Face crop | Toolbox Haar cascade, large box x1.5, detected ONCE on frame 0 (no dynamic detection) |
| Epoch choice | Last epoch (`USE_LAST_EPOCH: True`); no validation set, test never used for selection |
| Seeds | `POR_SEED` = 100 (primary); extra seeds 101, 102 if time allows |
| Splits | `splits/splits.json` (standard = first 30 by subject NUMBER; HR shift = lower/upper 21 by mean 10 s true HR) |
| Windows | `splits/windows.csv`: 10 s and 30 s of real time, non-overlapping, inside frames both models predict |
| HR estimator | `src/por/hr.py::window_hr`, identical for oximeter, models, POS/CHROM, all baselines |

## Changes from the execution plan (and why)
1. **Both models at 72x72** (plan: TS-CAN 36x36, PhysNet 128x128) - the toolbox's own UBFC configs and released
   weights use 72x72 for both. Same input size for both models; PhysNet cache ~4x smaller.
2. **Window length set at evaluation, not via chunk length** - models keep their native input chunk; the
   predicted wave is joined per video and cut into 10 s / 30 s windows. No PhysNet retraining on 300/900-frame
   inputs; E7 needs no retraining.
3. **Windows in real seconds from timestamps; HR on a uniform 30 Hz resampled grid** - UBFC is NOT a fixed
   30 fps: 23.2-30.0 fps across subjects (subjects 25-27 ~23 fps), with dropped-frame gaps up to 0.58 s.
   Assuming 30 fps overstates HR by up to ~29% for those subjects. The toolbox's own metrics assume
   `FS: 30`, so they are NOT used; all metrics come from our evaluator.
4. **HR band 0.7-4.0 Hz (42-240 bpm)** instead of the toolbox's 0.75-2.5 Hz - a narrow band is itself a
   prior and would mask prior-driven answers in E4/E5.
5. **One shared preprocessed cache per model, per-split file lists** - the toolbox names its cache without the
   data path (silent cache collisions across splits) and splits by ALPHABETICAL glob order
   (subject1, subject10, ...), so BEGIN/END fractions are never used. Each split is a toolbox
   `FILE_LIST_PATH` CSV pointing into the shared cache.
6. **Perturbed copies keep frame 0 in place** (shuffle permutes frames 1..N-1; frozen repeats frame 0, not
   the middle frame) - the face box is detected on frame 0, so the crop is identical to the original and
   only temporal content changes. (Bloom lesson: crop changes alone moved TS-CAN error substantially.)
7. **Truth = oximeter PPG wave through our HR function.** The device's HR read-out has dropouts (4 subjects)
   and lag; it is stored in `windows.csv` only as a sanity check (median gap 3.2 bpm on 10 s windows).

## Preprocessing checks (done 2026-12-08, subject38 dry run)
- Toolbox labels equal the forward difference of the oximeter wave on the same frames (correlation 1.000),
  normalised over the whole video - labels and windows are frame-aligned.
- Face crop visually checked (face centred, x1.5 box).

## Team decisions (2026-12-09)
1. **Plan changes 1-7 above: accepted.**
2. **"About the same"** for E4/E5: error ratio <= 1.25x the same model's E1 error.
3. **No answer** (no measurable HR, e.g. flat output on a frozen video): both reported.
   `MAE` over answered windows (+ coverage); `MAE_strict` scores a no-answer as the worst possible error
   (distance to the far edge of the 42-240 bpm band). If the two give different verdicts -> mixed.
4. **Noisy ground truth:** main analysis on ALL windows; sensitivity analysis (`summary_clean.csv`) without
   windows whose oximeter wave has SNR < 0 dB.

## What had been seen before locking (for transparency)
- Data checks, windows, splits, and the **baseline results** (training-average guess, motion+brightness
  regression, POS, CHROM; all splits). These involve no deep model. E1 guess MAE 9.83 bpm (10 s);
  E2 guess MAE ~27 bpm. No deep-model result of any kind had been produced.

## Other notes
- Standard-split test HR range is 81-110 bpm (mean 95) vs training mean 98.6: the standard test set sits close
  to the training average, which favours the guess baseline. Reported alongside E1.
- Subjects 21 and 27: faces never shown in figures or slides (dataset licence).
