# Pulse or Prior?

Does a deep rPPG model read the pulse, or output a typical heart rate? UBFC-rPPG only.

Plan: see docs/ (execution plan). Pre-registration: prereg/. Paths: paths.yaml.

| Folder | Holds |
|---|---|
| prereg/ | Decision thresholds + protocol, frozen before first full run |
| configs/base, configs/generated | Toolbox YAML templates and the per-experiment configs made from them |
| splits/ | splits.json (standard, low->high, high->low) |
| src/por/ | Our analysis code |
| scripts/ | Numbered stage scripts 01-11, run in order |
| experiments/E*/ | Per experiment: configs, predictions.csv, logs |
| results/ | Final tables and figures |
| third_party/ | Pinned rPPG-Toolbox clone (not committed) |
| patches/ | Windows patches applied to the toolbox |
| report/, presentation/, docs/ | Write-up, slides, plan and checklist |

Large files live in G:/PulseOrPrior_Data (cache, file lists, perturbed videos, checkpoints).

## Run order

Long steps run detached (Windows `.cmd` launchers) and are resumable - re-run them after any crash.

| Stage | Command | Output |
|---|---|---|
| tests | `$PY -m pytest -q tests` | 14 unit tests |
| 01 | `$PY scripts/01_check_data.py` | `splits/subjects.csv` |
| 02 | `$PY scripts/02_make_windows.py` | `splits/windows.csv` (10 s / 30 s windows, true HR) |
| 03 | `$PY scripts/03_make_splits.py` | `splits/splits.json` |
| 04 | `scripts/run_preprocess_all.cmd` (wraps `04_preprocess.py`) | one toolbox cache per model on G: |
| 05 | `$PY scripts/05_make_filelists.py` | per-split file lists into the caches |
| 06 | `$PY scripts/06_train_eval.py --exp E1 --model tscan [--smoke]` (also E2a, E2b; physnet) | `experiments/E*/predictions/<model>_s<seed>.csv` |
| 07 | `scripts/run_perturbed_preprocess.cmd` (wraps `07_make_perturbed.py` + `04`) | shuffled / frozen test videos + caches |
| 08 | `$PY scripts/08_run_break_tests.py --model tscan` | E4 / E5 predictions |
| 09 | `scripts/run_baselines.cmd` (wraps `09_baselines.py`) | `experiments/E1,E2a,E2b/predictions/baselines.csv` |
| 10 | `$PY scripts/10_compute_metrics.py` | `results/tables/{summary,person_swap,by_range}.csv` |
| 11 | `$PY scripts/11_verdict.py` | `results/tables/verdict.csv` |

Logs of detached jobs: `G:/PulseOrPrior_Data/logs/`.

Setting up the toolbox (pinned commit b7500b8):

```bash
git clone https://github.com/ubicomplab/rPPG-Toolbox.git third_party/rPPG-Toolbox
cd third_party/rPPG-Toolbox && git checkout b7500b8
git apply ../../patches/windows_lowmem.patch ../../patches/seed_from_env.patch
```

Changes from the execution plan are listed in prereg/protocol.md.
