# Pulse or Prior?

Does a deep rPPG model read the pulse, or output a typical heart rate? UBFC-rPPG only.

Pre-registration: prereg/. Paths: paths.yaml.

| Folder | Holds |
|---|---|
| prereg/ | Decision thresholds + protocol, frozen before first full run |
| configs/generated | Per-experiment toolbox configs |
| splits/ | splits.json (standard, low->high, high->low) |
| src/por/ | Our analysis code |
| scripts/ | Numbered stage scripts 01-12, run in order |
| experiments/E*/ | Per experiment: configs, predictions.csv, logs |
| results/ | Final tables and figures |
| third_party/ | Pinned rPPG-Toolbox clone (not committed) |
| patches/ | Windows patches applied to the toolbox |

Large files live in G:/PulseOrPrior_Data (cache, file lists, perturbed videos, checkpoints).

## Setup

Needs Windows, Python 3.11 and an NVIDIA GPU with CUDA (training was run with torch 2.2.2+cu121).

1. **Clone and make a virtual environment**

   ```bash
   git clone https://github.com/shamaiem10/Pulse_or_Prior.git
   cd Pulse_or_Prior
   py -3.11 -m venv .venv
   .venv\Scripts\activate
   pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
   pip install -r requirements.txt
   ```

   `$PY` in the commands below means this environment's Python (`.venv\Scripts\python.exe`).

2. **Set up the rPPG-Toolbox** (pinned commit b7500b8, with our Windows patches)

   ```bash
   git clone https://github.com/ubicomplab/rPPG-Toolbox.git third_party/rPPG-Toolbox
   cd third_party/rPPG-Toolbox && git checkout b7500b8
   git apply ../../patches/windows_lowmem.patch ../../patches/seed_from_env.patch
   pip install -r requirements.txt
   cd ../..
   ```

3. **Get the dataset.** Request UBFC-rPPG (DATASET_2, 42 subjects) from its authors and extract it so each subject has its own folder (`subject1/vid.avi`, `subject1/ground_truth.txt`, ...).

4. **Edit `paths.yaml`.** It points to the original machine's drives. Set `raw_ubfc` to the extracted dataset and point `data_root`, `cache`, `filelists`, `perturbed`, `checkpoints`, `toolbox_runs` and `train_cache` to folders on your machine (they need tens of GB; put `train_cache` on a fast internal drive).

5. **Edit the `.cmd` launchers** in `scripts/`. Each sets the repo folder (`cd /d ...`), the Python path (`set PY=...`) and the log folder at the top; change these to your own.

6. **Check the install:** `$PY -m pytest -q tests` should pass all 14 tests.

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
| 12 | `$PY scripts/12_attribution.py` (optional, exploratory) | `results/tables/attribution.csv`, `results/figures/ig_*.png` |

Logs of detached jobs: `G:/PulseOrPrior_Data/logs/`.

Changes from the execution plan are listed in prereg/protocol.md.
