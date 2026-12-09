"""Stage 3: train a model on one split and score it on that split's test people.

    python scripts/06_train_eval.py --exp E1 --model tscan            # full run, seed 100
    python scripts/06_train_eval.py --exp E1 --model tscan --smoke    # 2-epoch pipeline check
    python scripts/06_train_eval.py --exp E1 --model physnet --seed 101

Writes:
  experiments/<exp>/configs/<run>.yaml            exact toolbox config used
  experiments/<exp>/logs/<run>.log                full toolbox output
  experiments/<exp>/predictions/<run>.csv         one row per test window
  G:/PulseOrPrior_Data/toolbox_runs/<exp>/<run>/  checkpoints (every epoch) + raw pickle
"""
import _bootstrap  # noqa: F401
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from por import collect, paths, toolbox
from por.io import write_csv

EXPERIMENTS = {
    "E1": ("E1_standard", "standard"),
    "E2a": ("E2a_shift_low2high", "hr_low2high"),
    "E2b": ("E2b_shift_high2low", "hr_high2low"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", choices=list(EXPERIMENTS), required=True)
    ap.add_argument("--model", choices=list(toolbox.MODELS), required=True)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=None, help="default: toolbox template (30)")
    ap.add_argument("--smoke", action="store_true", help="2 epochs, run name tagged SMOKE")
    a = ap.parse_args()

    folder, split = EXPERIMENTS[a.exp]
    epochs = 2 if a.smoke else a.epochs
    run = f"{a.model}_s{a.seed}" + ("_SMOKE" if a.smoke else "")
    exp_dir = paths.REPO / "experiments" / folder
    run_dir = paths.get("toolbox_runs") / folder / run
    lists = paths.get("filelists") / a.model

    cfg = toolbox.experiment_config(
        a.model, test_list=lists / f"{split}_test.csv", train_list=lists / f"{split}_train.csv",
        log_dir=run_dir, run_name=f"{folder}_{run}", epochs=epochs)
    cfg_path = toolbox.write(cfg, exp_dir / "configs" / f"{run}.yaml")
    log_path = exp_dir / "logs" / f"{run}.log"

    print(f"Training {a.model} on {split} (seed {a.seed}, epochs {cfg['TRAIN']['EPOCHS']}) -> log {log_path}")
    t0 = time.time()
    env = os.environ | {"POR_SEED": str(a.seed), "PYTHONUNBUFFERED": "1",
                         "POR_WORKERS": os.environ.get("POR_WORKERS", "0")}  # 0: no worker re-imports (small page file)
    with open(log_path, "w", encoding="utf-8") as log:
        rc = subprocess.run([sys.executable, "main.py", "--config_file", str(cfg_path)],
                            cwd=toolbox.TOOLBOX, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"Toolbox exit code {rc} after {(time.time() - t0) / 60:.1f} min")
    if rc != 0:
        print("".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines(True)[-25:]))
        return rc

    pickles = sorted(run_dir.rglob("*_outputs.pickle"))
    assert len(pickles) == 1, f"expected one outputs pickle under {run_dir}, found {pickles}"
    waves, is_diff = collect.joined_waves(pickles[0])
    df = collect.predictions_table(waves, is_diff, {
        "exp": a.exp, "split": split, "method": a.model, "seed": a.seed, "epochs": cfg["TRAIN"]["EPOCHS"]})
    out = exp_dir / "predictions" / f"{run}.csv"
    write_csv(df, out)
    for wl, g in df.groupby("win_len"):
        err = g.pred_hr - g.true_hr
        print(f"[{wl}] {g.subject.nunique()} people, {len(g)} windows | MAE {err.abs().mean():.2f} bpm, "
              f"bias {err.mean():+.2f} bpm")
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
