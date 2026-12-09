"""Stage 4: run the E1-trained models (no retraining) on the shuffled (E4) and
frozen (E5) copies of the 12 standard-split test videos.

    python scripts/08_run_break_tests.py --model tscan [--seed 100]

Needs: E1 trained (06_train_eval.py --exp E1) and perturbed caches (run_perturbed_preprocess.cmd).
Writes experiments/E4_shuffled|E5_frozen/predictions/<model>_s<seed>.csv
"""
import _bootstrap  # noqa: F401
import argparse
import os
import re
import subprocess
import sys

import pandas as pd

from por import collect, mirror, paths, toolbox
from por.io import write_csv

KINDS = {"E4": ("E4_shuffled", "shuffled"), "E5": ("E5_frozen", "frozen")}


def last_checkpoint(run_dir):
    cks = list(run_dir.rglob("*_Epoch*.pth"))
    assert cks, f"no checkpoints under {run_dir} - train E1 first"
    return max(cks, key=lambda p: int(re.search(r"_Epoch(\d+)\.pth$", p.name).group(1)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(toolbox.MODELS), required=True)
    ap.add_argument("--seed", type=int, default=100)
    a = ap.parse_args()
    run = f"{a.model}_s{a.seed}"
    ckpt = last_checkpoint(paths.get("toolbox_runs") / "E1_standard" / run)
    print(f"Model: {ckpt}")

    for exp, (folder, kind) in KINDS.items():
        cache_name = f"{toolbox.MODELS[a.model]['cache_name']}_{kind}"
        cache_dir = mirror.mirror(cache_name)
        files = sorted(map(str, cache_dir.glob("*_input*.npy")))
        assert files, f"empty perturbed cache {cache_dir}"
        lst = paths.get("filelists") / a.model / f"{kind}_test.csv"
        write_csv(pd.DataFrame({"input_files": files}), lst)

        run_dir = paths.get("toolbox_runs") / folder / run
        cfg = toolbox.experiment_config(a.model, test_list=lst, log_dir=run_dir, run_name=f"{folder}_{run}",
                                        model_path=ckpt.as_posix(), cache_name=cache_name)  # toolbox splits MODEL_PATH on "/"
        exp_dir = paths.REPO / "experiments" / folder
        cfg_path = toolbox.write(cfg, exp_dir / "configs" / f"{run}.yaml")
        log_path = exp_dir / "logs" / f"{run}.log"
        with open(log_path, "w", encoding="utf-8") as log:
            rc = subprocess.run([sys.executable, "main.py", "--config_file", str(cfg_path)], cwd=toolbox.TOOLBOX,
                                env=os.environ | {"POR_SEED": str(a.seed), "POR_WORKERS": os.environ.get("POR_WORKERS", "0")}, stdout=log,
                                stderr=subprocess.STDOUT).returncode
        if rc:
            print(f"{exp}: toolbox failed, see {log_path}")
            return rc
        pk = sorted(run_dir.rglob("*_outputs.pickle"))
        assert len(pk) == 1, pk
        waves, is_diff = collect.joined_waves(pk[0])
        df = collect.predictions_table(waves, is_diff, {"exp": exp, "split": f"standard_{kind}",
                                                        "method": a.model, "seed": a.seed})
        write_csv(df, exp_dir / "predictions" / f"{run}.csv")
        for wl, g in df.groupby("win_len"):
            e = g.pred_hr - g.true_hr
            print(f"{exp} {kind:8s} [{wl}] MAE {e.abs().mean():.2f} bias {e.mean():+.2f} "
                  f"pred SD {g.pred_hr.std():.2f} no-answer {g.pred_hr.isna().sum()}/{len(g)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
