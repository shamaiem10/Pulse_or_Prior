"""Stage 6: every results table from saved predictions (no model is re-run).

    python scripts/10_compute_metrics.py
Writes results/tables/*.csv and prints them. summary_clean.csv is the
pre-registered sensitivity analysis: windows whose oximeter wave has SNR < 0 dB removed.
"""
import _bootstrap  # noqa: F401
import json
import sys

import pandas as pd

from por import metrics, paths
from por.io import write_csv

CLEAN_MIN_SNR_DB = 0.0

EXPS = {"E1": ("E1_standard", "standard"), "E2a": ("E2a_shift_low2high", "hr_low2high"),
        "E2b": ("E2b_shift_high2low", "hr_high2low"), "E4": ("E4_shuffled", "standard"),
        "E5": ("E5_frozen", "standard")}


def main() -> int:
    splits = json.loads(paths.SPLITS_JSON.read_text())["splits"]
    win = pd.read_csv(paths.WINDOWS_CSV)
    out = {"summary": [], "summary_clean": [], "person_swap": [], "by_range": []}
    noisy = set(map(tuple, win[win.true_snr_db < CLEAN_MIN_SNR_DB][metrics.KEY].values))
    for exp, (folder, split) in EXPS.items():
        pdir = paths.REPO / "experiments" / folder / "predictions"
        if not any(f for f in pdir.glob("*.csv") if "SMOKE" not in f.name):
            print(f"{exp}: no predictions yet")
            continue
        df = metrics.load_predictions(pdir)
        metrics.check_same_windows(df, win[win.subject.isin(splits[split]["test"])])
        if metrics.GUESS not in set(df.method):  # E4/E5: skill relative to the E1 guess
            e1 = metrics.load_predictions(paths.REPO / "experiments" / "E1_standard" / "predictions")
            df_s = pd.concat([df, e1[e1.method == metrics.GUESS]], ignore_index=True)
        else:
            df_s = df
        keep = ~df_s[metrics.KEY].apply(tuple, axis=1).isin(noisy)
        for name, t in (("summary", metrics.summary(df_s)), ("summary_clean", metrics.summary(df_s[keep])),
                        ("person_swap", metrics.person_swap(df)), ("by_range", metrics.by_range(df))):
            if df_s is not df and name.startswith("summary"):
                t = t[t.method != metrics.GUESS]
            out[name].append(t.assign(exp=exp))
    for name, parts in out.items():
        if parts:
            t = pd.concat(parts, ignore_index=True)
            t = t[["exp"] + [c for c in t.columns if c != "exp"]]
            write_csv(t.round(3), paths.REPO / "results" / "tables" / f"{name}.csv")
            print(f"\n== {name}\n{t.round(2).to_string(index=False)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
