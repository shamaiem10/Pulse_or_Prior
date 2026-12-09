"""Stage 2: write splits/splits.json (standard, hr_low2high, hr_high2low).

Standard = first 30 subjects by NUMBER, last 12 test.
HR shift = 42 subjects sorted by mean true HR over their 10 s windows
(from windows.csv); lower 21 vs upper 21. Fails if any person is in both
train and test of any split.

    python scripts/03_make_splits.py
"""
import _bootstrap  # noqa: F401
import sys

import pandas as pd

from por import paths, splits, ubfc
from por.io import write_json


def main() -> int:
    subjects = ubfc.list_subjects(paths.get("raw_ubfc"))
    win = pd.read_csv(paths.WINDOWS_CSV)
    mean_hr = win[win.win_len == "10s"].groupby("subject").true_hr.mean().round(2).to_dict()
    assert set(mean_hr) == set(subjects), "windows.csv does not cover every subject"

    low2high, high2low = splits.hr_shift(mean_hr)
    out = {
        "standard": splits.standard(subjects),
        "hr_low2high": low2high,
        "hr_high2low": high2low,
    }
    splits.check(out, subjects)

    for name, sp in out.items():
        tr = [mean_hr[s] for s in sp["train"]]
        te = [mean_hr[s] for s in sp["test"]]
        print(f"{name:12s} train n={len(tr):2d} HR {min(tr):5.1f}-{max(tr):5.1f} (mean {sum(tr)/len(tr):5.1f}) | "
              f"test n={len(te):2d} HR {min(te):5.1f}-{max(te):5.1f} (mean {sum(te)/len(te):5.1f})")
    write_json({"subject_mean_hr_10s": mean_hr, "splits": out}, paths.SPLITS_JSON)
    print(f"No overlaps. -> {paths.SPLITS_JSON}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
