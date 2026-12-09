"""Stage 2: build splits/windows.csv - the one table every method is scored on.

One row per subject x window length x window index, with the true HR from
the oximeter PPG wave computed by por.hr.window_hr (the same function later
applied to every model's wave). Windows are in real seconds (timestamps), since frame
rates vary. Also records the oximeter device's own HR read-out (median of
non-dropout samples) as an independent check of our HR function (plan risk:
"a broken preprocessing step affects every result"). The device read-out
has dropouts and lags, so it is a sanity check only, never the truth.

    python scripts/02_make_windows.py
"""
import _bootstrap  # noqa: F401
import sys

import numpy as np
import pandas as pd

from por import hr, paths, ubfc
from por.io import write_csv
from por.windows import WINDOW_SECONDS, window_bounds

AGREE_BPM = 5.0  # flag windows where our HR and the device read-out differ by more


def main() -> int:
    raw = paths.get("raw_ubfc")
    subjects = pd.read_csv(paths.SUBJECTS_CSV)
    rows = []
    for _, s in subjects.iterrows():
        gt = ubfc.read_ground_truth(raw / s.subject)
        for wname, secs in WINDOW_SECONDS.items():
            for i, (a, b) in enumerate(window_bounds(gt["t"], int(s.covered_frames), secs)):
                true_hr, snr = hr.window_hr(gt["ppg"][a:b], gt["t"][a:b])
                dev = gt["hr_oximeter"][a:b]
                dev = dev[dev >= 30]
                rows.append({
                    "subject": s.subject, "win_len": wname, "win_idx": i,
                    "start": a, "end": b, "n_frames": b - a,
                    "t_start": round(float(gt["t"][a]), 3), "t_end": round(float(gt["t"][b - 1]), 3),
                    "true_hr": round(true_hr, 3), "true_snr_db": round(snr, 2),
                    "oximeter_hr": round(float(np.median(dev)), 3) if len(dev) else np.nan,
                })
    df = pd.DataFrame(rows)
    df["hr_check_diff"] = (df.true_hr - df.oximeter_hr).round(3)
    write_csv(df, paths.WINDOWS_CSV)

    for wname, g in df.groupby("win_len", sort=False):
        per_subj = g.groupby("subject").size()
        bad = g[g.hr_check_diff.abs() > AGREE_BPM]
        print(f"[{wname}] {len(g)} windows, {per_subj.min()}-{per_subj.max()} per subject | "
              f"true HR {g.true_hr.min():.1f}-{g.true_hr.max():.1f} bpm (mean {g.true_hr.mean():.1f}) | "
              f"ours vs device: MAE {g.hr_check_diff.abs().mean():.2f} bpm, "
              f"{len(bad)} windows differ by >{AGREE_BPM:g} bpm")
        if len(bad):
            print(bad[["subject", "win_idx", "true_hr", "oximeter_hr", "true_snr_db"]].to_string(index=False))
    print(f"-> {paths.WINDOWS_CSV}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
