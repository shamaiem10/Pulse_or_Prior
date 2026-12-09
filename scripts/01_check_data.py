"""Stage 2, task 1: check all 42 UBFC-rPPG subjects before anything else.

Hard checks per subject: vid.avi and ground_truth.txt exist, the video
opens, 640x480, one ground-truth sample per video frame, container fps and
timestamp rate agree. Reported, not failed: frame rates differ from the
nominal 30 fps (23-30 fps in UBFC) and timestamp gaps (dropped frames);
por.hr handles both by resampling on real timestamps.
Writes splits/subjects.csv. Exits non-zero if any check fails.

    python scripts/01_check_data.py
"""
import _bootstrap  # noqa: F401
import sys

import numpy as np
import pandas as pd

from por import paths, ubfc
from por.io import write_csv
from por.windows import covered_frames

EXPECTED_N = 42


def main() -> int:
    raw = paths.get("raw_ubfc")
    subjects = ubfc.list_subjects(raw)
    problems, rows = [], []
    if len(subjects) != EXPECTED_N:
        problems.append(f"found {len(subjects)} subject folders, expected {EXPECTED_N}")

    for s in subjects:
        d = raw / s
        missing = [f for f in ("vid.avi", "ground_truth.txt") if not (d / f).exists()]
        if missing:
            problems.append(f"{s}: missing {missing}")
            continue
        v = ubfc.video_info(d)
        gt = ubfc.read_ground_truth(d)
        gt_fs = (len(gt["t"]) - 1) / (gt["t"][-1] - gt["t"][0])
        row = {
            "subject": s,
            "subject_id": ubfc.subject_id(s),
            "n_frames": v["n_frames"],
            "fps": round(v["fps"], 3),
            "width": v["width"],
            "height": v["height"],
            "gt_len": len(gt["ppg"]),
            "gt_fs": round(gt_fs, 3),
            "duration_s": round(float(gt["t"][-1] - gt["t"][0]), 2),
            "covered_frames": covered_frames(v["n_frames"]),
            "max_frame_gap_s": round(float(np.max(np.diff(gt["t"]))), 3),
            "oximeter_dropout_frac": round(float(np.mean(gt["hr_oximeter"] < 30)), 3),
        }
        rows.append(row)
        if not v["opened"]:
            problems.append(f"{s}: video does not open")
        if (v["width"], v["height"]) != (640, 480):
            problems.append(f"{s}: size {v['width']}x{v['height']}")
        if row["gt_len"] != row["n_frames"]:
            problems.append(f"{s}: {row['gt_len']} ground-truth samples vs {row['n_frames']} frames")
        if abs(gt_fs - v["fps"]) > 0.5:
            problems.append(f"{s}: video {v['fps']:.2f} fps vs ground-truth {gt_fs:.2f} Hz")
        print(f"{s:10s} frames={row['n_frames']:5d} gt={row['gt_len']:5d} gt_fs={gt_fs:6.2f} "
              f"gap={row['max_frame_gap_s']:.3f}s oxi_dropout={row['oximeter_dropout_frac']:.2f}")

    df = pd.DataFrame(rows)
    write_csv(df, paths.SUBJECTS_CSV)
    print(f"\n{len(df)} subjects, {df.n_frames.sum()} frames, "
          f"duration {df.duration_s.min():.1f}-{df.duration_s.max():.1f} s -> {paths.SUBJECTS_CSV}")
    off = df[(df.fps - 30).abs() > 0.5]
    print(f"Frame rate: {df.fps.min():.2f}-{df.fps.max():.2f} fps (median {df.fps.median():.2f}); "
          f"{len(off)} subjects >0.5 fps from 30: {', '.join(off.subject)}")
    print(f"Oximeter HR read-out has dropouts (<30 bpm) in {int((df.oximeter_dropout_frac > 0).sum())} subjects")
    if problems:
        print("\nPROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
