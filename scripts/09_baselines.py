"""Stage 5: no-pulse baselines + POS/CHROM on every split's test windows.

    python scripts/09_baselines.py

1. Per-frame features for all 42 videos (resumable; cached on G:).
2. For each split (E1 standard, E2a, E2b) writes experiments/<exp>/predictions/baselines.csv:
   guess_train_mean      training people's mean true HR (our main guess)
   guess_whole_dataset   mean over ALL 42 people incl. test (literature's stronger guess; reference only)
   motion_brightness_reg linear regression on window motion + brightness, fit on train windows
   pos, chrom            toolbox classical methods (use the video, no training; reference)
"""
import _bootstrap  # noqa: F401
import json
import sys

import numpy as np
import pandas as pd

from por import baselines, frame_features, paths, ubfc
from por.io import write_csv, write_json

EXPS = {"E1": ("E1_standard", "standard"), "E2a": ("E2a_shift_low2high", "hr_low2high"),
        "E2b": ("E2b_shift_high2low", "hr_high2low")}


def load_features(subjects: list[str]) -> dict[str, dict]:
    root = paths.get("data_root") / "frame_features"
    root.mkdir(parents=True, exist_ok=True)
    raw = paths.get("raw_ubfc")
    out = {}
    for s in subjects:
        f = root / f"{s}.npz"
        if not f.exists():
            feats = frame_features.extract(raw / s / "vid.avi")
            tmp = root / f"tmp_{s}.npz"
            np.savez(tmp, **feats)
            tmp.replace(f)
            print(f"features {s}: box {feats['box'].tolist()}, {len(feats['rgb'])} frames", flush=True)
        out[s] = dict(np.load(f))
    return out


def main() -> int:
    subj = pd.read_csv(paths.SUBJECTS_CSV).set_index("subject")
    splits = json.loads(paths.SPLITS_JSON.read_text())["splits"]
    win = pd.read_csv(paths.WINDOWS_CSV)
    feats = load_features(list(subj.index))
    for s, f in feats.items():
        assert len(f["rgb"]) == subj.loc[s, "n_frames"], f"{s}: feature frames != video frames"
    win = baselines.window_features(win, feats)
    raw = paths.get("raw_ubfc")
    t = {s: ubfc.read_ground_truth(raw / s)["t"] for s in subj.index}
    bvp = {m: {s: baselines.classical_bvp(feats[s]["rgb"], float(subj.loc[s, "fps"]), m) for s in subj.index}
           for m in ("pos", "chrom")}

    whole_mean = {wl: g.true_hr.mean() for wl, g in win.groupby("win_len")}
    info = {}
    for exp, (folder, split) in EXPS.items():
        parts = []
        for wl, g in win.groupby("win_len"):
            tr = g[g.subject.isin(splits[split]["train"])]
            te = g[g.subject.isin(splits[split]["test"])]
            parts.append(baselines.guess(tr, te, tr.true_hr.mean(), "guess_train_mean"))
            parts.append(baselines.guess(tr, te, whole_mean[wl], "guess_whole_dataset"))
            reg, reg_info = baselines.regression(tr, te)
            parts.append(reg)
            info[f"{exp}_{wl}"] = {"train_mean_hr": round(tr.true_hr.mean(), 3), "regression": reg_info}
            for m in ("pos", "chrom"):
                parts.append(baselines.classical(te, bvp[m], t, m))
        df = pd.concat(parts, ignore_index=True)
        df.insert(0, "split", split)
        df.insert(0, "exp", exp)
        out = paths.REPO / "experiments" / folder / "predictions" / "baselines.csv"
        write_csv(df, out)
        summ = (df.assign(err=df.pred_hr - df.true_hr).groupby(["win_len", "method"])
                .err.agg(MAE=lambda e: e.abs().mean(), bias="mean", n="count", n_nan=lambda e: e.isna().sum()))
        print(f"\n== {exp} ({split}) -> {out}\n{summ.round(2).to_string()}")
    write_json(info, paths.REPO / "results" / "tables" / "baseline_fit_info.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
