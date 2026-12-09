"""All project metrics, computed only from saved prediction CSVs.

Every method of one experiment must cover EXACTLY the same windows
(subject, win_len, win_idx) - `check_same_windows` refuses otherwise.
Errors are predicted minus true, in bpm.

"No answer" (pred_hr NaN, e.g. a flat output on a frozen video) - both
variants are reported (prereg decision 3):
  MAE         answered windows only, with n_nan / coverage alongside
  MAE_strict  a no-answer counts as the WORST possible error: the distance
              from the true HR to the far edge of the HR search band (42-240 bpm)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from por import hr

KEY = ["subject", "win_len", "win_idx"]
GUESS = "guess_train_mean"
BAND_BPM = (hr.MIN_HZ * 60, hr.MAX_HZ * 60)


def strict_abs_err(g: pd.DataFrame) -> pd.Series:
    worst = np.maximum(g.true_hr - BAND_BPM[0], BAND_BPM[1] - g.true_hr)
    return g.err.abs().fillna(worst)


def load_predictions(pred_dir: Path) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in sorted(pred_dir.glob("*.csv")) if "SMOKE" not in f.name]
    df = pd.concat(frames, ignore_index=True)
    if "seed" not in df:
        df["seed"] = np.nan
    df["seed"] = df["seed"].fillna(-1).astype(int)  # -1 = no seed (baselines)
    df["err"] = df.pred_hr - df.true_hr
    return df


def check_same_windows(df: pd.DataFrame, expected: pd.DataFrame) -> None:
    want = set(map(tuple, expected[KEY].values))
    for (m, s), g in df.groupby(["method", "seed"]):
        got = list(map(tuple, g[KEY].values))
        assert len(got) == len(set(got)), f"{m} seed {s}: duplicate windows"
        missing, extra = want - set(got), set(got) - want
        assert not missing and not extra, f"{m} seed {s}: {len(missing)} missing, {len(extra)} extra windows"


def mdc95(g: pd.DataFrame) -> float:
    """1.96 * sqrt(2) * pooled within-person SD of errors (people with >= 2 windows)."""
    var = g.dropna(subset=["err"]).groupby("subject").err.var(ddof=1).dropna()
    return float(1.96 * np.sqrt(2) * np.sqrt(var.mean())) if len(var) else float("nan")


def summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (wl, m, s), g in df.groupby(["win_len", "method", "seed"]):
        e = g.err.dropna()
        ok = g.dropna(subset=["pred_hr"])
        rows.append({
            "win_len": wl, "method": m, "seed": s,
            "n_people": g.subject.nunique(), "n_windows": len(g), "n_nan": int(g.pred_hr.isna().sum()),
            "coverage": 1 - g.pred_hr.isna().mean(),
            "MAE": e.abs().mean(), "MAE_strict": strict_abs_err(g).mean(), "RMSE": np.sqrt((e**2).mean()), "bias": e.mean(),
            "pearson_r": ok.pred_hr.corr(ok.true_hr) if ok.pred_hr.std() > 0 else np.nan,
            "pred_sd": ok.pred_hr.std(), "MDC95": mdc95(g),
        })
    out = pd.DataFrame(rows)
    guess = out[out.method == GUESS].set_index("win_len").MAE
    out["skill"] = 1 - out.MAE / out.win_len.map(guess)
    out["skill_strict"] = 1 - out.MAE_strict / out.win_len.map(guess)
    return out


def person_swap(df: pd.DataFrame) -> pd.DataFrame:
    """E3. matched = |pred_A - true_A| per window; swapped = mean over other test
    people B of |pred_A - mean true HR of B| (same window length)."""
    rows = []
    for (wl, m, s), g in df.groupby(["win_len", "method", "seed"]):
        g = g.dropna(subset=["pred_hr"])
        person_hr = g.groupby("subject").true_hr.mean()
        swapped = [np.abs(r.pred_hr - person_hr.drop(r.subject)).mean() for r in g.itertuples()]
        matched = g.err.abs().mean()
        rows.append({"win_len": wl, "method": m, "seed": s, "matched": matched,
                     "swapped": float(np.mean(swapped)), "gap": float(np.mean(swapped)) - matched})
    return pd.DataFrame(rows)


def by_range(df: pd.DataFrame) -> pd.DataFrame:
    """E6. Tertiles of TRUE HR over the experiment's test windows (same cut for every method)."""
    rows = []
    for wl, gw in df.groupby("win_len"):
        truth = gw.drop_duplicates(KEY).true_hr
        cuts = np.quantile(truth, [1 / 3, 2 / 3])
        band = pd.cut(gw.true_hr, [-np.inf, *cuts, np.inf], labels=["low", "middle", "high"])
        for (m, s, b), g in gw.assign(band=band).groupby(["method", "seed", "band"], observed=True):
            e = g.err.dropna()
            rows.append({"win_len": wl, "method": m, "seed": s, "band": b,
                         "true_hr_range": f"{g.true_hr.min():.0f}-{g.true_hr.max():.0f}",
                         "n_windows": len(g), "MAE": e.abs().mean(), "bias": e.mean()})
    return pd.DataFrame(rows)
