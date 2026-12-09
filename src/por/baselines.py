"""Methods that do not read the pulse (guesses, regression) and the classical
POS / CHROM reference. All are scored on the SAME windows.csv rows as the models.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from por import hr, toolbox

REG_FEATURES = ["motion_mean", "brightness_mean"]


def guess(train_win: pd.DataFrame, test_win: pd.DataFrame, value: float, name: str) -> pd.DataFrame:
    out = test_win[["subject", "win_len", "win_idx", "true_hr"]].copy()
    out["method"], out["pred_hr"] = name, round(value, 3)
    return out


def window_features(win: pd.DataFrame, feats: dict[str, dict]) -> pd.DataFrame:
    win = win.copy()
    win["motion_mean"] = [feats[r.subject]["motion"][max(r.start, 1):r.end].mean() for r in win.itertuples()]
    win["brightness_mean"] = [feats[r.subject]["brightness"][r.start:r.end].mean() for r in win.itertuples()]
    return win


def regression(train_win: pd.DataFrame, test_win: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Linear regression of true HR on motion + brightness, fit on train windows only."""
    reg = LinearRegression().fit(train_win[REG_FEATURES], train_win.true_hr)
    out = test_win[["subject", "win_len", "win_idx", "true_hr"]].copy()
    out["method"] = "motion_brightness_reg"
    out["pred_hr"] = reg.predict(test_win[REG_FEATURES]).round(3)
    info = {"coef": dict(zip(REG_FEATURES, reg.coef_.round(4).tolist())), "intercept": round(float(reg.intercept_), 3),
            "train_r2": round(float(reg.score(train_win[REG_FEATURES], train_win.true_hr)), 4)}
    return out, info


def classical_bvp(rgb: np.ndarray, fps: float, method: str) -> np.ndarray:
    """Toolbox's own POS_WANG / CHROME_DEHAAN, fed the face-box RGB trace
    (as (N,1,1,3) frames: their spatial mean IS the trace)."""
    if str(toolbox.TOOLBOX) not in sys.path:
        sys.path.insert(0, str(toolbox.TOOLBOX))
    from unsupervised_methods.methods.CHROME_DEHAAN import CHROME_DEHAAN
    from unsupervised_methods.methods.POS_WANG import POS_WANG

    frames = rgb.reshape(-1, 1, 1, 3).astype(np.float64)
    fn = {"pos": POS_WANG, "chrom": CHROME_DEHAAN}[method]
    return np.asarray(fn(frames, fps)).ravel()


def classical(test_win: pd.DataFrame, bvp: dict[str, np.ndarray], t: dict[str, np.ndarray], method: str) -> pd.DataFrame:
    rows = []
    for r in test_win.itertuples():
        w = bvp[r.subject]
        if r.end > len(w):
            pred, snr = float("nan"), float("nan")  # method output shorter than the window
        else:
            pred, snr = hr.window_hr(w[r.start:r.end], t[r.subject][r.start:r.end])
        rows.append({"subject": r.subject, "win_len": r.win_len, "win_idx": r.win_idx, "true_hr": r.true_hr,
                     "method": method, "pred_hr": round(pred, 3), "pred_snr_db": round(snr, 2)})
    return pd.DataFrame(rows)
