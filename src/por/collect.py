"""Turns a toolbox `*_outputs.pickle` into predictions.csv rows keyed to windows.csv.

The toolbox stores predictions[subject][chunk_idx] = wave for chunk frames
chunk_idx*L .. (chunk_idx+1)*L. We join the chunks into one wave per video,
cut it at the windows.csv frame bounds, and run por.hr.window_hr with that
subject's real frame timestamps. Every model goes through exactly this path.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from por import hr, paths, ubfc


def _to_np(x) -> np.ndarray:
    return x.detach().cpu().numpy().ravel() if hasattr(x, "detach") else np.asarray(x).ravel()


def joined_waves(pickle_path: Path) -> tuple[dict[str, np.ndarray], bool]:
    with open(pickle_path, "rb") as f:
        data = pickle.load(f)
    is_diff = data.get("label_type") == "DiffNormalized"
    waves = {}
    for subj, chunks in data["predictions"].items():
        order = sorted(chunks, key=int)
        assert [int(k) for k in order] == list(range(len(order))), f"{subj}: missing chunks {order}"
        waves[str(subj)] = np.concatenate([_to_np(chunks[k]) for k in order])
    return waves, is_diff


def predictions_table(waves: dict[str, np.ndarray], is_diff: bool, meta: dict) -> pd.DataFrame:
    """One row per (subject, window) for the subjects in `waves`. meta = method/split/seed/... columns."""
    win = pd.read_csv(paths.WINDOWS_CSV)
    win = win[win.subject.isin(waves)]
    raw = paths.get("raw_ubfc")
    rows = []
    for subj, g in win.groupby("subject"):
        t = ubfc.read_ground_truth(raw / subj)["t"]
        w = waves[subj]
        for r in g.itertuples():
            assert r.end <= len(w), f"{subj}: window ends at {r.end}, wave has {len(w)} frames"
            pred, snr = hr.window_hr(w[r.start:r.end], t[r.start:r.end], is_diff=is_diff)
            rows.append({**meta, "subject": subj, "win_len": r.win_len, "win_idx": r.win_idx,
                         "true_hr": r.true_hr, "pred_hr": round(pred, 3), "pred_snr_db": round(snr, 2)})
    return pd.DataFrame(rows)
