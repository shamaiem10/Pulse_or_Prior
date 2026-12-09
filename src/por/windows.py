"""The window table every method is scored on.

* Windows are 10 s / 30 s of REAL time (from ground_truth.txt timestamps),
  non-overlapping, starting at frame 0 - not a fixed frame count, because
  UBFC frame rates range 23-30 fps.
* Windows only cover frames that EVERY model predicts: the toolbox drops the
  tail that does not fill a whole input chunk, and TS-CAN (180) and PhysNet
  (128) drop different tails.
"""
from __future__ import annotations

import numpy as np

MODEL_CHUNKS = {"tscan": 180, "physnet": 128}
WINDOW_SECONDS = {"10s": 10.0, "30s": 30.0}


def covered_frames(n_frames: int, chunks: dict[str, int] = MODEL_CHUNKS) -> int:
    return min((n_frames // c) * c for c in chunks.values())


def window_bounds(t: np.ndarray, n_covered: int, seconds: float) -> list[tuple[int, int]]:
    """Frame-index windows [a, b) with t[b-1] - t[a] >= seconds - one frame
    period, all inside the first n_covered frames."""
    t = np.asarray(t[:n_covered], dtype=np.float64)
    out, a = [], 0
    while a < len(t):
        b = int(np.searchsorted(t, t[a] + seconds, side="left"))
        if b >= len(t) and t[-1] - t[a] < seconds - 0.1:
            break
        b = min(b, len(t))
        out.append((a, b))
        a = b
    return out
