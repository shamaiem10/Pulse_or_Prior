"""Copies a preprocessed cache from the USB drive (G:) to the internal training
drive, storing arrays as float32. The toolbox loader casts every chunk to
float32 before the model sees it, so this changes no model input - it halves
the TS-CAN cache (stored float64 by the toolbox) and moves reads off USB.
Resumable: files already copied with the right shape/dtype are skipped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from por import paths


def mirror(cache_name: str) -> Path:
    src = paths.get("cache") / cache_name
    dst = paths.get("train_cache") / cache_name
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.npy"))
    done = 0
    for f in files:
        out = dst / f.name
        a = np.load(f, mmap_mode="r")
        if out.exists():
            try:
                b = np.load(out, mmap_mode="r")
                if b.shape == a.shape and b.dtype == np.float32:
                    continue
            except Exception:
                pass
        tmp = dst / f"tmp_{f.name}"
        np.save(tmp, np.asarray(a, dtype=np.float32))
        tmp.replace(out)
        done += 1
    print(f"[{cache_name}] {len(files)} files, {done} copied -> {dst}", flush=True)
    return dst
