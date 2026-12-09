"""Pulse-breaking copies of test videos (E4 shuffled, E5 frozen).

Both keep FRAME 0 IN PLACE: the toolbox detects the face once, on frame 0,
so the crop box is identical to the original video and only the temporal
content changes (Bloom lesson: a crop change alone moves TS-CAN's error).

* shuffled: frames 1..N-1 in a random order (seed fixed per subject).
* frozen:   frame 0 repeated N times.

Written losslessly (FFV1; round-trip verified bit-exact) with the same frame
count, so windows.csv and the ground-truth timestamps apply unchanged. The
original ground_truth.txt is copied: errors are measured against the TRUE HR.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np

KINDS = ("shuffled", "frozen")
BASE_SEED = 2026


def frame_order(kind: str, n: int, subject_id: int) -> np.ndarray:
    if kind == "shuffled":
        rest = np.random.default_rng(BASE_SEED + subject_id).permutation(np.arange(1, n))
        return np.concatenate([[0], rest])
    if kind == "frozen":
        return np.zeros(n, dtype=int)
    raise ValueError(kind)


def read_frames(video: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    return np.stack(frames)


def write_frames(frames: np.ndarray, out: Path, fps: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name("tmp_" + out.name)
    h, w = frames.shape[1:3]
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"FFV1"), fps, (w, h))
    if not wr.isOpened():
        raise RuntimeError("FFV1 writer unavailable")
    for f in frames:
        wr.write(f)
    wr.release()
    tmp.replace(out)


def make_copy(kind: str, src_dir: Path, dst_dir: Path, subject_id: int, fps: float) -> dict:
    frames = read_frames(src_dir / "vid.avi")
    order = frame_order(kind, len(frames), subject_id)
    write_frames(frames[order], dst_dir / "vid.avi", fps)
    shutil.copy2(src_dir / "ground_truth.txt", dst_dir / "ground_truth.txt")
    back = cv2.VideoCapture(str(dst_dir / "vid.avi"))
    n_back = int(back.get(cv2.CAP_PROP_FRAME_COUNT))
    ok0, f0 = back.read()
    back.release()
    assert n_back == len(frames), f"frame count {n_back} != {len(frames)}"
    assert ok0 and np.array_equal(f0, frames[0]), "frame 0 not preserved"
    return {"n_frames": len(frames), "order_head": order[:5].tolist()}
