"""Per-frame features from the raw video inside the toolbox's face box.

One pass over each video gives everything the no-pulse and classical
baselines need, so videos are read once:
  rgb        (N, 3) mean R, G, B inside the face box  -> POS / CHROM
  brightness (N,)   mean grey level inside the box    -> regression baseline
  motion     (N,)   mean |grey(t) - grey(t-1)| inside the box (0 for frame 0)

The face box is the toolbox's own: Haar cascade on frame 0 (RGB), x1.5
larger box, called through the toolbox's BaseLoader.face_detection, cropped
with the same clipping as BaseLoader.crop_face_resize.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import cv2
import numpy as np

from por import toolbox


def toolbox_face_box(frame_rgb: np.ndarray) -> np.ndarray:
    if str(toolbox.TOOLBOX) not in sys.path:
        sys.path.insert(0, str(toolbox.TOOLBOX))
    from dataset.data_loader.BaseLoader import BaseLoader  # toolbox module

    cwd = os.getcwd()
    os.chdir(toolbox.TOOLBOX)  # Haar cascade path is relative to the toolbox root
    try:
        # self is only used by the YOLO backend; HC needs no instance
        box = BaseLoader.face_detection(None, frame_rgb, "HC", True, 1.5)
    finally:
        os.chdir(cwd)
    return np.asarray(box, dtype=int)


def extract(video: Path) -> dict[str, np.ndarray]:
    cap = cv2.VideoCapture(str(video))
    rgb, bright, motion = [], [], []
    box, prev = None, None
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if box is None:
            box = toolbox_face_box(frame)
            x, y, w, h = box
            ys = slice(max(y, 0), min(y + h, frame.shape[0]))
            xs = slice(max(x, 0), min(x + w, frame.shape[1]))
        crop = frame[ys, xs].astype(np.float32)
        grey = crop @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
        rgb.append(crop.reshape(-1, 3).mean(axis=0))
        bright.append(grey.mean())
        motion.append(0.0 if prev is None else float(np.abs(grey - prev).mean()))
        prev = grey
    cap.release()
    return {"box": box, "rgb": np.asarray(rgb), "brightness": np.asarray(bright), "motion": np.asarray(motion)}
