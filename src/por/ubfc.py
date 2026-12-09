"""UBFC-rPPG Dataset 2 readers."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

NOMINAL_FS = 30.0  # nominal only - real rates are 23-30 fps; use timestamps


def subject_id(name: str) -> int:
    return int(re.fullmatch(r"subject(\d+)", name).group(1))


def list_subjects(raw: Path) -> list[str]:
    """Subject folder names sorted NUMERICALLY (subject1, subject3, ... subject49).
    The toolbox globs alphabetically (subject1, subject10, ...), so its
    BEGIN/END fractions do NOT mean 'first 30 people' - never use them."""
    names = [p.name for p in raw.iterdir() if p.is_dir() and re.fullmatch(r"subject\d+", p.name)]
    return sorted(names, key=subject_id)


def read_ground_truth(subject_dir: Path) -> dict[str, np.ndarray]:
    """ground_truth.txt rows: PPG wave, oximeter HR (bpm), time (s). One sample per video frame."""
    gt = np.loadtxt(subject_dir / "ground_truth.txt")
    return {"ppg": gt[0], "hr_oximeter": gt[1], "t": gt[2]}


def video_info(subject_dir: Path) -> dict:
    cap = cv2.VideoCapture(str(subject_dir / "vid.avi"))
    try:
        return {
            "opened": cap.isOpened(),
            "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "fps": float(cap.get(cv2.CAP_PROP_FPS)),
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
    finally:
        cap.release()
