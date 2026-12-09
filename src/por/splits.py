"""Builds the three subject splits and checks them.

Splits are lists of subjects. They are applied by giving the toolbox one file
list per split that points into ONE shared preprocessed cache (stage 04), so
there is no per-split preprocessing and no cache-name collision.
"""
from __future__ import annotations

N_STANDARD_TRAIN = 30


def standard(subjects_numeric: list[str]) -> dict:
    return {"train": subjects_numeric[:N_STANDARD_TRAIN], "test": subjects_numeric[N_STANDARD_TRAIN:]}


def hr_shift(mean_hr: dict[str, float]) -> tuple[dict, dict]:
    """Sort by mean true HR (ties broken by name), lower half vs upper half."""
    order = sorted(mean_hr, key=lambda s: (mean_hr[s], s))
    half = len(order) // 2
    low, high = order[:half], order[half:]
    return {"train": low, "test": high}, {"train": high, "test": low}


def check(splits: dict, all_subjects: list[str]) -> None:
    for name, sp in splits.items():
        tr, te = set(sp["train"]), set(sp["test"])
        assert not tr & te, f"{name}: subjects in both train and test: {sorted(tr & te)}"
        assert tr | te == set(all_subjects), f"{name}: does not cover all subjects"
        assert len(sp["train"]) == len(tr) and len(sp["test"]) == len(te), f"{name}: duplicates"
