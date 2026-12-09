"""Builds rPPG-Toolbox YAML configs from the toolbox's own templates.

Every config we run is written to disk (configs/generated or the
experiment's configs/ folder) so each run can be repeated exactly.

Toolbox facts this module works around (see prereg/protocol.md):
* Its cache name ignores the data path -> we set EXP_DATA_NAME explicitly.
* It splits by alphabetical glob -> we never use BEGIN/END to split; each
  split is a FILE_LIST_PATH CSV into one shared cache per model.
* On Windows it splits file paths on os.sep -> file lists use native paths.
* Its relative paths (Haar cascade) need cwd = toolbox root.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from por import paths

TOOLBOX = paths.get("toolbox")

MODELS = {
    "tscan": {
        "template": "configs/train_configs/UBFC-rPPG_UBFC-rPPG_PURE_TSCAN_BASIC.yaml",
        "chunk": 180,
        "cache_name": "UBFC_tscan_72_c180",
    },
    "physnet": {
        "template": "configs/train_configs/UBFC-rPPG_UBFC-rPPG_PURE_PHYSNET_BASIC.yaml",
        "chunk": 128,
        "cache_name": "UBFC_physnet_72_c128",
    },
}


def load_template(model: str) -> dict:
    with open(TOOLBOX / MODELS[model]["template"], encoding="utf-8") as f:
        return yaml.safe_load(f)


def _data_block(cfg: dict, part: str) -> dict:
    return cfg[part]["DATA"]


def preprocess_config(model: str, raw_dir: Path, cache_name: str | None = None) -> dict:
    """Config whose TRAIN section preprocesses EVERY subject folder in raw_dir."""
    cfg = load_template(model)
    d = _data_block(cfg, "TRAIN")
    d.update({
        "DATASET": "UBFC-rPPG",
        "DO_PREPROCESS": True,
        "DATA_PATH": str(raw_dir),
        "CACHED_PATH": str(paths.get("cache")),
        "EXP_DATA_NAME": cache_name or MODELS[model]["cache_name"],
        "FILE_LIST_PATH": str(paths.get("filelists") / "toolbox_full"),
        "BEGIN": 0.0,
        "END": 1.0,
    })
    return cfg


def experiment_config(model: str, test_list: Path, log_dir: Path, run_name: str,
                      train_list: Path | None = None, model_path: Path | None = None,
                      epochs: int | None = None, cache_name: str | None = None) -> dict:
    """train_and_test (train_list given) or only_test (model_path given) on our file lists.
    TRAIN and TEST always use identical preprocessing settings."""
    assert (train_list is None) != (model_path is None), "give train_list OR model_path"
    cfg = load_template(model)
    cache = cache_name or MODELS[model]["cache_name"]
    prep = copy.deepcopy(_data_block(cfg, "TRAIN")["PREPROCESS"])
    for part, lst in (("TRAIN", train_list or test_list), ("TEST", test_list)):
        d = _data_block(cfg, part)
        d.update({
            "DATASET": "UBFC-rPPG",
            "DO_PREPROCESS": False,
            "DATA_PATH": str(paths.get("raw_ubfc")),
            "CACHED_PATH": str(paths.get("train_cache")),  # fast float32 mirror (por.mirror)
            "EXP_DATA_NAME": cache,
            "FILE_LIST_PATH": str(lst),
            "BEGIN": 0.0,
            "END": 1.0,
            "PREPROCESS": copy.deepcopy(prep),
        })
    cfg["TOOLBOX_MODE"] = "train_and_test" if train_list else "only_test"
    cfg["TRAIN"]["MODEL_FILE_NAME"] = run_name
    cfg["TRAIN"]["PLOT_LOSSES_AND_LR"] = False
    if epochs is not None:
        cfg["TRAIN"]["EPOCHS"] = epochs
    cfg["TEST"]["USE_LAST_EPOCH"] = True  # no validation set; test never used to pick a model
    cfg["LOG"] = {"PATH": str(log_dir)}
    if model_path is not None:
        cfg["INFERENCE"]["MODEL_PATH"] = str(model_path)
        # Toolbox's own metrics/plots are not used (our evaluator scores everything). Its Bland-Altman
        # density plot crashes when every prediction is identical (e.g. a frozen video), before outputs are saved.
        cfg["TEST"]["METRICS"] = ["MAE"]
    return cfg


def write(cfg: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return path


def load_toolbox_config(yaml_path: Path):
    """Parse a YAML with the toolbox's own config code (call with cwd = TOOLBOX)."""
    import argparse
    import sys

    if str(TOOLBOX) not in sys.path:
        sys.path.insert(0, str(TOOLBOX))
    from config import get_config  # noqa: WPS433 (toolbox module)

    return get_config(argparse.Namespace(config_file=str(yaml_path)))
