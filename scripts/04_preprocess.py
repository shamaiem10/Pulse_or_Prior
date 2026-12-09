"""Stage 2: preprocess every subject folder in a raw directory, once per model,
with the toolbox's own preprocessing (face crop on frame 0, resize, chunk).

RESUMABLE: subjects whose chunks are all present and readable are kept;
half-written subjects are deleted and redone. Only missing subjects are fed
to the toolbox (through a folder of directory junctions), so a crash or a
closed session costs at most the subjects in progress.

    python scripts/04_preprocess.py --model tscan
    python scripts/04_preprocess.py --model physnet
    python scripts/04_preprocess.py --model tscan --raw <dir> --cache-name <name>   # perturbed copies

Output: <cache>/<cache_name>/subjectN_input{k}.npy + _label{k}.npy, chunk k = frames k*L..(k+1)*L.
"""
import _bootstrap  # noqa: F401
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from por import paths, toolbox, ubfc


def expected_chunks(raw: Path, subject: str, chunk: int) -> int:
    return ubfc.video_info(raw / subject)["n_frames"] // chunk


def is_complete(cache_dir: Path, subject: str, n_chunks: int) -> bool:
    for k in range(n_chunks):
        for kind in ("input", "label"):
            f = cache_dir / f"{subject}_{kind}{k}.npy"
            try:
                np.load(f, mmap_mode="r")
            except Exception:
                return False
    return not (cache_dir / f"{subject}_input{n_chunks}.npy").exists()


def make_junctions(subjects: list[str], raw: Path, link_root: Path) -> None:
    if link_root.exists():
        for p in link_root.iterdir():  # remove links only, never their targets
            subprocess.run(["cmd", "/c", "rmdir", str(p)], check=True) if os.name == "nt" else p.unlink()
        link_root.rmdir()
    link_root.mkdir(parents=True)
    for s in subjects:
        if os.name == "nt":
            subprocess.run(["cmd", "/c", "mklink", "/J", str(link_root / s), str(raw / s)],
                           check=True, stdout=subprocess.DEVNULL)
        else:
            (link_root / s).symlink_to(raw / s, target_is_directory=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(toolbox.MODELS), required=True)
    ap.add_argument("--raw", type=Path, default=paths.get("raw_ubfc"))
    ap.add_argument("--cache-name", default=None)
    a = ap.parse_args()
    raw = a.raw.resolve()
    chunk = toolbox.MODELS[a.model]["chunk"]
    name = a.cache_name or toolbox.MODELS[a.model]["cache_name"]
    cache_dir = paths.get("cache") / name

    subjects = ubfc.list_subjects(raw)
    todo = []
    for s in subjects:
        n = expected_chunks(raw, s, chunk)
        if cache_dir.exists() and is_complete(cache_dir, s, n):
            continue
        for f in cache_dir.glob(f"{s}_*.npy") if cache_dir.exists() else []:
            if f.name.split("_")[0] == s:
                f.unlink()  # half-written subject: redo it
        todo.append(s)
    print(f"[{name}] {len(subjects) - len(todo)}/{len(subjects)} subjects already done; preprocessing {len(todo)}",
          flush=True)
    if not todo:
        return 0

    link_root = paths.REPO / "_links" / name  # links must live on NTFS; G: is not NTFS
    make_junctions(todo, raw, link_root)
    cfg_path = toolbox.write(toolbox.preprocess_config(a.model, link_root, name),
                             paths.REPO / "configs" / "generated" / f"preprocess_{name}.yaml")
    os.chdir(toolbox.TOOLBOX)
    cfg = toolbox.load_toolbox_config(cfg_path)
    from dataset.data_loader.UBFCrPPGLoader import UBFCrPPGLoader  # toolbox module

    t0 = time.time()
    UBFCrPPGLoader(name="preprocess", data_path=cfg.TRAIN.DATA.DATA_PATH,
                   config_data=cfg.TRAIN.DATA, device=cfg.DEVICE)
    make_junctions([], raw, link_root)
    link_root.rmdir()

    missing = [s for s in subjects if not is_complete(cache_dir, s, expected_chunks(raw, s, chunk))]
    print(f"[{name}] finished in {(time.time() - t0) / 60:.1f} min; incomplete subjects: {missing or 'none'}")
    print("PREPROCESS_OK" if not missing else "PREPROCESS_INCOMPLETE", flush=True)
    return 0 if not missing else 1


if __name__ == "__main__":
    sys.exit(main())
