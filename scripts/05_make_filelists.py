"""Stage 2: mirror each model's cache to the fast internal training drive
(float32, see por.mirror), then write one toolbox file list per
model x split x part, all pointing into that mirrored cache. Checks every subject has exactly
n_frames // chunk chunks, and no subject is in both train and test.

    python scripts/05_make_filelists.py
Output: G:/PulseOrPrior_Data/filelists/<model>/<split>_<train|test>.csv
"""
import _bootstrap  # noqa: F401
import json
import sys
from pathlib import Path

import pandas as pd

from por import mirror, paths, toolbox
from por.io import write_csv


def chunk_files(cache_dir: Path, subject: str) -> list[str]:
    files = sorted(cache_dir.glob(f"{subject}_input*.npy"),
                   key=lambda p: int(p.stem.rsplit("_input", 1)[1]))
    return [str(p) for p in files]  # native separators: the toolbox splits on os.sep


def main() -> int:
    sp = json.loads(paths.SPLITS_JSON.read_text())["splits"]
    subjects = pd.read_csv(paths.SUBJECTS_CSV).set_index("subject")
    problems = []
    for model, spec in toolbox.MODELS.items():
        src = paths.get("cache") / spec["cache_name"]
        done_log = paths.get("data_root") / "logs" / f"preprocess_{model}.log"
        if not src.exists() or "PREPROCESS_OK" not in done_log.read_text(errors="replace").split("---- restart")[-1]:
            print(f"[{model}] preprocessing not finished, skipped: {src}")
            continue
        cache_dir = mirror.mirror(spec["cache_name"])
        per_subject = {s: chunk_files(cache_dir, s) for s in subjects.index}
        for s, files in per_subject.items():
            want = int(subjects.loc[s, "n_frames"]) // spec["chunk"]
            if len(files) != want:
                problems.append(f"{model} {s}: {len(files)} chunks, expected {want}")
        for split, parts in sp.items():
            assert not set(parts["train"]) & set(parts["test"]), f"{split}: overlap"
            for part, subs in parts.items():
                rows = [f for s in subs for f in per_subject[s]]
                write_csv(pd.DataFrame({"input_files": rows}),
                          paths.get("filelists") / model / f"{split}_{part}.csv")
                print(f"[{model}] {split:12s} {part:5s} {len(subs):2d} subjects {len(rows):4d} chunks")
    if problems:
        print("PROBLEMS:\n  " + "\n  ".join(problems))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
