"""Stage 4: build shuffled (E4) and frozen (E5) copies of the standard-split
test videos, then preprocess them for both models (resumable).

    python scripts/07_make_perturbed.py            # make videos (skips finished ones)
    python scripts/04_preprocess.py --model tscan --raw G:/PulseOrPrior_Data/perturbed/shuffled \
        --cache-name UBFC_tscan_72_c180_shuffled     # etc. (run_perturbed_preprocess.cmd does all 4)
"""
import _bootstrap  # noqa: F401
import json
import sys

import pandas as pd

from por import paths, perturb, ubfc
from por.io import write_json


def main() -> int:
    test = json.loads(paths.SPLITS_JSON.read_text())["splits"]["standard"]["test"]
    subj = pd.read_csv(paths.SUBJECTS_CSV).set_index("subject")
    raw = paths.get("raw_ubfc")
    log = {}
    for kind in perturb.KINDS:
        for s in test:
            dst = paths.get("perturbed") / kind / s
            if (dst / "vid.avi").exists() and (dst / "ground_truth.txt").exists():
                print(f"{kind:8s} {s}: exists, skipped")
                continue
            info = perturb.make_copy(kind, raw / s, dst, ubfc.subject_id(s), float(subj.loc[s, "fps"]))
            log[f"{kind}/{s}"] = info
            print(f"{kind:8s} {s}: {info['n_frames']} frames, order starts {info['order_head']}", flush=True)
    if log:
        write_json(log, paths.get("perturbed") / f"manifest_{len(log)}.json")
    print("PERTURB_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
