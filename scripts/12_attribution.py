"""Optional (exploratory, not pre-registered): Integrated Gradients heat maps.

    python scripts/12_attribution.py [--steps 24] [--seed 100]

For each E1 test person, one middle chunk per model (E1 checkpoints, last
epoch) -> where in the face does the model take its pulse from?
Outputs
  G:/PulseOrPrior_Data/attribution/<model>_s<seed>_<subject>.npz   (resumable)
  results/tables/attribution.csv       per person: skin share of attribution
  results/figures/ig_heatmaps.png      face | TS-CAN | PhysNet, per person
  results/figures/ig_tscan_branches.png TS-CAN: motion vs appearance branch
Runs on the CPU (training keeps the GPU).
"""
import _bootstrap  # noqa: F401
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from por import attribution as ig, paths, toolbox, ubfc
from por.io import write_csv

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=24)
ap.add_argument("--seed", type=int, default=100)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)

splits = json.loads(paths.SPLITS_JSON.read_text())["splits"]
subjects = splits["standard"]["test"]
out_dir = paths.get("data_root") / "attribution"
out_dir.mkdir(parents=True, exist_ok=True)
feat_dir = paths.get("data_root") / "frame_features"

rows = []
for model in ("tscan", "physnet"):
    net = None
    for s in subjects:
        f = out_dir / f"{model}_s{args.seed}_{s}.npz"
        if not f.exists():
            if net is None:
                net = ig.load_model(model, ig.checkpoint(model, args.seed))
            k = ig.n_chunks(model, s) // 2
            fs = ubfc.video_info(paths.get("raw_ubfc") / s)["fps"]
            x = ig.to_tensor(model, ig.load_chunk(model, s, k))
            t0 = time.time()
            attr, f0, check = ig.integrated_gradients(model, net, x, fs, args.steps)
            maps = ig.pixel_map(model, attr)
            box = np.load(feat_dir / f"{s}.npz")["box"]
            face = ig.face_crop(s, k * toolbox.MODELS[model]["chunk"], box)
            np.savez(f, face=face, f0=f0, chunk=k, fs=fs, **check,
                     **{f"map_{n}": m for n, m in maps.items()})
            print(f"{model} {s} chunk {k}: f0 {f0 * 60:.1f} bpm, "
                  f"sum(attr) {check['sum_attr']:.3g} vs target diff "
                  f"{check['target_real'] - check['target_baseline']:.3g} "
                  f"({time.time() - t0:.0f}s)", flush=True)
        d = np.load(f)
        mask = ig.skin_mask(d["face"])
        row = {"model": model, "subject": s, "chunk": int(d["chunk"]),
               "pred_hr_bpm": float(d["f0"]) * 60,
               "ig_completeness": float(d["sum_attr"]) / max(float(d["target_real"] - d["target_baseline"]), 1e-12),
               **ig.skin_share(d["map_all"], mask)}
        if model == "tscan":
            tot = d["map_all"].sum()
            row["share_appearance_branch"] = float(d["map_appearance"].sum() / tot)
        rows.append(row)

df = pd.DataFrame(rows)
write_csv(df, paths.REPO / "results" / "tables" / "attribution.csv")
print(df.groupby("model")[["attr_on_skin", "skin_area", "skin_focus"]].mean().round(3))

# ---- figures --------------------------------------------------------------
fig_dir = paths.REPO / "results" / "figures"
fig_dir.mkdir(parents=True, exist_ok=True)


def load(model, s):
    return np.load(out_dir / f"{model}_s{args.seed}_{s}.npz")


def show(ax, face, heat=None, title=None):
    ax.imshow(face)
    if heat is not None:
        h = heat / (np.percentile(heat, 99.5) + 1e-12)
        ax.imshow(np.clip(h, 0, 1), cmap="inferno", alpha=0.6)
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)


n = len(subjects)
fig, axes = plt.subplots(3, n, figsize=(1.6 * n, 5.2))
for j, s in enumerate(subjects):
    t, p = load("tscan", s), load("physnet", s)
    show(axes[0, j], t["face"], title=s.replace("subject", "S"))
    show(axes[1, j], t["face"], t["map_all"])
    show(axes[2, j], p["face"], p["map_all"])
for i, lab in enumerate(["face", "TS-CAN", "PhysNet"]):
    axes[i, 0].set_ylabel(lab)
fig.suptitle("Integrated Gradients: where each model takes the pulse from (bright = more)")
fig.tight_layout()
fig.savefig(fig_dir / "ig_heatmaps.png", dpi=150)

fig, axes = plt.subplots(2, n, figsize=(1.6 * n, 3.6))
for j, s in enumerate(subjects):
    t = load("tscan", s)
    show(axes[0, j], t["face"], t["map_diff"], s.replace("subject", "S"))
    show(axes[1, j], t["face"], t["map_appearance"])
axes[0, 0].set_ylabel("motion branch")
axes[1, 0].set_ylabel("appearance")
fig.suptitle("TS-CAN: attribution through the frame-difference vs appearance input")
fig.tight_layout()
fig.savefig(fig_dir / "ig_tscan_branches.png", dpi=150)
print("ATTRIBUTION_DONE")
