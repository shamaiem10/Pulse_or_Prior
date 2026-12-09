"""Integrated Gradients heat maps: which pixels does a model use for the pulse?

Plain idea: start from a blank (all-zero) clip, slowly fade the real clip in
(alpha = 0 -> 1), and at each step ask "if I nudge this pixel, how much does
the pulse in the output change?". Adding those answers up over the fade gives
each pixel's share of the output pulse (Sundararajan et al., 2017).

Target scalar we explain: the power of the model's output wave in a narrow band
(+/- 0.1 Hz) around the heart-rate frequency it predicts for the real clip.
That frequency is found once (on the real clip) and then kept fixed, so the
explanation is "what made the pulse at THIS heart rate appear".

Written by hand (no captum) so Bloom's environment stays unchanged.
Runs on the CPU so it never competes with training on the GPU.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from por import paths, toolbox

BAND_HZ = 0.1


def _toolbox_import():
    if str(toolbox.TOOLBOX) not in sys.path:
        sys.path.insert(0, str(toolbox.TOOLBOX))


def checkpoint(model: str, seed: int = 100, exp_folder: str = "E1_standard") -> Path:
    cache = toolbox.MODELS[model]["cache_name"]
    run = f"{exp_folder}_{model}_s{seed}"
    d = paths.get("toolbox_runs") / exp_folder / f"{model}_s{seed}" / cache / "PreTrainedModels"
    return d / f"{run}_Epoch29.pth"


def load_model(model: str, ckpt: Path) -> torch.nn.Module:
    _toolbox_import()
    state = torch.load(ckpt, map_location="cpu")
    if model == "tscan":
        from neural_methods.model.TS_CAN import TSCAN
        net = TSCAN(frame_depth=10, img_size=72)
        state = {k.removeprefix("module."): v for k, v in state.items()}
    else:
        from neural_methods.model.PhysNet import PhysNet_padding_Encoder_Decoder_MAX
        net = PhysNet_padding_Encoder_Decoder_MAX(frames=toolbox.MODELS[model]["chunk"])
    net.load_state_dict(state)
    return net.eval()


def load_chunk(model: str, subject: str, k: int) -> np.ndarray:
    """Cached chunk (T, 72, 72, C) float32, exactly what the model was tested on."""
    cache = paths.get("train_cache") / toolbox.MODELS[model]["cache_name"]
    return np.load(cache / f"{subject}_input{k}.npy").astype(np.float32)


def n_chunks(model: str, subject: str) -> int:
    cache = paths.get("train_cache") / toolbox.MODELS[model]["cache_name"]
    return len(list(cache.glob(f"{subject}_input*.npy")))


def to_tensor(model: str, chunk: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(np.ascontiguousarray(chunk))
    if model == "tscan":  # (T,H,W,C) -> (T,C,H,W): trainer's view(N*D, C, H, W)
        return x.permute(0, 3, 1, 2).contiguous()
    return x.permute(3, 0, 1, 2).unsqueeze(0).contiguous()  # (1,C,T,H,W)


def forward_wave(model: str, net, x: torch.Tensor) -> torch.Tensor:
    out = net(x)
    if model == "physnet":
        out = out[0]
    return out.reshape(-1)


def band_power(wave: torch.Tensor, fs: float, f0: float | None = None):
    """Power of the (cumsum'd, Hann-windowed) wave near f0. Labels are
    DiffNormalized (a forward difference), so the pulse is the cumsum."""
    w = torch.cumsum(wave - wave.mean(), 0)
    w = w - w.mean()
    w = w * torch.hann_window(len(w), periodic=False, dtype=w.dtype)
    n = 8 * len(w)
    spec = torch.fft.rfft(w, n=n).abs() ** 2
    freqs = torch.fft.rfftfreq(n, d=1.0 / fs)
    if f0 is None:
        band = (freqs >= 0.7) & (freqs <= 4.0)
        f0 = float(freqs[band][spec[band].argmax()])
    sel = (freqs >= f0 - BAND_HZ) & (freqs <= f0 + BAND_HZ)
    return spec[sel].sum(), f0


def integrated_gradients(model: str, net, x: torch.Tensor, fs: float, steps: int = 24):
    """Returns (attr same shape as x, f0 in Hz, completeness check dict)."""
    with torch.no_grad():
        p_real, f0 = band_power(forward_wave(model, net, x), fs)
        p_base, _ = band_power(forward_wave(model, net, torch.zeros_like(x)), fs, f0)
    grads = torch.zeros_like(x)
    for i in range(1, steps + 1):  # right Riemann sum
        xi = (x * (i / steps)).requires_grad_(True)
        p, _ = band_power(forward_wave(model, net, xi), fs, f0)
        (g,) = torch.autograd.grad(p, xi)
        grads += g
    attr = x * grads / steps
    check = {"target_real": float(p_real), "target_baseline": float(p_base),
             "sum_attr": float(attr.sum())}  # IG completeness: sum ~ real - baseline
    return attr.detach(), f0, check


def pixel_map(model: str, attr: torch.Tensor) -> dict[str, np.ndarray]:
    """|attr| summed over time and colour -> 72x72. For TS-CAN also split by branch
    (channels 0-2 = frame differences = motion branch, 3-5 = appearance branch)."""
    a = attr.abs()
    if model == "tscan":  # (T,C,H,W)
        return {"all": a.sum((0, 1)).numpy(), "diff": a[:, :3].sum((0, 1)).numpy(),
                "appearance": a[:, 3:].sum((0, 1)).numpy()}
    return {"all": a[0].sum((0, 1)).numpy()}  # (1,C,T,H,W)


def face_crop(subject: str, frame_idx: int, box: np.ndarray) -> np.ndarray:
    """RGB uint8 72x72 crop of one raw frame, cropped like the toolbox does."""
    cap = cv2.VideoCapture(str(paths.get("raw_ubfc") / subject / "vid.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {frame_idx} of {subject}")
    frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x, y, w, h = [int(v) for v in box]
    crop = frame[max(y, 0):min(y + h, frame.shape[0]), max(x, 0):min(x + w, frame.shape[1])]
    return cv2.resize(crop, (72, 72), interpolation=cv2.INTER_AREA)


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    """Classic YCrCb skin rule (Chai & Ngan 1999): Cr 133-173, Cb 77-127."""
    ycc = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    cr, cb = ycc[..., 1], ycc[..., 2]
    return (cr >= 133) & (cr <= 173) & (cb >= 77) & (cb <= 127)


def skin_share(heat: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    total = float(heat.sum())
    on_skin = float(heat[mask].sum()) / total if total > 0 else float("nan")
    area = float(mask.mean())
    return {"attr_on_skin": on_skin, "skin_area": area,
            "skin_focus": on_skin / area if area > 0 else float("nan")}
