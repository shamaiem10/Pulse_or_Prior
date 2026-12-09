"""ONE heart-rate function for every signal in the project.

The model's predicted wave, the oximeter wave and the POS/CHROM waves all go
through `window_hr`, so a difference between methods can never come from two
different HR estimators. Design taken from Bloom's validated rPPG core:

* Tarvainen smoothness-prior detrend (lambda=100), as in the toolbox's
  post-processing - solved as a sparse system instead of a dense inverse.
* Zero-order-phase Butterworth band-pass (filtfilt).
* FFT peak with 8x zero padding (~0.2 bpm bins on a 10 s window instead of 6 bpm).

UBFC frame timing is NOT a fixed 30 fps (23.2-30 fps across subjects, with
dropped-frame gaps up to 0.58 s). Every window is therefore resampled onto a
uniform GRID_FS time grid using the real per-frame timestamps before any
filtering, instead of assuming a nominal frame rate.

Band is 0.7-4.0 Hz (42-240 bpm), deliberately WIDER than the toolbox's
0.75-2.5 Hz: a narrow band is itself a prior (it clips any answer to a
"plausible" range), which would hide exactly the behaviour E4/E5 look for.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.signal import butter, filtfilt
from scipy.sparse.linalg import spsolve

GRID_FS = 30.0
MIN_HZ = 0.7
MAX_HZ = 4.0
ZERO_PAD = 8
DETREND_LAMBDA = 100
SNR_HALF_WIDTH_HZ = 0.1  # +-6 bpm around f0 and its 2nd harmonic


def detrend(x: np.ndarray, lam: float = DETREND_LAMBDA) -> np.ndarray:
    n = x.shape[0]
    if n < 3:
        return x - x.mean()
    d2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
    a = sparse.identity(n, format="csc") + (lam**2) * (d2.T @ d2)
    return x - spsolve(a, x)


def bandpass(x: np.ndarray, fs: float, low: float = MIN_HZ, high: float = MAX_HZ, order: int = 3) -> np.ndarray:
    nyq = fs / 2.0
    b, a = butter(order, [low / nyq, min(high / nyq, 0.99)], btype="band")
    return filtfilt(b, a, x)


def fft_peak(x: np.ndarray, fs: float) -> tuple[float, float]:
    """Return (hr_bpm, snr_db) of an already-cleaned signal."""
    if np.std(x) < 1e-12:
        return float("nan"), float("nan")
    n_fft = len(x) * ZERO_PAD
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    power = np.abs(np.fft.rfft(x, n=n_fft)) ** 2
    band = (freqs >= MIN_HZ) & (freqs <= MAX_HZ)
    f0 = freqs[band][np.argmax(power[band])]
    sig = ((np.abs(freqs - f0) <= SNR_HALF_WIDTH_HZ) | (np.abs(freqs - 2 * f0) <= SNR_HALF_WIDTH_HZ)) & band
    noise = band & ~sig
    snr = 10 * np.log10(power[sig].sum() / max(power[noise].sum(), 1e-30))
    return float(f0 * 60.0), float(snr)


def resample(x: np.ndarray, t: np.ndarray, fs: float = GRID_FS) -> np.ndarray:
    """Linear interpolation of per-frame samples x (timestamps t, seconds) onto a uniform grid."""
    t = np.asarray(t, dtype=np.float64)
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    return np.interp(grid, t, x)


def window_hr(x: np.ndarray, t: np.ndarray, is_diff: bool = False) -> tuple[float, float]:
    """The project's HR estimator. x: one value per video frame; t: that frame's
    timestamp. Derivative outputs are integrated in the frame domain first,
    then resampled, detrended, band-passed and FFT-peaked."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if is_diff:
        x = np.cumsum(x)
    u = resample(x, t)
    return fft_peak(bandpass(detrend(u), GRID_FS), GRID_FS)
