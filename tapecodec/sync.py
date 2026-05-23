"""Sync preamble: linear chirp + matched-filter detection.

The chirp sweep from 500 Hz → 10 kHz is uncorrelated with any normal music or
tape noise, so a matched filter (cross-correlation) gives a clean peak at the
preamble's start sample. This makes start detection robust to where the user
hit Play.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import chirp, fftconvolve


CHIRP_F0 = 500.0
CHIRP_F1 = 10000.0
CHIRP_DURATION = 0.200      # 200 ms sweep
LEADER_FREQ = 1000.0
LEADER_DURATION = 1.5       # seconds of pure tone before the chirp
TRAILER_FREQ = 500.0
TRAILER_DURATION = 0.5

# Short resync chirp inserted periodically inside the payload to bound timing drift
# (caused by tape wow). Different frequency range so it doesn't collide with the
# initial chirp when searching.
RESYNC_F0 = 1500.0
RESYNC_F1 = 8000.0
RESYNC_DURATION = 0.060     # 60 ms — small overhead
RESYNC_INTERVAL_SECONDS = 0.5   # tighter spacing → smaller intra-frame wow residual


def make_chirp(sample_rate: int) -> np.ndarray:
    n = int(CHIRP_DURATION * sample_rate)
    t = np.arange(n) / sample_rate
    sig = chirp(t, f0=CHIRP_F0, t1=CHIRP_DURATION, f1=CHIRP_F1, method="linear")
    # Hann-window the edges to avoid spectral leakage.
    win = np.hanning(n)
    return (sig * win).astype(np.float32) * 0.7


def make_tone(sample_rate: int, freq: float, duration: float) -> np.ndarray:
    n = int(duration * sample_rate)
    t = np.arange(n) / sample_rate
    sig = np.sin(2 * np.pi * freq * t).astype(np.float32) * 0.3
    # Small fade in/out to avoid clicks.
    fade = int(0.01 * sample_rate)
    if fade > 0 and len(sig) > 2 * fade:
        sig[:fade] *= np.linspace(0, 1, fade)
        sig[-fade:] *= np.linspace(1, 0, fade)
    return sig


def make_resync_chirp(sample_rate: int) -> np.ndarray:
    n = int(RESYNC_DURATION * sample_rate)
    t = np.arange(n) / sample_rate
    sig = chirp(t, f0=RESYNC_F0, t1=RESYNC_DURATION, f1=RESYNC_F1, method="linear")
    win = np.hanning(n)
    return (sig * win).astype(np.float32) * 0.6


def find_chirp(signal: np.ndarray, sample_rate: int) -> int:
    """Return the sample index of the chirp's *end* (= start of data) in `signal`."""
    template = make_chirp(sample_rate)
    sig = signal.astype(np.float32)
    corr = fftconvolve(sig, template[::-1], mode="valid")
    if len(corr) == 0:
        return -1
    peak = int(np.argmax(np.abs(corr)))
    median = np.median(np.abs(corr))
    if median <= 0 or np.abs(corr[peak]) < median * 8:
        return -1
    return peak + len(template)


def _parabolic_peak(corr: np.ndarray, peak_idx: int) -> float:
    """Sub-sample peak refinement via 3-point parabolic interpolation."""
    if peak_idx <= 0 or peak_idx >= len(corr) - 1:
        return float(peak_idx)
    y0, y1, y2 = abs(corr[peak_idx - 1]), abs(corr[peak_idx]), abs(corr[peak_idx + 1])
    denom = 2 * (y0 - 2 * y1 + y2)
    if denom == 0:
        return float(peak_idx)
    return peak_idx + (y0 - y2) / denom


def find_resync(signal: np.ndarray, sample_rate: int,
                expected_pos: int, tolerance: int) -> float:
    """Locate the resync chirp's *end* in `signal` within ±tolerance of expected_pos.

    Returns the absolute sample index (float, sub-sample precise) where data
    resumes, or -1.0 on failure.
    """
    template = make_resync_chirp(sample_rate)
    tpl_len = len(template)
    win_start = max(0, expected_pos - tolerance - tpl_len)
    win_end = min(len(signal), expected_pos + tolerance)
    if win_end - win_start < tpl_len:
        return -1.0
    window = signal[win_start:win_end].astype(np.float32)
    corr = fftconvolve(window, template[::-1], mode="valid")
    if len(corr) == 0:
        return -1.0
    peak = int(np.argmax(np.abs(corr)))
    # Validate against noise floor — false peaks are worse than no peak (they pull resampling off).
    median = np.median(np.abs(corr))
    if median > 0 and np.abs(corr[peak]) < median * 4:
        return -1.0
    refined = _parabolic_peak(corr, peak)
    return win_start + refined + tpl_len
