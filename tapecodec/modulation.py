"""OFDM modulation and QAM mapping.

Design (defaults at 48 kHz sample rate):
    FFT size:           2048 samples (~23.4 Hz subcarrier spacing)
    Cyclic prefix:      512 samples (~10.7 ms guard for tape flutter)
    Usable band:        ~500 Hz - 10 kHz on tape
    Active subcarriers: ~400, of which ~10% are pilots
    Symbol duration:    (2048+512)/48000 = ~53.3 ms → ~18.75 symbols/sec
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyfftw


# Enable FFTW plan caching globally — big win when many same-size FFTs run.
pyfftw.interfaces.cache.enable()
pyfftw.interfaces.cache.set_keepalive_time(60.0)
_fft = pyfftw.interfaces.numpy_fft.fft
_ifft = pyfftw.interfaces.numpy_fft.ifft


@dataclass(frozen=True)
class OFDMParams:
    sample_rate: int = 48000
    fft_size: int = 2048
    cp_len: int = 512
    f_low: float = 800.0           # well above tape HP rolloff + hum
    f_high: float = 9000.0         # below tape LP rolloff + Dolby pre-emphasis region
    pilot_spacing: int = 8         # denser pilots → better channel tracking near band edges
    constellation_bits: int = 4    # 4 = 16-QAM, 2 = QPSK

    @property
    def k_low(self) -> int:
        return int(np.ceil(self.f_low * self.fft_size / self.sample_rate))

    @property
    def k_high(self) -> int:
        return int(np.floor(self.f_high * self.fft_size / self.sample_rate))

    @property
    def active_carriers(self) -> np.ndarray:
        """Indices (in FFT bin terms) of all active subcarriers."""
        return np.arange(self.k_low, self.k_high + 1)

    @property
    def pilot_indices(self) -> np.ndarray:
        """Subset of active carriers used as pilots."""
        return self.active_carriers[:: self.pilot_spacing]

    @property
    def data_indices(self) -> np.ndarray:
        """Active carriers minus pilots — these carry payload bits."""
        active = set(int(i) for i in self.active_carriers)
        pilots = set(int(i) for i in self.pilot_indices)
        return np.array(sorted(active - pilots), dtype=np.int64)

    @property
    def bits_per_symbol(self) -> int:
        return len(self.data_indices) * self.constellation_bits

    @property
    def symbol_samples(self) -> int:
        return self.fft_size + self.cp_len

    @property
    def symbols_per_second(self) -> float:
        return self.sample_rate / self.symbol_samples


# ---------------------------------------------------------------------------
# QAM constellations (Gray-coded)
# ---------------------------------------------------------------------------

def _gray_qam(bits_per_symbol: int) -> np.ndarray:
    """Return a length-2^bits constellation array indexed by integer symbol."""
    if bits_per_symbol == 2:
        # QPSK
        pts = np.array([1 + 1j, -1 + 1j, 1 - 1j, -1 - 1j]) / np.sqrt(2)
        return pts
    if bits_per_symbol == 4:
        # 16-QAM, Gray-coded
        levels = np.array([-3, -1, 3, 1])  # gray: 00→-3, 01→-1, 11→3, 10→1
        const = np.empty(16, dtype=complex)
        for i in range(16):
            re_bits = (i >> 2) & 0b11
            im_bits = i & 0b11
            const[i] = levels[re_bits] + 1j * levels[im_bits]
        const /= np.sqrt(10)  # unit average power
        return const
    raise ValueError(f"unsupported bits_per_symbol {bits_per_symbol}")


def bits_to_symbols(bits: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    """bits: 1-D uint8 array of 0/1. Returns complex symbols."""
    if len(bits) % bits_per_symbol != 0:
        pad = bits_per_symbol - (len(bits) % bits_per_symbol)
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    constellation = _gray_qam(bits_per_symbol)
    # Pack groups of bits into integer indices.
    weights = (1 << np.arange(bits_per_symbol - 1, -1, -1)).astype(np.int64)
    indices = (bits.reshape(-1, bits_per_symbol) * weights).sum(axis=1)
    return constellation[indices]


def symbols_to_bits(symbols: np.ndarray, bits_per_symbol: int) -> np.ndarray:
    """Hard-decision demap. Returns uint8 0/1 array."""
    constellation = _gray_qam(bits_per_symbol)
    # Find nearest constellation point per symbol.
    # Shape: (n_syms, n_const)
    distances = np.abs(symbols[:, None] - constellation[None, :])
    indices = distances.argmin(axis=1)
    # Unpack each index into bits.
    out = np.zeros((len(indices), bits_per_symbol), dtype=np.uint8)
    for b in range(bits_per_symbol):
        out[:, bits_per_symbol - 1 - b] = (indices >> b) & 1
    return out.reshape(-1)


# ---------------------------------------------------------------------------
# Pilots (deterministic BPSK pattern from a fixed PRBS)
# ---------------------------------------------------------------------------

def _pilot_values(n: int, seed: int = 0xC0FFEE) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice([1.0 + 0j, -1.0 + 0j], size=n)


# ---------------------------------------------------------------------------
# OFDM modulator / demodulator
# ---------------------------------------------------------------------------

def modulate(bits: np.ndarray, params: OFDMParams) -> np.ndarray:
    """Map bits → OFDM time-domain signal (real-valued, float32).

    Vectorized: builds the full (n_symbols, fft_size) spectrum matrix and runs
    one batched IFFT, instead of looping symbol-by-symbol in Python. ~5–10×
    faster on real workloads since pyfftw/FFTW threads the batch automatically.
    """
    bps = params.bits_per_symbol
    n_symbols = (len(bits) + bps - 1) // bps
    pad_bits = n_symbols * bps - len(bits)
    if pad_bits:
        bits = np.concatenate([bits, np.zeros(pad_bits, dtype=np.uint8)])

    data_idx = params.data_indices
    pilot_idx = params.pilot_indices
    pilots = _pilot_values(len(pilot_idx))
    fft_size = params.fft_size
    cp = params.cp_len
    ss = params.symbol_samples

    data_syms = bits_to_symbols(bits, params.constellation_bits)
    data_syms = data_syms.reshape(n_symbols, len(data_idx))

    # One spectrum row per symbol; fill data + pilot + Hermitian-conjugate bins.
    spectra = np.zeros((n_symbols, fft_size), dtype=complex)
    spectra[:, data_idx] = data_syms
    spectra[:, pilot_idx] = pilots[None, :]
    spectra[:, fft_size - data_idx] = np.conj(data_syms)
    spectra[:, fft_size - pilot_idx] = np.conj(pilots[None, :])

    times = _ifft(spectra, axis=1).real.astype(np.float32)

    # Per-symbol RMS normalization, vectorized.
    rms = np.sqrt(np.mean(times * times, axis=1, keepdims=True))
    rms = np.where(rms > 0, rms, 1.0)
    times = (times / rms * 0.25).astype(np.float32)

    # Add cyclic prefix (last cp samples copied to the front of each row) and flatten.
    symbols = np.empty((n_symbols, ss), dtype=np.float32)
    symbols[:, :cp] = times[:, -cp:]
    symbols[:, cp:] = times
    return symbols.reshape(-1)


def _cp_track(signal: np.ndarray, nominal_start: int, fft_size: int, cp_len: int,
              radius: int) -> int:
    """Search ±radius around nominal_start for the symbol's CP/tail match.

    Returns absolute index where the symbol body should start (CP_end). Falls
    back to nominal if no usable peak.
    """
    lo = max(0, nominal_start - radius)
    hi = min(len(signal), nominal_start + radius + fft_size + cp_len)
    seg = signal[lo:hi].astype(np.float64)
    n = len(seg) - fft_size
    if n <= cp_len:
        return nominal_start
    products = seg[:n] * seg[fft_size:fft_size + n]
    csum = np.cumsum(np.concatenate([[0.0], products]))
    metric = csum[cp_len:] - csum[:-cp_len]
    if len(metric) == 0:
        return nominal_start
    # The CP starts where metric peaks; the body starts cp_len samples later.
    cp_start_rel = int(np.argmax(metric))
    return lo + cp_start_rel


def demodulate(
    signal: np.ndarray,
    n_symbols: int,
    params: OFDMParams,
) -> np.ndarray:
    """Inverse of `modulate`. `signal` starts at the first symbol's CP. Per-symbol
    CP tracking absorbs sub-cp drift within a resync frame; the caller
    (framing._demodulate_with_resyncs) handles larger drift via resync chirps."""
    data_idx = params.data_indices
    pilot_idx = params.pilot_indices
    pilots = _pilot_values(len(pilot_idx))

    bits_per_sym = params.bits_per_symbol
    out_bits = np.zeros(n_symbols * bits_per_sym, dtype=np.uint8)

    fft_size = params.fft_size
    cp = params.cp_len
    ss = params.symbol_samples
    track_radius = cp // 8  # ±64 samples — tight, only takes up intra-frame drift

    for s in range(n_symbols):
        nominal_cp_start = s * ss
        cp_start = _cp_track(signal, nominal_cp_start, fft_size, cp, track_radius)
        body_start = cp_start + cp
        if body_start + fft_size > len(signal):
            break
        time = signal[body_start:body_start + fft_size].astype(np.float64)
        spectrum = _fft(time)

        observed_pilots = spectrum[pilot_idx]
        h_pilot = observed_pilots / pilots
        h_re = np.interp(data_idx, pilot_idx, h_pilot.real)
        h_im = np.interp(data_idx, pilot_idx, h_pilot.imag)
        h_data = h_re + 1j * h_im
        h_data = np.where(np.abs(h_data) < 1e-9, 1.0 + 0j, h_data)
        equalized = spectrum[data_idx] / h_data

        bits = symbols_to_bits(equalized, params.constellation_bits)
        out_bits[s * bits_per_sym:(s + 1) * bits_per_sym] = bits

    return out_bits
