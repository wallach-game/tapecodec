"""High-level per-side framing: header struct + encode/decode of one tape side.

Tape-side layout (time order):
    [LEADER 1 kHz tone, ~1.5 s]   user finds start by ear / scope
    [LINEAR CHIRP 500→10 kHz]     matched-filter sync mark
    [HEADER  OFDM symbols, QPSK]  fixed-size, RS(255,k_hdr) protected
    [PAYLOAD OFDM symbols]        configurable constellation, RS(255,k) protected
    [TRAILER 500 Hz tone]         end marker
"""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass

import numpy as np
import zstandard as zstd

from tapecodec import fec, modulation, sync


MAGIC = b"TAPE"
VERSION = 1
HEADER_STRUCT = struct.Struct(
    "<"   # little-endian, no padding
    "4s"  # magic
    "B"   # version
    "B"   # side_index (1-based)
    "B"   # total_sides
    "B"   # payload_constellation_bits (2 or 4)
    "B"   # compressed (0/1)
    "B"   # rs_k for payload
    "B"   # rs_k for header  (mirrored so decoder can verify)
    "B"   # reserved flags
    "Q"   # original_size (whole file)
    "Q"   # compressed_size (this side, in bytes, after zstd)
    "Q"   # side_offset (this side's bytes in concatenated compressed stream)
    "Q"   # payload_symbols (number of OFDM symbols carrying payload)
    "32s" # sha256_full
    "8s"  # reserved
)
HEADER_BYTES = HEADER_STRUCT.size  # = 64

HEADER_RS_K = 32          # heavy protection on header: RS(255,32) → corrects 111 errors
LEADER_DURATION = sync.LEADER_DURATION
TRAILER_DURATION = sync.TRAILER_DURATION


@dataclass
class SideHeader:
    side_index: int
    total_sides: int
    payload_constellation_bits: int
    compressed: bool
    rs_k_payload: int
    original_size: int
    compressed_size: int
    side_offset: int
    payload_symbols: int
    sha256_full: bytes

    def pack(self) -> bytes:
        return HEADER_STRUCT.pack(
            MAGIC,
            VERSION,
            self.side_index,
            self.total_sides,
            self.payload_constellation_bits,
            1 if self.compressed else 0,
            self.rs_k_payload,
            HEADER_RS_K,
            0,
            self.original_size,
            self.compressed_size,
            self.side_offset,
            self.payload_symbols,
            self.sha256_full,
            b"\x00" * 8,
        )

    @classmethod
    def unpack(cls, data: bytes) -> "SideHeader":
        fields = HEADER_STRUCT.unpack(data[:HEADER_BYTES])
        (magic, version, side_index, total_sides, pc_bits, comp,
         rs_k, rs_k_hdr, _flags, orig, comp_sz, offset, sym, sha, _r) = fields
        if magic != MAGIC:
            raise ValueError(f"bad magic: {magic!r}")
        if version != VERSION:
            raise ValueError(f"unsupported version {version}")
        if rs_k_hdr != HEADER_RS_K:
            raise ValueError(f"header rs_k mismatch: {rs_k_hdr} vs {HEADER_RS_K}")
        return cls(
            side_index=side_index,
            total_sides=total_sides,
            payload_constellation_bits=pc_bits,
            compressed=bool(comp),
            rs_k_payload=rs_k,
            original_size=orig,
            compressed_size=comp_sz,
            side_offset=offset,
            payload_symbols=sym,
            sha256_full=sha,
        )


# ---------------------------------------------------------------------------
# Bit packing
# ---------------------------------------------------------------------------

def bytes_to_bits(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    return np.unpackbits(arr)


def bits_to_bytes(bits: np.ndarray) -> bytes:
    return bytes(np.packbits(bits))


# ---------------------------------------------------------------------------
# Side encode / decode
# ---------------------------------------------------------------------------

def header_symbol_count(qpsk_params: modulation.OFDMParams) -> int:
    """How many QPSK OFDM symbols are needed to carry HEADER_BYTES through RS(255, HEADER_RS_K)?"""
    rs = fec.RS(HEADER_RS_K)
    encoded_bytes = rs.encode(b"\x00" * HEADER_BYTES)
    bits = len(encoded_bytes) * 8
    return (bits + qpsk_params.bits_per_symbol - 1) // qpsk_params.bits_per_symbol


def _symbols_per_resync_frame(params: modulation.OFDMParams) -> int:
    """How many OFDM symbols fit between consecutive resync chirps."""
    return max(1, int(sync.RESYNC_INTERVAL_SECONDS * params.symbols_per_second))


def _modulate_with_resyncs(bits: np.ndarray, params: modulation.OFDMParams,
                            sample_rate: int) -> tuple[np.ndarray, int]:
    """Modulate `bits` to a time-domain signal, inserting resync chirps every
    ~RESYNC_INTERVAL_SECONDS of OFDM symbols. Returns (signal, n_ofdm_symbols)."""
    bps = params.bits_per_symbol
    n_symbols = (len(bits) + bps - 1) // bps
    pad = n_symbols * bps - len(bits)
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])

    frame_syms = _symbols_per_resync_frame(params)
    resync = sync.make_resync_chirp(sample_rate)
    out = []
    for f_start in range(0, n_symbols, frame_syms):
        if f_start > 0:
            out.append(resync)
        f_end = min(n_symbols, f_start + frame_syms)
        frame_bits = bits[f_start * bps: f_end * bps]
        out.append(modulation.modulate(frame_bits, params))
    return np.concatenate(out).astype(np.float32), n_symbols


def _find_all_resyncs(signal: np.ndarray, n_frames: int, frame_syms: int,
                       ss: int, resync_len: int, sample_rate: int) -> list[float]:
    """Return frame start positions [pos_0, pos_1, ..., pos_{n_frames-1}] in `signal`.

    pos_0 is always 0 (first frame begins at signal start). Subsequent positions
    are located via matched-filter search on each resync chirp; failures fall
    back to nominal spacing so the resampler still has a usable anchor.
    """
    positions: list[float] = [0.0]
    cur = 0.0
    tolerance = int(0.10 * sample_rate)  # ±100 ms search window — covers cumulative wow
    for k in range(1, n_frames):
        # Frame k-1 nominally ends at cur + frame_syms*ss; chirp ends resync_len later.
        expected_end = int(cur + frame_syms * ss + resync_len)
        found = sync.find_resync(signal, sample_rate, expected_end, tolerance)
        if found < 0:
            cur = cur + frame_syms * ss + resync_len   # fall back to nominal
        else:
            cur = found
        positions.append(cur)
    return positions


def _resample_frame(signal: np.ndarray, start: float, end: float,
                     nominal_len: int) -> np.ndarray:
    """Stretch/compress signal[start:end] to exactly `nominal_len` samples via
    linear interpolation. Drift is sub-percent so linear is plenty accurate."""
    i_start = int(np.floor(start))
    i_end = min(len(signal), int(np.ceil(end)) + 1)
    if i_end - i_start < 2:
        return np.zeros(nominal_len, dtype=np.float32)
    segment = signal[i_start:i_end].astype(np.float64)
    # x_actual: actual sample positions relative to i_start
    x_actual = np.arange(len(segment), dtype=np.float64)
    # x_query: where to sample in the actual segment to produce `nominal_len` outputs
    x_query = np.linspace(start - i_start, end - i_start, nominal_len)
    return np.interp(x_query, x_actual, segment).astype(np.float32)


def _demodulate_with_resyncs(signal: np.ndarray, n_symbols: int,
                              params: modulation.OFDMParams,
                              sample_rate: int) -> np.ndarray:
    """Find all resync chirps, resample each frame to nominal length to remove
    tape wow, then demodulate the corrected signal with fixed-position sampling.

    This is the key step that lets 16-QAM survive a real cassette deck: wow
    causes intra-symbol time-warping which the FFT misreads as frequency offset
    and inter-carrier interference. Resampling against the chirp anchors removes
    the wow before the demod sees it.
    """
    bps = params.bits_per_symbol
    frame_syms = _symbols_per_resync_frame(params)
    resync_len = len(sync.make_resync_chirp(sample_rate))
    ss = params.symbol_samples
    n_frames = (n_symbols + frame_syms - 1) // frame_syms

    positions = _find_all_resyncs(signal, n_frames, frame_syms, ss, resync_len, sample_rate)

    corrected_parts: list[np.ndarray] = []
    for k in range(n_frames):
        this_syms = min(frame_syms, n_symbols - k * frame_syms)
        nominal_len = this_syms * ss
        actual_start = positions[k]
        if k + 1 < n_frames:
            # Frame k ends where the next chirp begins.
            actual_end = positions[k + 1] - resync_len
        else:
            # Last frame: no trailing chirp; trust nominal length from start.
            actual_end = actual_start + nominal_len

        actual_len = actual_end - actual_start
        # Sanity: if measured length is wildly off, the chirp finder was wrong — fall back.
        if not (0.7 * nominal_len <= actual_len <= 1.3 * nominal_len):
            actual_end = actual_start + nominal_len

        corrected_parts.append(_resample_frame(signal, actual_start, actual_end, nominal_len))

    corrected = np.concatenate(corrected_parts)
    return modulation.demodulate(corrected, n_symbols, params)


def encode_side(
    payload_bytes: bytes,
    side_index: int,
    total_sides: int,
    side_offset: int,
    original_size: int,
    sha256_full: bytes,
    *,
    sample_rate: int = 48000,
    constellation_bits: int = 4,
    rs_k: int = fec.RS_K_DEFAULT,
    compressed: bool = True,
) -> np.ndarray:
    """Encode one side's payload to a real-valued waveform (float32)."""
    params_payload = modulation.OFDMParams(
        sample_rate=sample_rate,
        constellation_bits=constellation_bits,
    )
    params_header = modulation.OFDMParams(
        sample_rate=sample_rate,
        constellation_bits=2,  # always QPSK for header
    )

    # FEC the payload, then cross-block byte interleave so bursts in the channel
    # become scattered single-byte errors that RS can correct per-block.
    rs_payload = fec.RS(rs_k)
    payload_encoded = rs_payload.encode(payload_bytes)
    payload_encoded = fec.interleave_rs_blocks(payload_encoded)
    payload_bits = bytes_to_bits(payload_encoded)

    bps = params_payload.bits_per_symbol
    n_payload_symbols = (len(payload_bits) + bps - 1) // bps

    # Build header now that we know symbol count.
    hdr = SideHeader(
        side_index=side_index,
        total_sides=total_sides,
        payload_constellation_bits=constellation_bits,
        compressed=compressed,
        rs_k_payload=rs_k,
        original_size=original_size,
        compressed_size=len(payload_bytes),
        side_offset=side_offset,
        payload_symbols=n_payload_symbols,
        sha256_full=sha256_full,
    )
    rs_header = fec.RS(HEADER_RS_K)
    hdr_encoded = rs_header.encode(hdr.pack())
    hdr_bits = bytes_to_bits(hdr_encoded)

    # Modulate. Header is short → no resync needed. Payload gets periodic resyncs.
    header_signal = modulation.modulate(hdr_bits, params_header)
    payload_signal, _ = _modulate_with_resyncs(payload_bits, params_payload, sample_rate)

    leader = sync.make_tone(sample_rate, sync.LEADER_FREQ, LEADER_DURATION)
    chirp_sig = sync.make_chirp(sample_rate)
    trailer = sync.make_tone(sample_rate, sync.TRAILER_FREQ, TRAILER_DURATION)

    return np.concatenate([leader, chirp_sig, header_signal, payload_signal, trailer]).astype(np.float32)


@dataclass
class DecodedSide:
    header: SideHeader
    payload_bytes: bytes
    bit_errors_corrected: int


def decode_side(signal: np.ndarray, sample_rate: int = 48000) -> DecodedSide:
    """Decode one channel's worth of signal back to the original payload bytes."""
    # 1. Find chirp.
    data_start = sync.find_chirp(signal, sample_rate)
    if data_start < 0:
        raise ValueError("no sync chirp found in signal")

    params_header = modulation.OFDMParams(sample_rate=sample_rate, constellation_bits=2)
    n_hdr_syms = header_symbol_count(params_header)

    ss_hdr = params_header.symbol_samples
    hdr_region = signal[data_start: data_start + n_hdr_syms * ss_hdr]
    if len(hdr_region) < n_hdr_syms * ss_hdr:
        raise ValueError("signal truncated inside header region")

    hdr_bits = modulation.demodulate(hdr_region, n_hdr_syms, params_header)
    hdr_rs_bytes = bits_to_bytes(hdr_bits)
    # Trim to exact RS-encoded header length (multiple of 255).
    rs_header = fec.RS(HEADER_RS_K)
    expected_rs_len = len(rs_header.encode(b"\x00" * HEADER_BYTES))
    hdr_rs_bytes = hdr_rs_bytes[:expected_rs_len]
    hdr_plain, hdr_errs = rs_header.decode(hdr_rs_bytes, HEADER_BYTES)
    header = SideHeader.unpack(hdr_plain)

    # 2. Demod payload using parameters from header. Resync chirps periodically
    #    re-anchor timing to bound drift from tape wow.
    params_payload = modulation.OFDMParams(
        sample_rate=sample_rate,
        constellation_bits=header.payload_constellation_bits,
    )
    payload_start = data_start + n_hdr_syms * ss_hdr
    # Pass the rest of the signal so the resync search has room to slide.
    pl_bits = _demodulate_with_resyncs(
        signal[payload_start:], header.payload_symbols, params_payload, sample_rate
    )
    pl_rs_bytes = bits_to_bytes(pl_bits)

    rs_payload = fec.RS(header.rs_k_payload)
    n_blocks = (header.compressed_size + header.rs_k_payload - 1) // header.rs_k_payload
    expected_rs_len = n_blocks * 255
    pl_rs_bytes = pl_rs_bytes[:expected_rs_len]
    pl_rs_bytes = fec.deinterleave_rs_blocks(pl_rs_bytes)
    payload_plain, pl_errs = rs_payload.decode(pl_rs_bytes, header.compressed_size)

    return DecodedSide(
        header=header,
        payload_bytes=payload_plain,
        bit_errors_corrected=hdr_errs + pl_errs,
    )


# ---------------------------------------------------------------------------
# File ↔ sides
# ---------------------------------------------------------------------------

def split_payload(
    data: bytes,
    *,
    side_minutes: float,
    sample_rate: int,
    constellation_bits: int,
    rs_k: int,
) -> list[bytes]:
    """Split compressed payload into chunks that each fit on one tape side.

    Conservative: leaves ~5% headroom against the theoretical max.
    """
    params = modulation.OFDMParams(
        sample_rate=sample_rate,
        constellation_bits=constellation_bits,
    )
    sym_per_sec = params.symbols_per_second
    bits_per_sym = params.bits_per_symbol

    # Available payload time = side_minutes minus fixed overhead (leader+chirp+header+trailer).
    overhead = LEADER_DURATION + len(sync.make_chirp(sample_rate)) / sample_rate + TRAILER_DURATION + 0.5
    payload_seconds = max(0, side_minutes * 60 - overhead)
    bits_per_side = payload_seconds * sym_per_sec * bits_per_sym
    rs_bytes_per_side = int(bits_per_side / 8 * 0.95)  # 5% headroom
    plain_bytes_per_side = rs_bytes_per_side * rs_k // 255

    if plain_bytes_per_side <= 0:
        raise ValueError("side_minutes too short for chosen parameters")

    return [
        data[i:i + plain_bytes_per_side]
        for i in range(0, len(data), plain_bytes_per_side)
    ] or [b""]


def encode_file(
    data: bytes,
    *,
    sample_rate: int = 48000,
    constellation_bits: int = 4,
    rs_k: int = fec.RS_K_DEFAULT,
    side_minutes: float = 45.0,
    compress: bool = True,
) -> tuple[list[np.ndarray], list[SideHeader]]:
    """Return one mono signal per side, plus the headers."""
    sha = hashlib.sha256(data).digest()
    original_size = len(data)

    if compress:
        # threads=-1 → libzstd uses all available cores for the compression.
        compressed = zstd.ZstdCompressor(level=19, threads=-1).compress(data)
    else:
        compressed = data

    chunks = split_payload(
        compressed,
        side_minutes=side_minutes,
        sample_rate=sample_rate,
        constellation_bits=constellation_bits,
        rs_k=rs_k,
    )
    # Pair channel-sides into stereo WAVs (L + R). When the payload fits in one
    # channel the right channel would be silent — split that lone chunk so both
    # channels carry data and the tape is actually stereo.
    if len(chunks) == 1 and len(chunks[0]) >= 200:
        only = chunks[0]
        half = len(only) // 2
        chunks = [only[:half], only[half:]]
    elif len(chunks) % 2 == 1 and len(chunks[-1]) >= 200:
        # Odd count → last side would be lonely on its own stereo WAV. Rebalance
        # by splitting the last chunk so all WAVs are full stereo.
        last = chunks[-1]
        half = len(last) // 2
        chunks = chunks[:-1] + [last[:half], last[half:]]

    # Per-side encode is CPU-bound but releases the GIL inside numpy/pyfftw/creedsolo,
    # so a ThreadPoolExecutor scales well across cores without the IPC cost of processes.
    offsets = []
    offset = 0
    for chunk in chunks:
        offsets.append(offset)
        offset += len(chunk)

    def _do_one(i: int, chunk: bytes, off: int) -> np.ndarray:
        return encode_side(
            chunk,
            side_index=i + 1,
            total_sides=len(chunks),
            side_offset=off,
            original_size=original_size,
            sha256_full=sha,
            sample_rate=sample_rate,
            constellation_bits=constellation_bits,
            rs_k=rs_k,
            compressed=compress,
        )

    if len(chunks) > 1:
        import concurrent.futures
        import os
        n_workers = min(len(chunks), os.cpu_count() or 1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
            signals = list(pool.map(lambda args: _do_one(*args),
                                     [(i, c, o) for i, (c, o) in enumerate(zip(chunks, offsets))]))
    else:
        signals = [_do_one(0, chunks[0], 0)]

    headers = [
        SideHeader(
            side_index=i + 1,
            total_sides=len(chunks),
            payload_constellation_bits=constellation_bits,
            compressed=compress,
            rs_k_payload=rs_k,
            original_size=original_size,
            compressed_size=len(chunk),
            side_offset=offsets[i],
            payload_symbols=0,
            sha256_full=sha,
        )
        for i, chunk in enumerate(chunks)
    ]
    return signals, headers


def decode_sides(decoded: list[DecodedSide]) -> bytes:
    """Stitch decoded sides (any order) back into the original file bytes."""
    if not decoded:
        raise ValueError("no decoded sides")
    sha_ref = decoded[0].header.sha256_full
    orig_size = decoded[0].header.original_size
    total = decoded[0].header.total_sides
    compressed = decoded[0].header.compressed

    seen = {}
    for d in decoded:
        if d.header.sha256_full != sha_ref:
            raise ValueError(f"side {d.header.side_index} sha mismatch with side {decoded[0].header.side_index}")
        seen[d.header.side_index] = d
    missing = [i for i in range(1, total + 1) if i not in seen]
    if missing:
        raise ValueError(f"missing sides: {missing}")

    compressed_total = b"".join(seen[i].payload_bytes for i in range(1, total + 1))

    if compressed:
        plain = zstd.ZstdDecompressor().decompress(compressed_total)
    else:
        plain = compressed_total

    if len(plain) != orig_size:
        raise ValueError(f"length mismatch: got {len(plain)}, expected {orig_size}")
    actual_sha = hashlib.sha256(plain).digest()
    if actual_sha != sha_ref:
        raise ValueError("sha256 mismatch — data corrupted beyond FEC recovery")
    return plain
