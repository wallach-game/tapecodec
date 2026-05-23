"""Reed-Solomon FEC and symbol interleaving.

Uses the C-extension `creedsolo` (built from reedsolo's Cython source) for
~30 MB/s throughput. Falls back to pure-Python `reedsolo` if unavailable.
"""

from __future__ import annotations

import numpy as np

try:
    import creedsolo as _rs
    NATIVE = True
except ImportError:
    import reedsolo as _rs
    NATIVE = False


RS_N = 255           # codeword length (bytes)
RS_K_DEFAULT = 204   # data per codeword → 20% parity, corrects up to 25 errors


class RS:
    """Wrap creedsolo.RSCodec with bulk encode/decode over a bytestream."""

    def __init__(self, k: int = RS_K_DEFAULT):
        if not (1 <= k <= 254):
            raise ValueError(f"k must be in 1..254, got {k}")
        self.k = k
        self.n = RS_N
        self.parity = self.n - k
        self.codec = _rs.RSCodec(self.parity)

    def encode(self, data: bytes) -> bytes:
        # Pad to multiple of k, then encode each k-block to n-block.
        pad = (-len(data)) % self.k
        padded = data + b"\x00" * pad
        out = bytearray()
        for i in range(0, len(padded), self.k):
            block = bytes(padded[i:i + self.k])
            encoded = self.codec.encode(block)
            out.extend(bytes(encoded))
        return bytes(out)

    def decode(self, data: bytes, original_len: int) -> tuple[bytes, int]:
        """Decode and trim to original length. Returns (plaintext, n_errors_corrected)."""
        if len(data) % self.n != 0:
            raise ValueError(f"RS data length {len(data)} not multiple of {self.n}")
        out = bytearray()
        total_errs = 0
        for i in range(0, len(data), self.n):
            block = bytes(data[i:i + self.n])
            try:
                decoded, _, errata = self.codec.decode(block)
                total_errs += len(errata)
            except _rs.ReedSolomonError:
                # Uncorrectable — keep the data portion as best-effort.
                decoded = block[:self.k]
                total_errs += self.parity  # signal severe damage
            out.extend(bytes(decoded))
        return bytes(out[:original_len]), total_errs


def interleave(symbols: np.ndarray, depth: int) -> np.ndarray:
    """Block interleave: write rows, read columns. Spreads burst errors.

    `symbols` is a 1-D array. Returns same length and dtype.
    """
    n = len(symbols)
    width = (n + depth - 1) // depth
    pad = width * depth - n
    if pad:
        padding = np.zeros(pad, dtype=symbols.dtype)
        symbols = np.concatenate([symbols, padding])
    matrix = symbols.reshape(depth, width)
    return matrix.T.reshape(-1)[: n + pad]


def deinterleave(symbols: np.ndarray, depth: int, original_len: int) -> np.ndarray:
    n = len(symbols)
    width = n // depth
    if width * depth != n:
        raise ValueError(f"deinterleave len {n} not divisible by depth {depth}")
    matrix = symbols.reshape(width, depth)
    return matrix.T.reshape(-1)[:original_len]


def interleave_rs_blocks(rs_encoded: bytes) -> bytes:
    """Cross-block byte interleave across all RS(255,k) codewords.

    Reshape rs_encoded as (n_blocks, 255), transpose to (255, n_blocks), then
    flatten. After deinterleave, a burst of B consecutive errors in the channel
    spreads to ceil(B / n_blocks) errors per block — fully tolerable as long as
    no block exceeds 25 corrupted bytes.
    """
    if len(rs_encoded) % 255 != 0:
        raise ValueError(f"rs_encoded length {len(rs_encoded)} not multiple of 255")
    n_blocks = len(rs_encoded) // 255
    if n_blocks <= 1:
        return rs_encoded
    arr = np.frombuffer(rs_encoded, dtype=np.uint8).reshape(n_blocks, 255)
    return bytes(arr.T.reshape(-1))


def deinterleave_rs_blocks(interleaved: bytes) -> bytes:
    if len(interleaved) % 255 != 0:
        raise ValueError(f"interleaved length {len(interleaved)} not multiple of 255")
    n_blocks = len(interleaved) // 255
    if n_blocks <= 1:
        return interleaved
    arr = np.frombuffer(interleaved, dtype=np.uint8).reshape(255, n_blocks)
    return bytes(arr.T.reshape(-1))
