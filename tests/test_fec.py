import os
import numpy as np
import pytest

from tapecodec import fec


def test_rs_roundtrip_clean():
    rs = fec.RS(204)
    data = os.urandom(10_000)
    encoded = rs.encode(data)
    decoded, errs = rs.decode(encoded, len(data))
    assert decoded == data
    assert errs == 0


def test_rs_corrects_burst_within_block_limit():
    rs = fec.RS(204)
    data = os.urandom(2048)
    encoded = bytearray(rs.encode(data))
    # RS(255,204) corrects up to 25 errors per 255-byte block.
    for i in range(20):  # well under limit
        encoded[i] ^= 0xFF
    decoded, errs = rs.decode(bytes(encoded), len(data))
    assert decoded == data
    assert errs >= 20


def test_interleave_inverse():
    arr = np.arange(1000, dtype=np.int64)
    out = fec.interleave(arr, depth=37)
    back = fec.deinterleave(out, depth=37, original_len=len(arr))
    assert np.array_equal(back, arr)


def test_interleave_spreads_bursts():
    """A contiguous burst at the interleaver output should become scattered at input."""
    arr = np.arange(1000, dtype=np.int64)
    interleaved = fec.interleave(arr, depth=50)
    # Corrupt a contiguous burst in the interleaved stream.
    interleaved[100:120] = -1
    back = fec.deinterleave(interleaved, depth=50, original_len=len(arr))
    bad = np.where(back == -1)[0]
    # The corrupted positions in the original sequence should be spread out
    # (not all contiguous within a single small region).
    spread = bad.max() - bad.min()
    assert spread > 100, f"interleaver didn't spread burst: bad indices {bad}"
