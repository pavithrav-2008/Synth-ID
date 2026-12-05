"""Owner-ID payload with error correction (workflow step 3, "redundancy layer").

    48 information bits = 32-bit owner tag + 16-bit CRC (CRC-16/CCITT-FALSE)
    -> rate-1/2, constraint-length-7 convolutional code (the NASA/Voyager 171/133 code),
       zero-terminated: (48 + 6) * 2 = 108 coded bits
    -> spread over many pixels / samples by the carriers in wm_image.py / wm_audio.py

Decoding is soft-decision Viterbi over the per-bit correlation scores, then the CRC decides
whether the result is trustworthy. Soft Viterbi on a rate-1/2 K=7 code gains ~5 dB over
uncoded bits, and the CRC makes false positives on un-watermarked media ~2^-16 per try.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

OWNER_BITS = 32
CRC_BITS = 16
INFO_BITS = OWNER_BITS + CRC_BITS
K = 7                                # constraint length
POLYS = (0o171, 0o133)
N_CODED = (INFO_BITS + K - 1) * len(POLYS)   # 108


def crc16(bits: np.ndarray) -> int:
    """CRC-16/CCITT-FALSE over a bit array (MSB first)."""
    reg = 0xFFFF
    for b in bits.astype(np.uint8):
        top = (reg >> 15) & 1
        reg = (reg << 1) & 0xFFFF
        if top ^ int(b):
            reg ^= 0x1021
    return reg


def int_to_bits(v: int, n: int) -> np.ndarray:
    return np.array([(v >> (n - 1 - i)) & 1 for i in range(n)], dtype=np.uint8)


def bits_to_int(bits: np.ndarray) -> int:
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _parity(x: int) -> int:
    return bin(x).count("1") & 1


# state transition tables: state = last K-1 input bits
_NSTATES = 1 << (K - 1)
_OUT = np.zeros((_NSTATES, 2, len(POLYS)), dtype=np.uint8)
_NEXT = np.zeros((_NSTATES, 2), dtype=np.int64)
for _s in range(_NSTATES):
    for _b in (0, 1):
        reg = (_b << (K - 1)) | _s
        _OUT[_s, _b] = [_parity(reg & p) for p in POLYS]
        _NEXT[_s, _b] = reg >> 1


def conv_encode(bits: np.ndarray) -> np.ndarray:
    bits = np.concatenate([bits.astype(np.uint8), np.zeros(K - 1, np.uint8)])
    s, out = 0, []
    for b in bits:
        out.extend(_OUT[s, b])
        s = _NEXT[s, b]
    return np.array(out, dtype=np.uint8)


def viterbi_decode(soft: np.ndarray) -> np.ndarray:
    """Soft-decision Viterbi. ``soft`` holds one value per coded bit: positive means 1,
    negative means 0, magnitude is confidence. Returns the information bits (tail removed)."""
    n_steps = len(soft) // len(POLYS)
    soft = soft[: n_steps * len(POLYS)].reshape(n_steps, len(POLYS))
    sym = 2.0 * _OUT.astype(np.float64) - 1.0                    # (S, 2, P) in {-1, +1}
    metric = np.full(_NSTATES, -np.inf)
    metric[0] = 0.0
    back = np.zeros((n_steps, _NSTATES), dtype=np.int64)          # previous state
    bit_in = np.zeros((n_steps, _NSTATES), dtype=np.uint8)
    for t in range(n_steps):
        gain = sym @ soft[t]                                       # (S, 2)
        cand = metric[:, None] + gain                              # from state s with bit b
        new = np.full(_NSTATES, -np.inf)
        for s in range(_NSTATES):
            for b in (0, 1):
                ns = _NEXT[s, b]
                if cand[s, b] > new[ns]:
                    new[ns] = cand[s, b]
                    back[t, ns] = s
                    bit_in[t, ns] = b
        metric = new
    s = 0                                                          # zero-terminated
    out = np.zeros(n_steps, dtype=np.uint8)
    for t in range(n_steps - 1, -1, -1):
        out[t] = bit_in[t, s]
        s = back[t, s]
    return out[: n_steps - (K - 1)]


def encode_owner(tag: int) -> np.ndarray:
    """32-bit owner tag -> 108 coded bits in {0, 1}."""
    if not 0 <= tag < (1 << OWNER_BITS):
        raise ValueError("owner tag must be a 32-bit unsigned integer")
    info = int_to_bits(tag, OWNER_BITS)
    info = np.concatenate([info, int_to_bits(crc16(info), CRC_BITS)])
    return conv_encode(info)


def decode_owner(soft: np.ndarray) -> Tuple[Optional[int], float]:
    """Soft coded bits -> (owner tag or None if the CRC fails, estimated coded-bit error rate)."""
    info = viterbi_decode(np.asarray(soft, dtype=np.float64))
    tag_bits, crc_bits = info[:OWNER_BITS], info[OWNER_BITS:INFO_BITS]
    reenc = conv_encode(info)
    ber = float(np.mean((np.asarray(soft[: len(reenc)]) > 0).astype(np.uint8) != reenc))
    if crc16(tag_bits) != bits_to_int(crc_bits):
        return None, ber
    return bits_to_int(tag_bits), ber
