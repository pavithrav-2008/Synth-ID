"""Image (and video-frame) owner-ID watermark: keyed, tiled, mid-frequency spread spectrum.

Embedding
    A 128x128-pixel tile is a 32x32 grid of 4x4-pixel cells. A keyed permutation makes 256 cells
    "sync" cells and spreads the 108 coded payload bits over the other 768 (7 cells per bit).
    Every cell carries a keyed +-1 chip; data cells are multiplied by their bit (+-1). The cell
    grid is lightly smoothed, so the energy sits at periods of ~8 px: the low/mid DCT
    coefficients JPEG and H.264 keep even at low quality, not the high ones they zero first.
    The tile repeats over the whole image (redundancy + crop resistance) and is added to luma
    only, scaled by the perceptual mask, with a hard L-inf cap of ``strength`` /255.

Detection (blind: needs the key, not the original)
    high-pass luma -> local contrast normalisation -> fold every tile onto one 128x128 tile
    (adds up all repetitions, any crop offset just rolls the tile) -> FFT cross-correlation
    with the sync pattern finds the offset -> per-cell matched filter -> 108 soft bits ->
    Viterbi + CRC (payload.py). A small search over rescale factors handles resizing.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
from PIL import Image
from scipy import ndimage

from . import payload
from .masks import image_mask, luma

TILE = 128
CELL = 4
GRID = TILE // CELL
N_SYNC = 256
SMOOTH = 1.0
SCALES = (1.0, 0.9, 0.8, 0.75, 2 / 3, 0.5, 1.1, 1.25, 1.5, 2.0)
SYNC_Z_MIN = 6.0
EXTRA_KEY_Z_MIN = 5.0    # keys after the first (browser keys) must also show a clear sync peak


def _rng(key: bytes, label: str) -> np.random.Generator:
    import hashlib
    seed = int.from_bytes(hashlib.sha256(key + b"|" + label.encode()).digest()[:16], "big")
    return np.random.Generator(np.random.PCG64(seed))


@dataclass(frozen=True)
class WebKey:
    """Key of the browser page (``web/protect.html``). The page derives its cell layout and owner
    tags with FNV-1a + mulberry32 instead of SHA-256 + PCG64; same tile, cells, sync, ECC and
    smoothing otherwise. ``WebKey(vault.wm_key.hex())`` is what ``python -m synthid key`` hands
    to the page; ``DEMO_WEB_KEY`` is the page's built-in public key. The layout seed is 32 bits,
    so a browser mark identifies an owner but is weaker against forgery than a Python mark."""
    key: str


DEMO_WEB_KEY = WebKey("synthid-demo-key-v1")
Key = Union[bytes, WebKey]


def _fnv1a(s: str) -> int:
    """32-bit FNV-1a over UTF-16 code units (JavaScript ``charCodeAt``)."""
    b = s.encode("utf-16-le")
    h = 2166136261
    for i in range(0, len(b), 2):
        h ^= b[i] | (b[i + 1] << 8)
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def _mulberry32(seed: int):
    """Bit-exact port of the page's ``rng(seed)``: floats in [0, 1)."""
    a = seed & 0xFFFFFFFF

    def imul(x: int, y: int) -> int:
        return (x * y) & 0xFFFFFFFF

    def nxt() -> float:
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = imul(a ^ (a >> 15), 1 | a)
        t = ((t + imul(t ^ (t >> 7), 61 | t)) & 0xFFFFFFFF) ^ t
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0
    return nxt


def web_owner_tag(key: WebKey, owner: str) -> int:
    """Owner tag the browser page embeds for ``owner`` (its ``tagFor``)."""
    return _fnv1a(key.key + "|owner|" + (owner.strip().lower() or "synth-id user"))


@dataclass(frozen=True)
class Layout:
    chips: np.ndarray        # (GRID, GRID) +-1
    bit_of: np.ndarray       # (GRID, GRID) coded-bit index, -1 for sync cells


def _web_layout(key: WebKey) -> Layout:
    r = _mulberry32(_fnv1a(key.key + "|layout"))
    chips = np.array([-1.0 if r() < 0.5 else 1.0 for _ in range(GRID * GRID)])
    perm = list(range(GRID * GRID))
    for i in range(len(perm) - 1, 0, -1):                          # Fisher-Yates, as in the page
        j = int(r() * (i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    bit_of = np.full(GRID * GRID, -1, dtype=np.int64)
    bit_of[np.array(perm[N_SYNC:])] = np.arange(GRID * GRID - N_SYNC) % payload.N_CODED
    return Layout(chips.reshape(GRID, GRID), bit_of.reshape(GRID, GRID))


@lru_cache(maxsize=8)
def layout(key: Key) -> Layout:
    if isinstance(key, WebKey):
        return _web_layout(key)
    g = _rng(key, "image-layout")
    chips = g.choice(np.array([-1.0, 1.0]), size=(GRID, GRID))
    perm = g.permutation(GRID * GRID)
    bit_of = np.full(GRID * GRID, -1, dtype=np.int64)
    data = perm[N_SYNC:]
    bit_of[data] = np.arange(len(data)) % payload.N_CODED
    return Layout(chips, bit_of.reshape(GRID, GRID))


def _cells_to_pixels(cells: np.ndarray, k: int = 1) -> np.ndarray:
    pix = np.kron(cells, np.ones((CELL * k, CELL * k)))
    return ndimage.gaussian_filter(pix, SMOOTH * k, mode="wrap")


def embed_scale(h: int, w: int, video: bool = False) -> int:
    """Grid magnification for this resolution. Platforms downscale big media (a 12 MP photo
    to ~1080 px, 1080p video to 480p); a magnified grid keeps cells >= ~4 px afterwards.
    The detector's blind scale estimate finds the magnification on its own."""
    ref = 540 if video else 512
    return int(max(1, min(8, round(min(h, w) / ref))))


@lru_cache(maxsize=32)
def tile_pattern(key: bytes, tag: int, k: int = 1) -> np.ndarray:
    """(TILE*k, TILE*k) float pattern in [-1, 1] carrying ``tag``."""
    lay = layout(key)
    code = 2.0 * payload.encode_owner(tag).astype(np.float64) - 1.0
    signs = np.where(lay.bit_of < 0, 1.0, code[np.maximum(lay.bit_of, 0)])
    p = _cells_to_pixels(lay.chips * signs, k)
    return (p / np.abs(p).max()).astype(np.float32)


@lru_cache(maxsize=8)
def _sync_pattern(key: bytes) -> np.ndarray:
    lay = layout(key)
    return _cells_to_pixels(np.where(lay.bit_of < 0, lay.chips, 0.0))


def tiled(pattern: np.ndarray, h: int, w: int) -> np.ndarray:
    t = pattern.shape[0]
    reps = (-(-h // t), -(-w // t))
    return np.tile(pattern, reps)[:h, :w]


def watermark_delta(rgb: np.ndarray, tag: int, key: bytes, strength: float = 3.0,
                    mask: Optional[np.ndarray] = None, k: Optional[int] = None) -> np.ndarray:
    """Luma offset (H, W) float32 in /255 units, |.| <= strength. Add it to all three channels."""
    h, w = rgb.shape[:2]
    m = image_mask(rgb) if mask is None else mask
    k = embed_scale(h, w) if k is None else k
    return (strength * m * tiled(tile_pattern(key, tag, k), h, w)).astype(np.float32)


def embed(rgb: np.ndarray, tag: int, key: bytes, strength: float = 3.0,
          mask: Optional[np.ndarray] = None, k: Optional[int] = None) -> np.ndarray:
    """(H, W, 3) uint8 -> watermarked uint8. Max change per pixel = ceil(strength)."""
    d = watermark_delta(rgb, tag, key, strength, mask, k)
    return np.clip(np.rint(rgb.astype(np.float32) + d[..., None]), 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------- detection

def _residual(y: np.ndarray) -> np.ndarray:
    r = y - ndimage.gaussian_filter(y, 3.0)
    local = np.sqrt(ndimage.gaussian_filter(r * r, 6.0)) + 1.0
    return r / local


def _fold(r: np.ndarray) -> np.ndarray:
    h, w = r.shape
    ph, pw = (-h) % TILE, (-w) % TILE
    r = np.pad(r, ((0, ph), (0, pw)))
    return r.reshape(r.shape[0] // TILE, TILE, r.shape[1] // TILE, TILE).sum(axis=(0, 2))


def _deblock(F: np.ndarray) -> np.ndarray:
    """Remove the 8-px-periodic part of a folded tile. JPEG / H.264 blocking artefacts repeat
    every 8 px and TILE is a multiple of 8, so they would add up coherently in the fold; the
    keyed watermark has almost no 8-periodic component, so this costs it nothing."""
    p = F.reshape(TILE // 8, 8, TILE // 8, 8).mean(axis=(0, 2))
    return F - np.tile(p, (TILE // 8, TILE // 8))


def folded_residual(rgb: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Folded, whitened luma residual of one frame after undoing a resize by ``scale``."""
    if abs(scale - 1.0) > 1e-6:
        h, w = rgb.shape[:2]
        nh, nw = max(TILE, round(h / scale)), max(TILE, round(w / scale))
        rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC))
    return _fold(_residual(luma(rgb)))


def _sync(F: np.ndarray, key: bytes):
    F = _deblock(F)
    S = _sync_pattern(key)
    c = np.fft.ifft2(np.fft.fft2(F) * np.conj(np.fft.fft2(S))).real
    i = int(np.argmax(c))
    dy, dx = divmod(i, TILE)
    z = (c.flat[i] - np.median(c)) / (c.std() + 1e-12)
    return float(z), dy, dx


def _soft_bits(F: np.ndarray, key: bytes, dy: int, dx: int) -> np.ndarray:
    lay = layout(key)
    A = np.roll(_deblock(F), (-dy, -dx), axis=(0, 1))
    A = ndimage.gaussian_filter(A, SMOOTH, mode="wrap")            # matched filter
    cells = A.reshape(GRID, CELL, GRID, CELL).sum(axis=(1, 3)) * lay.chips
    soft = np.zeros(payload.N_CODED)
    data = lay.bit_of >= 0
    np.add.at(soft, lay.bit_of[data], cells[data])
    return soft / (np.std(soft) + 1e-12)


def detect_folded(F: np.ndarray, key: bytes) -> Dict:
    z, dy, dx = _sync(F, key)
    tag, ber = payload.decode_owner(_soft_bits(F, key, dy, dx))
    return {"detected": tag is not None, "owner_tag": tag, "sync_z": round(z, 2),
            "bit_error_rate": round(ber, 4), "offset": [dy, dx]}


def estimate_scales(rgb: np.ndarray, k: int = 4) -> List[float]:
    """Blind resize estimates: the watermark repeats every TILE * magnification px, so the
    residual's autocorrelation peaks at the (rescaled) period along both axes. Returns the
    ``k`` strongest distinct peaks; the sync z-score and the CRC decide between them."""
    r = _residual(luma(rgb))
    r = r - r.mean()
    h, w = r.shape
    ac = np.fft.ifft2(np.abs(np.fft.fft2(r)) ** 2).real
    lo, hi = int(TILE * 0.4), min(int(TILE * 8.5), h // 2, w // 2)
    if hi - lo < 4:
        return []
    lags = np.arange(lo, hi)
    prof = ac[0, lags] + ac[lags, 0]
    prof = prof - ndimage.uniform_filter1d(prof, 15)               # remove the smooth decay
    out: List[float] = []
    for i in np.argsort(prof)[::-1]:
        if len(out) >= k:
            break
        if 0 < i < len(prof) - 1:                                  # parabolic sub-sample peak
            a, b, c = prof[i - 1], prof[i], prof[i + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if den != 0 else 0.0
        else:
            off = 0.0
        sc = float((lags[i] + off) / TILE)
        if all(abs(sc - o) / o > 0.04 for o in out):
            out.append(sc)
    return out


def estimate_scale(rgb: np.ndarray) -> Optional[float]:
    est = estimate_scales(rgb, 1)
    return est[0] if est else None


def detect_frames(frames: Sequence[np.ndarray], key: Union[Key, Sequence[Key]],
                  scales: Iterable[float] = SCALES) -> Dict:
    """Blind detection over one or more frames of the same size (video: summing frames adds up
    the temporally constant pattern while moving content averages out). The resize search runs
    on the first few frames; the best candidates are then re-folded over all frames.

    ``key`` may be a list of keys (e.g. the vault key and browser keys): the folded residuals do
    not depend on the key, so each extra key only costs a sync correlation and a Viterbi decode.
    The result's ``key_index`` says which key matched (or scored best)."""
    keys = [key] if isinstance(key, (bytes, WebKey)) else list(key)
    scales = list(scales)
    for est in estimate_scales(frames[0]):
        if all(abs(est - s) > 0.01 for s in scales):
            scales = [est] + scales
    probe = frames[:3]
    folded = [(s, sum(folded_residual(f, s) for f in probe)) for s in scales]
    tried: List[Dict] = []
    for ki, k in enumerate(keys):
        cand = sorted(({"scale": s, "z": _sync(F, k)[0], "F": F, "ki": ki} for s, F in folded),
                      key=lambda t: -t["z"])
        tried.extend(cand[:3])                                     # strongest sync peaks per key
    tried.sort(key=lambda t: -t["z"])
    full: Dict[float, np.ndarray] = {}
    best = None
    for t in tried:
        F = t["F"]
        if len(frames) > len(probe):
            if t["scale"] not in full:
                full[t["scale"]] = F + sum(folded_residual(f, t["scale"]) for f in frames[len(probe):])
            F = full[t["scale"]]
        res = detect_folded(F, keys[t["ki"]])
        res["scale"] = round(t["scale"], 4)
        res["frames_used"] = len(frames)
        res["key_index"] = t["ki"]
        if res["detected"] and t["ki"] > 0 and t["z"] < EXTRA_KEY_Z_MIN:
            res.update(detected=False, owner_tag=None)              # keep false positives at one key's rate
        if res["detected"]:
            return res
        if best is None:
            best = res
    best["detected"] = False
    return best


def detect(rgb: np.ndarray, key: Union[Key, Sequence[Key]], scales: Iterable[float] = SCALES) -> Dict:
    return detect_frames([rgb], key, scales)
