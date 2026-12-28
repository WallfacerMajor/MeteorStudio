"""Lossless, bounded cache of final SkySeg 0/255 semantic results.

The source image is never stored. The caller supplies its complete content
digest and a verified model fingerprint, not a path or a timestamp guess.
"""
from __future__ import annotations

import hashlib
import json
import struct
import zlib

import numpy as np

from persistent_cache import get_cache

_MAGIC = b"SKY1"
_MAX_PIXELS = 80_000_000
_MAX_BLOB = 512 * 1024
_NAMESPACE = "skyseg-final-mask-v2"


def _identity(input_digest, shape, model_fingerprint, backend):
    if (not isinstance(input_digest, str) or len(input_digest) < 32 or
            not isinstance(model_fingerprint, str) or len(model_fingerprint) < 32 or
            backend not in {"CPU", "VulkanFP32", "ONNXCPU", "ONNXDirectML"} or len(shape) != 2):
        return None
    h, w = int(shape[0]), int(shape[1])
    if h <= 0 or w <= 0 or h * w > _MAX_PIXELS:
        return None
    raw = json.dumps([_NAMESPACE, input_digest, h, w, model_fingerprint, backend],
                     separators=(",", ":")).encode("ascii")
    return hashlib.sha256(raw).hexdigest()


def load_mask(input_digest: str, shape: tuple[int, int], model_fingerprint: str,
              backend: str) -> np.ndarray | None:
    key = _identity(input_digest, shape, model_fingerprint, backend)
    if key is None:
        return None
    blob = get_cache().get(_NAMESPACE, key)
    if blob is None or len(blob) < 12 or blob[:4] != _MAGIC:
        return None
    try:
        h, w = struct.unpack(">II", blob[4:12])
        if (h, w) != tuple(shape):
            return None
        packed_size = (h * w + 7) // 8
        decompressor = zlib.decompressobj()
        packed = decompressor.decompress(blob[12:], packed_size + 1)
        if (len(packed) != packed_size or not decompressor.eof or
                decompressor.unused_data or decompressor.unconsumed_tail):
            return None
        mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=h * w)
        return (mask.reshape(h, w) * 255).astype(np.uint8)
    except (ValueError, zlib.error, struct.error, MemoryError):
        return None


def save_mask(input_digest: str, shape: tuple[int, int], model_fingerprint: str,
              backend: str, mask: np.ndarray) -> bool:
    key = _identity(input_digest, shape, model_fingerprint, backend)
    if key is None or mask.shape != tuple(shape) or mask.dtype != np.uint8:
        return False
    cache = get_cache()
    # sky_mask calls load_mask first, which refreshes this state. Only retry a
    # blocked cache here so recovered disk space can resume writes. The final
    # put still checks the live free-space reserve and ownership before writing.
    if getattr(cache, "reason", "ready") != "ready":
        refresh = getattr(cache, "_refresh_space_state", None)
        if refresh is not None:
            refresh()
        if getattr(cache, "reason", "ready") != "ready":
            return False
    if not np.any(mask) or not np.all((mask == 0) | (mask == 255)):
        return False
    packed = np.packbits(mask.ravel()).tobytes()
    blob = _MAGIC + struct.pack(">II", *shape) + zlib.compress(packed, 6)
    if len(blob) > _MAX_BLOB:
        return False
    return cache.put(_NAMESPACE, key, blob)
