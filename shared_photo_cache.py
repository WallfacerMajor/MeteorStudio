"""Bounded process-local reuse of read-only source decodes across workspaces.

Only callers producing previews/analysis should opt in. Final exports continue
to read source files afresh. Decoder work and copies never hold the cache lock.
"""

from __future__ import annotations

import threading
import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np
import psutil
import tifffile
from PIL import Image, ImageOps


_POLICY = 'tifffile-native-series-v1'
_PIL_POLICY = 'pillow-exif-rgb-v1'
_RAW_JPEG_POLICY = 'raw-embedded-jpeg-rgb-rotation-area-v1'
_RAW_JPEG_LIMIT = 48 << 20
_LOCK = threading.RLock()
_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_FLIGHTS: dict[tuple, '_Flight'] = {}
_BYTES = 0
_GENERATION = 0
_STATS = {'hits': 0, 'misses': 0, 'waits': 0, 'skipped': 0, 'evictions': 0}


class _Flight:
    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: np.ndarray | None = None
        self.error: BaseException | None = None


def _budget() -> int:
    return min(384 << 20, max(64 << 20, int(psutil.virtual_memory().available * .025)))


def _trim_locked(limit: int) -> None:
    global _BYTES
    while _BYTES > limit and _CACHE:
        _, removed = _CACHE.popitem(last=False)
        _BYTES -= removed.nbytes
        _STATS['evictions'] += 1


def _trim_raw_locked() -> None:
    global _BYTES
    keys = [key for key in _CACHE if key[0] == _RAW_JPEG_POLICY]
    total = sum(_CACHE[key].nbytes for key in keys)
    for key in keys:
        if total <= _RAW_JPEG_LIMIT:
            break
        removed = _CACHE.pop(key)
        _BYTES -= removed.nbytes
        total -= removed.nbytes
        _STATS['evictions'] += 1


def _identity(path: Path) -> tuple:
    resolved = path.expanduser().resolve(strict=True)
    stat = resolved.stat()
    return (str(resolved), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)


def cache_stats() -> dict[str, int]:
    with _LOCK:
        return {**_STATS, 'items': len(_CACHE), 'bytes': _BYTES,
                'flights': len(_FLIGHTS)}


def clear_cache() -> None:
    """Discard retained entries; ongoing decodes still complete for their waiters."""
    global _BYTES, _GENERATION
    with _LOCK:
        _GENERATION += 1
        _CACHE.clear()
        _FLIGHTS.clear()
        _BYTES = 0
        for name in _STATS:
            _STATS[name] = 0


def _cached_array(path: Path, policy: str, decoder, *, copy: bool) -> np.ndarray:
    global _BYTES
    path = Path(path)
    key = (policy, *_identity(path))
    budget = _budget()
    with _LOCK:
        generation = _GENERATION
        found = _CACHE.get(key)
        _trim_locked(budget)
        if found is not None:
            if key in _CACHE:
                _CACHE.move_to_end(key)
            _STATS['hits'] += 1
            result = found
            flight = None
            owner = False
        else:
            flight = _FLIGHTS.get(key)
            owner = flight is None
            if owner:
                flight = _Flight()
                _FLIGHTS[key] = flight
                _STATS['misses'] += 1
            else:
                _STATS['waits'] += 1
    if found is not None:
        return result.copy() if copy else result
    if not owner:
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        if flight.value is None:
            raise RuntimeError('Shared photo decode did not return pixels')
        return flight.value.copy() if copy else flight.value
    try:
        decoded = np.asarray(decoder(path))
        if decoded.ndim not in (2, 3) or decoded.size == 0:
            raise ValueError(f'Unsupported decoded image shape: {decoded.shape}')
        if _identity(path) != key[1:]:
            raise RuntimeError(f'Input changed during decode: {path}')
        budget = _budget()
        admissible = decoded.nbytes <= min(budget, 256 << 20)
        # For oversized frames, do not make a second full-frame allocation.
        # Owners asking for mutable pixels still get a copy of the read-only
        # single-flight value; preview callers use copy=False.
        if admissible:
            with _LOCK:
                _trim_locked(max(0, budget - decoded.nbytes))
        retained = decoded.copy() if admissible else decoded
        retained.setflags(write=False)
        with _LOCK:
            if admissible and generation == _GENERATION:
                # The same path with an older mtime/size must not remain live.
                for old_key in list(_CACHE):
                    if old_key[0] == policy and old_key[1] == key[1] and old_key != key:
                        _BYTES -= _CACHE.pop(old_key).nbytes
                _CACHE[key] = retained
                _BYTES += retained.nbytes
                _trim_locked(budget)
            elif not admissible:
                _STATS['skipped'] += 1
            flight.value = retained
        if not copy:
            return retained
        return decoded if admissible and decoded.flags.writeable else decoded.copy()
    except BaseException as error:
        flight.error = error
        raise
    finally:
        with _LOCK:
            if _FLIGHTS.get(key) is flight:
                _FLIGHTS.pop(key, None)
            flight.event.set()


def cached_tiff_array(path: Path, *, copy: bool = True) -> np.ndarray:
    """Return exact tifffile pixels; copy=False returns immutable shared data."""
    return _cached_array(path, _POLICY, tifffile.imread, copy=copy)


def _decode_pillow_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        if image.mode == 'RGB' and image.getexif().get(274, 1) in (None, 1):
            return np.array(image)
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))


def cached_pillow_rgb(path: Path, *, copy: bool = True) -> np.ndarray:
    """Exact full-resolution Pillow RGB/EXIF policy; never a draft decoder."""
    return _cached_array(path, _PIL_POLICY, _decode_pillow_rgb, copy=copy)


def cached_raw_embedded_jpeg(encoded: bytes, flip: int, max_dimension: int,
                             decoder, *, retain: bool = True) -> np.ndarray:
    """Single-flight exact RGB preview decode under the shared pixel budget.

    A complete JPEG digest verifies contents on every request. RAW sensor
    pixels, fallback paths and exported frames are outside this cache.
    """
    global _BYTES
    key = (_RAW_JPEG_POLICY, hashlib.sha256(encoded).digest(), int(flip),
           max_dimension)
    budget = _budget()
    with _LOCK:
        generation = _GENERATION
        _trim_locked(budget)
        found = _CACHE.get(key)
        if found is not None:
            _CACHE.move_to_end(key)
            _STATS['hits'] += 1
            return found
        flight = _FLIGHTS.get(key)
        owner = flight is None
        if owner:
            flight = _Flight()
            _FLIGHTS[key] = flight
            _STATS['misses'] += 1
        else:
            _STATS['waits'] += 1
    if not owner:
        flight.event.wait()
        if flight.error is not None:
            raise flight.error
        if flight.value is None:
            raise RuntimeError('RAW embedded JPEG decode returned no pixels')
        return flight.value
    try:
        decoded = np.asarray(decoder())
        if (decoded.ndim != 3 or decoded.shape[2] != 3
                or decoded.dtype != np.uint8 or not decoded.size):
            raise ValueError('RAW embedded JPEG decoder returned invalid RGB pixels')
        decoded.setflags(write=False)
        insert_budget = _budget()
        with _LOCK:
            if (retain and generation == _GENERATION
                    and decoded.nbytes <= min(_RAW_JPEG_LIMIT, insert_budget)):
                _trim_locked(max(0, insert_budget - decoded.nbytes))
                _CACHE[key] = decoded
                _BYTES += decoded.nbytes
                _trim_raw_locked()
                _trim_locked(insert_budget)
            elif retain:
                _STATS['skipped'] += 1
            flight.value = decoded
        return decoded
    except BaseException as error:
        flight.error = error
        raise
    finally:
        with _LOCK:
            if _FLIGHTS.get(key) is flight:
                _FLIGHTS.pop(key, None)
            flight.event.set()
