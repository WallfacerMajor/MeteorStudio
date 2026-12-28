"""Disposable original-depth patches for the Qt composite preview."""
from __future__ import annotations

import hashlib
import io
import json
import os
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from threading import Lock

import numpy as np

from persistent_cache import PersistentCache, _settings, make_file_key


NAMESPACE = "qt-composite-patches-v1"
MAX_SIGNAL_BYTES = 8 << 20
MAX_SAMPLE_BYTES = 4 << 20
MAX_BATCH_BYTES = 16 << 20
_store_lock = Lock()


@lru_cache(maxsize=8)
def _store(settings):
    # A compressed NPZ may grow slightly for noisy long trails.
    return PersistentCache(dict(settings), max_entry_bytes=MAX_SIGNAL_BYTES + (64 << 10))


def patch_store(inputs=()):
    settings = _settings()
    if settings["disabled"]:
        return None
    configured = Path(settings["directory"])
    directory = Path(os.environ.get("METEOR_COMPOSITE_CACHE_DIR") or
                     configured.with_name(configured.name + "-composite-v1")).resolve()
    for path in inputs:
        source = Path(path).resolve().parent
        if directory == source or source in directory.parents:
            return None
    settings["directory"] = str(directory)
    # lru_cache guards its own dictionary, but can run the constructor on
    # several misses at once. The filmstrip and preview open this store together.
    with _store_lock:
        return _store(tuple(sorted(settings.items())))


@lru_cache(maxsize=2048)
def _identity(filename, _size, _mtime, _ctime, _inode, _device):
    return make_file_key(filename, algorithm=NAMESPACE)


def file_identity(filename):
    stat = Path(filename).stat()
    return _identity(str(filename), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns,
                     stat.st_ino, stat.st_dev)


def patch_key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pack(**arrays):
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    return stream.getvalue()


def unpack(data, *keys):
    if data:
        try:
            with np.load(io.BytesIO(data), allow_pickle=False) as archive:
                return tuple(archive[key] for key in keys)
        except (OSError, ValueError, KeyError):
            pass
    return None


class PendingPatches:
    """Keep a bounded set of unpacked patches until the editor is idle."""

    def __init__(self):
        self.items = OrderedDict()
        self.size = 0

    def remember(self, key, **arrays):
        self.discard(key)
        size = sum(np.asarray(value).nbytes for value in arrays.values())
        if size > MAX_BATCH_BYTES:
            return
        self.items[key] = arrays, size
        self.size += size
        while self.size > MAX_BATCH_BYTES:
            self.size -= self.items.popitem(last=False)[1][1]

    def discard(self, key):
        _, size = self.items.pop(key, (None, 0))
        self.size -= size

    def get(self, key, *names):
        item = self.items.get(key)
        if item:
            return tuple(item[0][name] for name in names)
        return None

    def flush(self, store):
        if self.items and store:
            store.put_many(NAMESPACE, {key: pack(**arrays) for key, (arrays, _) in self.items.items()})
        self.items.clear()
        self.size = 0


def cached_thumbnail(filename, frame=None):
    store = patch_store([filename])
    if store is None or store.reason != "ready":
        return None
    key = patch_key("thumbnail", file_identity(filename))
    cached = unpack(store.get(NAMESPACE, key), "rgb")
    if cached:
        return cached[0]
    if frame is None:
        return None
    import cv2
    h, w = frame.shape[:2]
    factor = min(192 / max(w, h), 1.)
    size = max(1, round(w * factor)), max(1, round(h * factor))
    rgb = np.right_shift(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), 8).astype(np.uint8)
    store.put(NAMESPACE, key, pack(rgb=rgb))
    return rgb


class LocalSource:
    """Virtual uint16 frame whose pixels are read only inside the core's crop."""

    dtype = np.dtype(np.uint16)

    def __init__(self, shape, read_frame, store, identity, pending):
        self.shape = (*shape, 3)
        self.read_frame = read_frame
        self.store = store
        self.identity = identity
        self.pending = pending

    def __getitem__(self, index):
        ys, xs = index
        key = patch_key("sample", self.identity, self.shape, xs.start, ys.start, xs.stop, ys.stop)
        cached = (self.pending.get(key, "pixels") or
                  unpack(self.store.get(NAMESPACE, key), "pixels"))
        if cached and cached[0].shape == (ys.stop - ys.start, xs.stop - xs.start, 3):
            return cached[0]
        pixels = self.read_frame()[index]
        if pixels.nbytes <= MAX_SAMPLE_BYTES:
            self.pending.remember(key, pixels=np.ascontiguousarray(pixels))
        return pixels
