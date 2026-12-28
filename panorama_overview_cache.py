"""Verified base overviews for strip-wise panorama export."""
from __future__ import annotations

import zlib

import cv2
import numpy as np

from persistent_cache import get_cache, make_file_key


_NAMESPACE = "panorama-overview-v1"
_CHUNK_BYTES = 256 * 1024


def file_stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


class PanoramaOverview:
    def __init__(self, path, info, *, shape, scale, rows):
        self.scale = scale
        self.pixels = np.zeros((*shape, 3), np.uint8)
        self.base = None
        self.hit = False
        self._cache = get_cache()
        self._keys = []
        self.stamp = file_stamp(path)
        if self._cache.reason not in {"ready", "low_space_readonly"}:
            return
        key = make_file_key(path, algorithm=_NAMESPACE, full_content=True, parameters={
            "source_shape": info["shape"], "orientation": info["orientation"], "rows": rows,
            "output_shape": shape, "scale": scale, "resize": "shift8-area-per-strip",
            "opencv": cv2.__version__,
        })
        if file_stamp(path) != self.stamp:
            raise ValueError("底图在读取期间发生变化")
        self._keys = [f"{key}.{offset // _CHUNK_BYTES}"
                      for offset in range(0, self.pixels.nbytes, _CHUNK_BYTES)]
        records = self._cache.get_many(_NAMESPACE, self._keys)
        try:
            if len(records) == len(self._keys):
                encoded = bytearray()
                for name in self._keys:
                    decoder = zlib.decompressobj()
                    expected = min(_CHUNK_BYTES, self.pixels.nbytes - len(encoded))
                    part = decoder.decompress(records[name], expected + 1)
                    if len(part) != expected or not decoder.eof or decoder.unused_data:
                        raise ValueError("invalid overview cache chunk")
                    encoded.extend(part)
                self.pixels[:] = np.frombuffer(encoded, np.uint8).reshape(self.pixels.shape)
                self.hit = True
        except (ValueError, zlib.error):
            pass
        if not self.hit and self._cache.reason == "ready":
            self.base = self.pixels.copy()

    def put_band(self, row, raw, block):
        first = round(row * self.scale)
        stop = min(self.pixels.shape[0], round((row + len(block)) * self.scale))
        if first >= stop:
            return
        size = self.pixels.shape[1], stop - first
        if self.base is not None:
            self.base[first:stop] = _resize(raw, size)
            if raw is block:
                self.pixels[first:stop] = self.base[first:stop]
                return
        self.pixels[first:stop] = _resize(block, size)

    def finish(self, path):
        if file_stamp(path) != self.stamp:
            raise ValueError("底图在导出期间发生变化")
        if self.base is not None:
            raw = memoryview(self.base).cast("B")
            self._cache.put_many(_NAMESPACE, {
                key: zlib.compress(raw[offset:offset + _CHUNK_BYTES], level=1)
                for key, offset in zip(self._keys, range(0, len(raw), _CHUNK_BYTES))
            })


def _resize(block, size):
    return cv2.resize(np.right_shift(block[:, :, :3], 8).astype(np.uint8), size, interpolation=cv2.INTER_AREA)
