"""Bounded RGB proxies shared by screening analysis, canvas and filmstrip."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from pathlib import Path
from threading import Lock

from meteor_raw_io import RAW_SUFFIXES
from meteor_screening_core import screening_fast_preview


class ScreeningProxyCache:
    def __init__(self, budget=72 << 20):
        self.budget = budget
        self.cache_id = object()
        self._images = OrderedDict()
        self._pending = {}
        self._bytes = 0
        self._lock = Lock()
        self._epoch = None

    @staticmethod
    def _source_key(source, proxy):
        def identity(path):
            stat = path.stat()
            return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
        return identity(source), identity(proxy) if proxy != source else None

    def start_analysis(self, epoch):
        with self._lock:
            self._epoch = epoch

    def display(self, source, proxy=None):
        return self._read(Path(source), Path(proxy or source), None)

    def analyze(self, source, proxy, epoch):
        return self._read(source, proxy, epoch)

    def _read(self, source, proxy, epoch):
        key = self._source_key(source, proxy)
        request = key, epoch
        with self._lock:
            if epoch is None:
                # Prefer the most recent analyzed pixels, including the
                # camera's embedded RAW preview when a paired JPEG exists.
                candidates = [(key, self._epoch), request]
            else:
                # Never feed a previous scan's or unverified display pixels
                # into the detector, even if the stat tuple matches.
                candidates = [request]
            for candidate in candidates:
                if candidate in self._images:
                    self._images.move_to_end(candidate)
                    return self._images[candidate]
            for candidate in candidates:
                if candidate in self._pending:
                    future = self._pending[candidate]
                    owner = False
                    break
            else:
                future = self._pending[request] = Future()
                owner = True
        if not owner:
            return future.result()
        try:
            image = (screening_fast_preview(source, fallback_path=proxy, retain_raw_preview=False)
                     if source.suffix.lower() in RAW_SUFFIXES else screening_fast_preview(proxy))
            image.setflags(write=False)
            if self._source_key(source, proxy) != key:
                raise ValueError("打开时照片内容发生变化")
            with self._lock:
                self._images[request] = image
                self._bytes += image.nbytes
                while self._bytes > self.budget:
                    self._bytes -= self._images.popitem(last=False)[1].nbytes
            future.set_result(image)
            return image
        except Exception as error:
            future.set_exception(error)
            raise
        finally:
            with self._lock:
                self._pending.pop(request, None)
