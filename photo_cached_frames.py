"""Reopen previously decoded photos without touching the source volume."""
from __future__ import annotations

from collections import OrderedDict
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from photo_temporal_review import ANALYSIS_EDGE, CACHE_REVISION, Frame


def local_path(value):
    return Path(value).expanduser().resolve()


class CachedPhotoFrames:
    """Treat source paths as labels; only index and pixel cache files are opened."""

    def __init__(self,index_path):
        local = local_path(index_path)
        document = json.loads(local.read_text(encoding="utf-8-sig"))
        if document.get("format") != "meteor-photo-local-cache-index-v1":
            raise ValueError("请选择星野的本地照片缓存索引")
        directory = local_path(document["cache_dir"])
        self._paths = {}
        self._recent = OrderedDict()
        self._excluded_centers = {Path(value) for value in document.get("excluded_centers",())}
        for item in document["frames"]:
            path = Path(item["path"])
            if item.get("cache_file"):
                target_name = Path(item["cache_file"])
                if str(target_name) != target_name.name or target_name.suffix != ".npz":
                    raise ValueError("照片像素缓存不在指定目录")
                target = directory/target_name
            else:
                native = bool(item.get("native",False))
                values = (int(item["size"]),int(item["modified_ns"]),ANALYSIS_EDGE,native)
                key = sha256(CACHE_REVISION+os.fsencode(path)+str(values).encode()).hexdigest()
                target = directory/f"{key}.npz"
            if target.is_file():
                self._paths[path] = target

    def has(self,path):
        return Path(path) in self._paths

    def has_center(self,path):
        return self.has(path) and Path(path) not in self._excluded_centers

    def get(self,path):
        path = Path(path)
        if path in self._recent:
            self._recent.move_to_end(path)
            return self._recent[path]
        if path not in self._paths:
            raise FileNotFoundError(f"本地像素缓存缺少 {path.name}")
        with np.load(self._paths[path],allow_pickle=False) as data:
            pixels = data["gray"]
            height,width = map(int,data["source_size"])
        if pixels.ndim!=2 or pixels.dtype!=np.uint8 or min(pixels.shape)<2:
            raise ValueError(f"本地照片像素缓存损坏 {path.name}")
        frame = Frame(path,pixels,width,height)
        self._recent[path] = frame
        if len(self._recent)>7:
            self._recent.popitem(last=False)
        return frame
