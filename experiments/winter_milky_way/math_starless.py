"""Built-in pure-mathematical starless continuum generator (no neural weights).

Uses local multi-scale point-source separation from ``star_layers`` in bounded
tiles to produce a cached RGB16 sRGB starless TIFF compatible with ``engine``.
Never invents diffuse structure; outside detected compact stellar footprints,
pixels remain untouched.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageCms
import tifffile

try:
    from .star_layers import TILE_HALO, separate_tile
    from .winter_workflow import read_rgb16_tiff
except ImportError:
    from star_layers import TILE_HALO, separate_tile
    from winter_workflow import read_rgb16_tiff
from white_balance import read_source


VERSION = 2


def _check(token):
    if token is not None:
        token.raise_if_cancelled()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_source_rgb16(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.dtype == np.dtype("uint16") and page.samplesperpixel == 3:
                return read_rgb16_tiff(path)
    image = read_source(path)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("需要已显影的 RGB 照片")
    return image


def run(source: str | Path, *, cache_root: str | Path, token=None, progress=None) -> Path:
    """Create or reuse a cached RGB16 sRGB starless TIFF using pure-math separation."""
    source = Path(source).resolve()
    _check(token)
    root = Path(cache_root).resolve()
    identity = f"math-v{VERSION}|{_sha256(source)}"
    cache = root / hashlib.sha256(identity.encode("ascii")).hexdigest()[:24]
    output = cache / "starless.tif"
    if output.is_file():
        try:
            with tifffile.TiffFile(output) as tif:
                page = tif.pages[0]
                if page.dtype == np.dtype("uint16") and page.samplesperpixel == 3:
                    if progress:
                        progress(100, "复用内置数学去星缓存")
                    return output
        except OSError:
            pass

    image = _read_source_rgb16(source)
    _check(token)
    h, w = image.shape[:2]
    # Work in bounded tiles so 42-61MP frames stay within modest RAM.
    tile_h, tile_w = 1024, 1024
    halo = min(TILE_HALO, max(32, min(h, w) // 4))
    cache.mkdir(parents=True, exist_ok=True)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    partial = cache / "starless.partial.tif"
    result = tifffile.memmap(partial, shape=image.shape, dtype=np.uint16,
                             photometric="rgb", extratags=[(34675, "B", len(profile), profile, False)])
    rows = list(range(0, h, tile_h))
    cols = list(range(0, w, tile_w))
    total = len(rows) * len(cols)
    done = 0
    try:
        for y0 in rows:
            y1 = min(h, y0 + tile_h)
            py0, py1 = max(0, y0 - halo), min(h, y1 + halo)
            for x0 in cols:
                _check(token)
                x1 = min(w, x0 + tile_w)
                px0, px1 = max(0, x0 - halo), min(w, x1 + halo)
                crop = image[py0:py1, px0:px1].astype(np.float32) / 65535.0
                sky = np.ones(crop.shape[:2], np.float32)
                layers = separate_tile(crop, sky, token=token)
                trimmed = layers.starless[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
                result[y0:y1, x0:x1] = np.rint(np.clip(trimmed, 0.0, 1.0) * 65535.0).astype(np.uint16)
                done += 1
                if progress:
                    progress(min(99, round(100 * done / max(1, total))), "内置数学去星…")
        result.flush()
    except BaseException:
        result._mmap.close()
        partial.unlink(missing_ok=True)
        raise
    result._mmap.close()
    partial.replace(output)
    if progress:
        progress(100, "内置数学去星完成")
    return output
