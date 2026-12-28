"""Read camera RAW pixels and metadata without modifying source files."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import rawpy
import tifffile


RAW_SUFFIXES = {".arw", ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".dng",
                ".raf", ".orf", ".rw2", ".pef", ".srw"}


def read_rgb(path: str | Path, *, output_bps: int = 16) -> np.ndarray:
    """Return full-size, camera-oriented RGB pixels in memory."""
    if output_bps not in (8, 16):
        raise ValueError("RAW output_bps must be 8 or 16")
    with rawpy.imread(str(path)) as raw:
        return raw.postprocess(
            half_size=False,
            demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            use_camera_wb=True,
            use_auto_wb=False,
            no_auto_bright=False,
            output_bps=output_bps,
        )


def read_exif(path: str | Path) -> dict:
    """Read TIFF/RAW EXIF fields without loading the image raster."""
    with tifffile.TiffFile(path) as tif:
        tags = tif.pages[0].tags
        exif_tag = tags.get("ExifTag")
        exif = dict(exif_tag.value) if exif_tag is not None and isinstance(exif_tag.value, dict) else {}
        orientation = tags.get("Orientation")
        exif["Orientation"] = int(orientation.value) if orientation is not None else 1
        return exif


def image_info(path: str | Path) -> tuple[int, int, str, int]:
    """Return oriented width, height, dtype and channel count without demosaic."""
    raw = rawpy.RawPy()
    try:
        raw.open_file(str(path))  # Header only; imread() would unpack the mosaic.
        sizes = raw.sizes
        width, height = int(sizes.width), int(sizes.height)
        if int(sizes.flip) in (5, 6):
            width, height = height, width
        return width, height, "uint16", 3
    finally:
        raw.close()
