"""Reusable purpose-level operations for the independent winter experiment.

Tk and scripts share these entry points. The expensive image analysis is done
once per opened image and is reused by every preview/settings change.
"""
from __future__ import annotations

from dataclasses import dataclass
import io
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import tifffile
from PIL import ImageCms

from white_balance import make_pyramid, read_source
try:
    from .engine import Model, analyze, export_image
    from .ground_editor import GroundProject, open_project
except ImportError:  # launched as a standalone desktop script
    from engine import Model, analyze, export_image
    from ground_editor import GroundProject, open_project


class _NoCancellation:
    def raise_if_cancelled(self):
        return None


@dataclass(frozen=True)
class PreparedImage:
    source: Path
    levels: list[np.ndarray]
    model: Model
    starless_source: Path | None = None
    ground_project: GroundProject | None = None


def read_rgb16_tiff(path: str | Path) -> np.ndarray:
    """Read sRGB RGB16 TIFF, including LZW when optional imagecodecs is absent.

    The normal ICC/orientation-aware project reader is preferred. The OpenCV
    fallback is restricted to a verified RGB16 LZW TIFF and preserves all 16
    bits; it never converts through Pillow or rescales an 8-bit input.
    """
    path = Path(path)
    if path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("需要 RGB 16 位 TIFF")
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.dtype != np.dtype("uint16") or page.samplesperpixel != 3:
            raise ValueError("需要真正的 RGB 16 位 TIFF，不能用 8 位图放大代替")
        compression = int(page.compression)
        profile = page.tags[34675].value if 34675 in page.tags else None
    if profile:
        description = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(profile))).lower()
        if "srgb" not in description:
            raise ValueError("无星底图须处于 sRGB 工作空间；请先转换色域")
    try:
        return read_source(path)
    except Exception as exc:
        if compression != 5 or "imagecodecs" not in str(exc).lower():
            raise
    encoded = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if bgr is None or bgr.dtype != np.uint16 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("LZW TIFF 无法以 RGB 16 位无损解码")
    # OpenCV's TIFF decoder has already applied the orientation tag (verified
    # against read_source for all eight EXIF orientations). Applying it again
    # would rotate/flip the fallback result twice.
    return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def open_developed(source: str | Path, *, starless_source: str | Path | None = None,
                   token=None, preview_starless=False, ground_mask=None,
                   balance_diagnostics=None) -> PreparedImage:
    """Read one developed image and build its reusable viewport/analysis caches."""
    source = Path(source)
    if source.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(source) as tif:
            true_rgb16 = (tif.pages[0].dtype == np.dtype("uint16") and
                          tif.pages[0].samplesperpixel == 3)
        pixels = read_rgb16_tiff(source) if true_rgb16 else read_source(source)
    else:
        pixels = read_source(source)
    starless_path = Path(starless_source) if starless_source is not None else None
    if starless_path is not None and starless_path.resolve() == source.resolve():
        raise ValueError("无星底图须是与原片不同的独立文件")
    starless = read_rgb16_tiff(starless_path) if starless_path is not None else None
    if starless is not None and starless.shape != pixels.shape:
        raise ValueError(f"去星 TIFF 的尺寸 {starless.shape[1]}×{starless.shape[0]} 与底图 "
                         f"{pixels.shape[1]}×{pixels.shape[0]} 不一致，请选择对应的去星 TIFF。")
    if token is not None:
        token.raise_if_cancelled()
    ground = None if ground_mask is not None else open_project(source, pixels.shape[:2])
    if ground is not None:
        ground_mask = ground.protection_mask if ground.protection_mask is not None else ground.mask
        ground_mask.flags.writeable = False
    model = analyze(pixels, token=token, starless=starless, preview_starless=preview_starless,
                    ground_mask=ground_mask, balance_diagnostics=balance_diagnostics)
    levels = make_pyramid(pixels, token or _NoCancellation())
    return PreparedImage(source, levels, model, starless_path, ground)


def stack_arw_sequence(sources: Sequence[str | Path], output_root: str | Path,
                       *, token=None, progress=None) -> Path:
    """Run the optional Siril RAW→aligned stack→crop→develop operation."""
    from stack_sequence import run
    return Path(run(tuple(Path(source) for source in sources), Path(output_root),
                    token=token, progress=progress))


def export_enhanced(prepared: PreparedImage, output_root: str | Path, settings: dict,
                    *, token=None, progress=None, ground_mask=None) -> Path:
    """Reopen the untouched source and publish a full-size RGB16 enhancement."""
    return Path(export_image(prepared.source, output_root, prepared.model, settings,
                             token=token, progress=progress, ground_mask=ground_mask))


def recompose_ground(folder: str | Path, ground_mask: np.ndarray,
                     *, reference_index: int | None = None,
                     transition_strength: float = 0.0, ground_denoise_strength: float = 0.0,
                     manual_override: np.ndarray | None = None,
                     token=None, progress=None) -> Path:
    """Replace the ground mask/reference over the cached Siril sky; never restack."""
    from stack_sequence import recompose
    return Path(recompose(Path(folder), ground_mask, reference_index=reference_index,
                          transition_strength=transition_strength,
                          ground_denoise_strength=ground_denoise_strength,
                          manual_override=manual_override,
                          token=token, progress=progress))
