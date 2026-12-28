"""Small, Tk-free state helpers for editable frozen-ground masks."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import tifffile


@dataclass(frozen=True)
class GroundProject:
    folder: Path
    image: Path
    mask: np.ndarray
    auto_mask: np.ndarray
    sources: tuple[str, ...]
    reference_index: int
    fingerprint: str
    transition_strength: float = 0.0
    ground_denoise_strength: float = 0.0
    protection_mask: np.ndarray | None = None
    override_mask: np.ndarray | None = None


def open_project(image: str | Path, shape: tuple[int, int]) -> GroundProject | None:
    image = Path(image).resolve()
    metadata_path = image.parent / "winter-stack.json"
    if not metadata_path.is_file():
        return None
    data = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(data.get("schema", 0)) != 1:
        raise ValueError("无法识别冬季银河叠图记录版本")
    matching_version = next((row for row in data.get("versions", ()) if row.get("image") == image.name), None)
    if matching_version is not None:
        version = matching_version
        mask_name = version["mask"]
        reference_index = int(version["reference_index_1based"])
    elif image.name == data.get("base_image"):
        mask_name = data.get("default_ground_mask")
        reference_index = int(data.get("reference_index_1based", 1))
        version = {}
    elif image.name == data.get("current_image"):
        mask_name = data.get("current_ground_mask")
        reference_index = int(data.get("reference_index_current", data.get("reference_index_1based", 1)))
        version = {}
    else:
        return None
    mask_path = image.parent / mask_name
    mask = tifffile.imread(mask_path)
    auto_mask = tifffile.imread(image.parent / data["default_ground_mask"])
    if mask.dtype != np.uint8 or mask.ndim != 2 or mask.shape != tuple(shape):
        raise ValueError("冻结地景蒙版尺寸或位深与当前叠图不一致")
    if auto_mask.dtype != np.uint8 or auto_mask.shape != tuple(shape):
        raise ValueError("自动地景蒙版尺寸或位深不一致")
    sources = tuple(Path(row.get("source", row) if isinstance(row, dict) else row).name for row in data.get("sources", ()))
    protection_name = version.get("protection_mask")
    protection = tifffile.imread(image.parent / protection_name) if protection_name else None
    if protection is not None and (protection.shape != tuple(shape) or protection.dtype != np.uint8):
        raise ValueError("增强保护蒙版尺寸或位深与当前叠图不一致")
    override_name = version.get("manual_override_mask")
    override = tifffile.imread(image.parent / override_name) if override_name else None
    if override is not None and (override.shape != tuple(shape) or override.dtype != np.uint8):
        raise ValueError("手绘覆盖范围与当前叠图不一致")
    fingerprint = f"{metadata_path.stat().st_size}:{metadata_path.stat().st_mtime_ns}:{image.stat().st_size}:{image.stat().st_mtime_ns}"
    return GroundProject(image.parent, image, mask, auto_mask, sources, reference_index, fingerprint,
                         float(version.get("transition_strength", 0.0)),
                         float(version.get("ground_denoise_strength", 0.0)), protection, override)


def apply_polygons(base_mask: np.ndarray, operations: list[tuple[str, list[tuple[float, float]]]]) -> np.ndarray:
    result = base_mask.copy()
    h, w = result.shape
    for mode, points in operations:
        if len(points) < 3 or mode not in ("ground", "sky"):
            continue
        polygon = np.rint(np.asarray(points)*[w-1, h-1]).astype(np.int32)
        cv2.fillPoly(result, [polygon], 255 if mode == "ground" else 0)
    return result


def polygon_coverage(shape: tuple[int, int], operations: list[tuple[str, list[tuple[float, float]]]]) -> np.ndarray:
    result = np.zeros(shape, np.uint8)
    h, w = shape
    for mode, points in operations:
        if len(points) < 3 or mode not in ("ground", "sky"):
            continue
        polygon = np.rint(np.asarray(points)*[w-1, h-1]).astype(np.int32)
        cv2.fillPoly(result, [polygon], 255)
    return result


def view_mask(mask: np.ndarray, origin: tuple[int, int], zoom: float, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    sx = (origin[0] + np.arange(w, dtype=np.float32)/zoom)[None, :]
    sy = (origin[1] + np.arange(h, dtype=np.float32)/zoom)[:, None]
    mx, my = np.broadcast_arrays(sx, sy)
    return cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
