"""Conservative fixed-tripod ground denoising in original camera coordinates.

Inputs are unregistered linear RGB16 TIFFs. This module never averages the
sky-aligned images. The caller blends its output only into a separately
validated ground region, leaving sky and the transition to the caller.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import tifffile


@dataclass(frozen=True)
class GroundReport:
    accepted: tuple[int, ...]
    rejected: tuple[dict, ...]
    fallback_fraction: float
    output: Path
    confidence: Path


def _gray(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _frame_gate(frames, reference_index, token=None):
    """Reject changed framing/exposure using ground-heavy lower-field structure."""
    ref = frames[reference_index]
    h, w = ref.shape[:2]
    y0 = round(h*.64)
    target = (max(48, w//8), max(32, (h-y0)//8))
    def fingerprint(frame):
        sample = cv2.resize(frame[y0:], target, interpolation=cv2.INTER_AREA)
        gray = _gray(sample)
        structure = cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.2), cv2.CV_32F)
        return gray, structure
    ref_gray, ref_structure = fingerprint(ref)
    ref_level = float(np.median(ref_gray))
    accepted, rejected = [], []
    for index, frame in enumerate(frames):
        if token is not None:
            token.raise_if_cancelled()
        if index == reference_index:
            accepted.append(index)
            continue
        gray, structure = fingerprint(frame)
        level = float(np.median(gray))
        ratio = level/max(ref_level, 50)
        shift, response = cv2.phaseCorrelate(ref_structure, structure)
        moved = max(abs(shift[0]), abs(shift[1]))*8
        reason = ("地景曝光突变" if not .88 <= ratio <= 1.12 else
                  "机位/地景位移" if moved > 1.25 and response >= .18 else
                  "地景无法可靠配准" if response < .08 else "")
        if reason:
            rejected.append(dict(index=index, reason=reason, shift_px=round(moved, 2),
                                 correlation=round(float(response), 3), exposure_ratio=round(ratio, 3)))
        else:
            accepted.append(index)
    return accepted, rejected


def combine(linear_paths: Sequence[str | Path], reference_index: int, output: str | Path,
            *, token=None, progress=None) -> Path:
    """Write a full-size linear RGB16 TIFF without touching any input.

    Pixel changes use a temporal median only where the whole sequence is
    stable. Motion, bright lamps, abrupt local brightness and fine moving edges
    use the reference pixel. A grayscale confidence TIFF and JSON report sit
    next to the output for diagnostics/optional caller blending.
    """
    paths = tuple(Path(path).resolve() for path in linear_paths)
    if len(paths) < 2 or not 0 <= reference_index < len(paths):
        raise ValueError("地景降噪至少需要两张线性帧及有效参考索引")
    output = Path(output).resolve()
    if output.exists() or output in paths:
        raise ValueError("地景输出必须是尚不存在的新路径")
    if output.parent in {path.parent for path in paths}:
        raise ValueError("地景输出目录必须与输入临时线性帧分开")
    frames = [tifffile.memmap(path) for path in paths]
    shape = frames[reference_index].shape
    if len(shape) != 3 or shape[2] != 3 or frames[reference_index].dtype != np.uint16:
        raise ValueError("地景输入须为 RGB16 TIFF")
    if any(frame.shape != shape or frame.dtype != np.uint16 for frame in frames):
        raise ValueError("线性帧尺寸或位深不一致")
    accepted, rejected = _frame_gate(frames, reference_index, token)
    output.parent.mkdir(parents=True, exist_ok=True)
    confidence_path = output.with_name(output.stem + "-confidence.tif")
    report_path = output.with_suffix(".json")
    result = tifffile.memmap(output, shape=shape, dtype=np.uint16, photometric="rgb", bigtiff=True)
    confidence = tifffile.memmap(confidence_path, shape=shape[:2], dtype=np.uint8, bigtiff=True)
    h, w = shape[:2]
    fallback_count = 0
    try:
        for y in range(0, h, 128):
            if token is not None:
                token.raise_if_cancelled()
            y1 = min(h, y+128)
            for x in range(0, w, 256):
                if token is not None:
                    token.raise_if_cancelled()
                x1 = min(w, x+256)
                ref = np.asarray(frames[reference_index][y:y1, x:x1], dtype=np.uint16)
                if len(accepted) < 3:
                    result[y:y1, x:x1] = ref
                    confidence[y:y1, x:x1] = 0
                    fallback_count += ref.shape[0]*ref.shape[1]
                    continue
                stack = np.stack([frames[i][y:y1, x:x1] for i in accepted])
                luma = stack.astype(np.float32).mean(axis=3)
                med_luma = np.median(luma, axis=0)
                mad = np.median(np.abs(luma-med_luma[None]), axis=0)
                median = np.median(stack, axis=0).astype(np.uint16)
                ref_luma = ref.astype(np.float32).mean(axis=2)
                difference = np.abs(ref_luma-med_luma)
                # Noise tolerance scales with measured high-ISO temporal noise;
                # scene motion and small bright sources must clear it to pass.
                unstable = (mad > np.maximum(500, med_luma*.075))
                unstable |= difference > np.maximum(650, 2.5*mad)
                unstable |= ref.max(axis=2) > 51000
                # Tree/edge motion can have a stable median yet leave a ghost.
                edge = cv2.Laplacian(ref_luma, cv2.CV_32F)
                unstable |= (np.abs(edge) > 900) & (difference > np.maximum(220, 1.2*mad))
                # A small safety halo keeps branch silhouettes and lamps crisp.
                unstable = cv2.dilate(unstable.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                result[y:y1, x:x1] = np.where(unstable[..., None], ref, median)
                confidence[y:y1, x:x1] = np.where(unstable, 0, 255).astype(np.uint8)
                fallback_count += int(np.count_nonzero(unstable))
            if progress:
                progress(min(99, round(100*y1/h)), "原相机坐标地景稳健降噪…")
        result.flush()
        confidence.flush()
        report = GroundReport(tuple(accepted), tuple(rejected), fallback_count/(h*w), output, confidence_path)
        report_path.write_text(json.dumps({"accepted_indices": report.accepted,
                                           "rejected": report.rejected,
                                           "fallback_fraction": report.fallback_fraction,
                                           "reference_index": reference_index,
                                           "source_count": len(paths)}, ensure_ascii=False, indent=2), encoding="utf-8")
        if progress:
            progress(100, "地景降噪完成")
        return output
    finally:
        result._mmap.close()
        confidence._mmap.close()
        for frame in frames:
            if hasattr(frame, "_mmap") and frame._mmap is not None:
                frame._mmap.close()
