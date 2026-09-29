"""Temporal meteor screening without a pre-existing clean base image."""

from __future__ import annotations

import json
import hashlib
import os
import queue
import shutil
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import psutil
import rawpy
import tifffile
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageOps, ImageTk
from threadpoolctl import threadpool_limits
from platform_utils import open_folder
from error_dialog import append_runtime_log, show_copyable_error, show_runtime_log
from meteor_detection import (
    ML_FEATURE_NAMES,
    calibrate_secondary_candidate_scores,
    candidate_feature_vector,
    predict_gradient_boosting,
    prepare_ml_maps,
)
from background_tasks import BackgroundTaskScheduler, CancellationToken
from ui_navigation import keep_tree_row_in_navigation_runway


RAW_SUFFIXES = {".arw", ".nef", ".nrw", ".cr2", ".cr3", ".crw"}
IMAGE_SUFFIXES = RAW_SUFFIXES | {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
SCREENING_ALGORITHM_VERSION = "2026-09-29-skyseg-metdetpy-v11"
SCREENING_SCHEDULING_VERSION = "bounded-refinement-pipeline-v1"


def screening_model_signature(model: dict | None) -> str:
    """Tie checkpoint scores to the exact loaded model, including legacy scoring."""
    from pretrained_detection import backend_signature
    return hashlib.sha256(json.dumps(
        {"ranker": model, "pretrained": backend_signature()},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()


def screening_frame_signature(image: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(image).data)
    return digest.hexdigest()


def screening_decode_task(loader: Callable, *args):
    # OpenMP's limit is thread-local on LibRaw builds. Set and restore it in
    # the actual decoding thread, rather than only on the scheduling thread.
    with threadpool_limits(limits=1, user_api="openmp"):
        return loader(*args)


def screening_memory_budgets(
    *, available_memory: int | None = None, total_memory: int | None = None,
) -> tuple[int, int]:
    """Use the largest safe preview cache supported by the current machine."""
    memory = psutil.virtual_memory()
    available = int(
        available_memory if available_memory is not None else memory.available
    )
    total = int(total_memory if total_memory is not None else memory.total)
    available = max(0, min(available, total))

    # Preserve enough RAM for the OS, Tk rendering and transient LibRaw/OpenCV
    # arrays, then devote most of the remaining headroom to reusable previews.
    # The total-memory cap prevents a temporarily idle machine from letting one
    # workspace monopolize RAM; the available-memory term adapts to other apps.
    system_reserve = max(2 << 30, int(total * 0.18))
    cache_headroom = max(0, available - system_reserve)
    full_ceiling = min(16 << 30, int(total * 0.50))
    full = int(np.clip(cache_headroom * 0.72, 384 << 20, full_ceiling))
    proxy = int(np.clip(available * 0.04, 64 << 20, 512 << 20))
    return proxy, full


def screening_worker_counts(
    frame_count: int,
    *,
    logical_cpus: int | None = None,
    physical_cpus: int | None = None,
    available_memory: int | None = None,
) -> tuple[int, int]:
    """Choose frame/decode concurrency without nested OpenCV oversubscription."""
    logical = max(1, int(logical_cpus or os.cpu_count() or 4))
    physical = max(
        1, int(physical_cpus or psutil.cpu_count(logical=False) or max(1, logical // 2))
    )
    available = int(
        available_memory
        if available_memory is not None
        else psutil.virtual_memory().available
    )
    # A frame analysis temporarily owns several float/gray/registered arrays.
    # Budget roughly 512 MiB per concurrent frame and leave about one quarter
    # of the physical cores to Tk, the OS and other workspaces.  This arithmetic
    # is deliberately platform-neutral: psutil supplies the same measurements
    # on Windows, macOS and Linux, with the logical-core fallback covering
    # platforms that do not expose physical topology.
    memory_cap = max(1, available // (512 << 20))
    cpu_cap = max(1, min(logical - 1, int(physical * 0.75)))
    analysis = min(max(1, int(frame_count)), 16, memory_cap, cpu_cap)
    # LibRaw decoding is memory- and I/O-heavy. Keep it independent from the
    # larger OpenCV analysis pool so extra analysis concurrency cannot create
    # a burst of ten simultaneous full RAW demosaics.
    decode = min(4, max(1, analysis // 3))
    return analysis, decode


def trim_array_cache(cache: OrderedDict[str, np.ndarray], budget: int) -> int:
    total = sum(int(image.nbytes) for image in cache.values())
    while total > budget and len(cache) > 1:
        _path, removed = cache.popitem(last=False)
        total -= int(removed.nbytes)
    return total


def preview_window(paths: list[str], current: str, radius: int = 2) -> list[str]:
    """Current-first window with most capacity assigned to later list items."""
    try:
        center = paths.index(current)
    except ValueError:
        return [current] if current else []
    radius = max(0, int(radius))
    target = min(len(paths), 1 + radius * 2)
    if target <= 1:
        return [current]

    # Sequential review overwhelmingly moves to the following photo. Keep
    # roughly one quarter of the nominal backward radius for quick reversal,
    # and spend the rest on a contiguous forward runway. Near either boundary,
    # transfer unused capacity to the side that still has photos.
    backward = min(center, max(1, radius // 4))
    forward = min(len(paths) - center - 1, target - 1 - backward)
    remaining = target - 1 - forward - backward
    if remaining:
        extra_backward = min(center - backward, remaining)
        backward += extra_backward
        remaining -= extra_backward
    if remaining:
        forward += min(len(paths) - center - 1 - forward, remaining)

    return (
        [current]
        + paths[center + 1:center + 1 + forward]
        + list(reversed(paths[center - backward:center]))
    )


@dataclass
class ScreeningCandidate:
    start: tuple[int, int]
    end: tuple[int, int]
    score: int
    legacy_score: float = 0.0
    # Candidate-level feedback is deliberately separate from the image-level
    # keep/export decision. Only these explicit labels may train the AI.
    label: str = ""
    manual: bool = False
    features: list[float] = field(default_factory=list)
    # Optional winning model-evidence geometry; display/export remains the full
    # physical trajectory. Legacy candidates use their ordinary start/end.
    classification_start: tuple[int, int] | None = None
    classification_end: tuple[int, int] | None = None
    # Model evidence is distinct from a user's explicit feedback label.
    model_label: str = ""
    model_confidence: float = 0.0


@dataclass
class ScreeningResult:
    path: str
    candidates: list[ScreeningCandidate]
    score: int
    plane_count: int = 0
    temporal_hits: int = 0
    note: str = ""
    analysis_width: int = 0
    analysis_height: int = 0
    sequence_index: int = -1


def pretrained_screening_candidates(current, reference, trails) -> list[ScreeningCandidate]:
    """Keep model scores and provenance; legacy features serve explicit feedback only."""
    maps = prepare_ml_maps(current, reference) if trails else None
    candidates = []
    for start, end, score in trails:
        evidence = trails.evidence[(start, end)]
        features = candidate_feature_vector(maps, start, end, score)
        candidates.append(ScreeningCandidate(
            start, end, score, legacy_score=float(score), features=features.tolist(),
            model_label=evidence.label, model_confidence=evidence.confidence,
        ))
    return candidates


@dataclass(frozen=True)
class ScreeningSource:
    """One physical capture with its canonical original and fast analysis proxy."""

    path: Path
    proxy_path: Path


def merge_screening_user_reviews(
    results: list[ScreeningResult], previous: list[ScreeningResult],
    decisions: dict[str, str], decision_sources: dict[str, str], source: Path,
    unreadable_paths: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """Carry explicit reviews into fresh results, never old automatic proposals."""
    def key(path) -> str:
        return os.path.normcase(os.path.abspath(path))
    source_key = key(source)
    old_by_path = {key(item.path): item for item in previous
                   if key(Path(item.path).parent) == source_key}
    decision_by_path = {key(path): (value, decision_sources.get(path, "manual"))
                        for path, value in decisions.items()}
    result_paths = {key(result.path) for result in results}
    for path in unreadable_paths:
        old = old_by_path.get(key(path))
        if old is None or key(path) in result_paths:
            continue
        value, provenance = decision_by_path.get(key(path), (None, None))
        reviewed = [item for item in old.candidates if item.manual or item.label in {"meteor", "not_meteor"}]
        if reviewed or provenance == "manual" and value in {"accept", "reject"}:
            results.append(ScreeningResult(
                old.path, [], 0, note="读取失败；保留人工判断，待重新分析",
                analysis_width=old.analysis_width, analysis_height=old.analysis_height,
                sequence_index=old.sequence_index,
            ))
            result_paths.add(key(path))
    retained_decisions, retained_sources = {}, {}
    for result in results:
        path_key = key(result.path)
        old = old_by_path.get(path_key)
        if old is None:
            continue
        scale_x = max(1, result.analysis_width) / max(1, old.analysis_width) if (
            result.analysis_width and old.analysis_width) else 1.0
        scale_y = max(1, result.analysis_height) / max(1, old.analysis_height) if (
            result.analysis_height and old.analysis_height) else 1.0
        tolerance = max(1.5, min(4.0, max(result.analysis_width, result.analysis_height, 700) / 1400 * 3))
        claimed = set()
        for reviewed in old.candidates:
            if not reviewed.manual and reviewed.label not in {"meteor", "not_meteor"}:
                continue
            restored = screening_candidate_from_json(asdict(reviewed))
            def scaled(point):
                return (round(point[0] * scale_x), round(point[1] * scale_y))
            restored.start, restored.end = scaled(restored.start), scaled(restored.end)
            if restored.classification_start is not None and restored.classification_end is not None:
                restored.classification_start = scaled(restored.classification_start)
                restored.classification_end = scaled(restored.classification_end)
            # Tight endpoint agreement, including reversed lines, avoids moving
            # a negative label to a nearby, unrelated real meteor.
            start, end = np.asarray(restored.start), np.asarray(restored.end)
            matches = []
            for index, candidate in enumerate(result.candidates):
                if index in claimed:
                    continue
                a, b = np.asarray(candidate.start), np.asarray(candidate.end)
                distance = min(max(np.linalg.norm(start - a), np.linalg.norm(end - b)),
                               max(np.linalg.norm(start - b), np.linalg.norm(end - a)))
                if distance <= tolerance:
                    matches.append((distance, index))
            if matches:
                _distance, index = min(matches)
                candidate = result.candidates[index]
                candidate.label = restored.label
                if restored.manual:
                    if candidate.start != restored.start or candidate.end != restored.end:
                        # Auto features/core describe its original endpoints.
                        # Explicit learning must remeasure the retained drawing.
                        candidate.features = []
                        candidate.classification_start = candidate.classification_end = None
                    candidate.start, candidate.end = restored.start, restored.end
                    candidate.manual = True
                claimed.add(index)
            else:
                result.candidates.append(restored)
                claimed.add(len(result.candidates) - 1)
        value, provenance = decision_by_path.get(path_key, (None, None))
        if provenance == "manual" and value in {"accept", "reject"}:
            retained_decisions[result.path], retained_sources[result.path] = value, "manual"
        else:
            labels = [candidate.label for candidate in result.candidates]
            if "meteor" in labels:
                retained_decisions[result.path], retained_sources[result.path] = "accept", "candidate"
            elif labels and all(label == "not_meteor" for label in labels):
                retained_decisions[result.path], retained_sources[result.path] = "reject", "candidate"
    return retained_decisions, retained_sources


def discover_screening_sources(folder: Path) -> list[ScreeningSource]:
    """Collapse same-stem RAW/JPG pairs while preserving the original RAW path."""
    groups: dict[str, list[Path]] = {}
    for path in folder.iterdir():
        # macOS AppleDouble sidecars such as ``._DSC0001.ARW`` only contain
        # Finder metadata. Their borrowed extension made LibRaw try (and fail)
        # to decode one bogus RAW for every real photo on copied drives.
        if (
            path.is_file()
            and not path.name.startswith("._")
            and path.suffix.lower() in IMAGE_SUFFIXES
        ):
            groups.setdefault(path.stem.casefold(), []).append(path)
    priority = {
        ".arw": 0, ".nef": 1, ".nrw": 2, ".cr3": 3, ".cr2": 4, ".crw": 5,
        ".tif": 10, ".tiff": 11, ".jpg": 20, ".jpeg": 21, ".png": 22,
    }
    sources = []
    for paths in groups.values():
        canonical = min(paths, key=lambda item: (priority.get(item.suffix.lower(), 99), item.name.casefold()))
        jpeg = next(
            (item for item in paths if item.suffix.lower() in {".jpg", ".jpeg"}),
            None,
        )
        sources.append(ScreeningSource(canonical, jpeg or canonical))
    return sources


def _normalize_image(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim == 3 and array.shape[0] in (3, 4) and array.shape[-1] not in (3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"不支持的图片形状：{array.shape}")
    return array[..., :3]


def read_screening_image(path: Path, max_dimension: int | None = None) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in RAW_SUFFIXES:
        # Decode only into memory for analysis/preview. The source RAW is never
        # rewritten; selected files are later copied byte-for-byte.
        with rawpy.imread(str(path)) as raw:
            full_resolution = max_dimension is None
            array = raw.postprocess(
                half_size=not full_resolution,
                demosaic_algorithm=(
                    rawpy.DemosaicAlgorithm.AHD if full_resolution
                    else rawpy.DemosaicAlgorithm.LINEAR
                ),
                use_camera_wb=True,
                use_auto_wb=False,
                no_auto_bright=False,
                output_bps=8,
            )
    elif suffix in {".tif", ".tiff"}:
        array = tifffile.imread(path)
    else:
        with Image.open(path) as image:
            # JPEG decoders can create a reduced image directly instead of
            # allocating and decoding every full-resolution pixel first.
            if max_dimension and suffix in {".jpg", ".jpeg"}:
                image.draft("RGB", (max_dimension, max_dimension))
            array = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    array = _normalize_image(np.asarray(array))
    if array.dtype == np.uint8:
        return array
    values = array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer):
        maximum = float(np.iinfo(array.dtype).max)
        values *= 255.0 / max(1.0, maximum)
    else:
        finite = values[np.isfinite(values)]
        high = float(np.percentile(finite, 99.9)) if finite.size else 1.0
        if high <= 1.5:
            values *= 255.0
        else:
            values *= 255.0 / max(1.0, high)
    return np.nan_to_num(values).clip(0, 255).astype(np.uint8)


def screening_preview(path: Path, max_dimension: int = 1400) -> np.ndarray:
    rgb = read_screening_image(path, max_dimension)
    height, width = rgb.shape[:2]
    scale = min(1.0, max_dimension / max(1, width, height))
    if scale < 1.0:
        rgb = cv2.resize(
            rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def screening_fast_preview(
    path: Path, max_dimension: int = 1400, fallback_path: Path | None = None,
) -> np.ndarray:
    """Decode a screening proxy without demosaicing the complete RAW frame."""
    if path.suffix.lower() not in RAW_SUFFIXES:
        return screening_preview(path, max_dimension)
    try:
        with rawpy.imread(str(path)) as raw:
            flip = int(raw.sizes.flip)
            thumbnail = raw.extract_thumb()
        if thumbnail.format == rawpy.ThumbFormat.JPEG:
            encoded = np.frombuffer(thumbnail.data, dtype=np.uint8)
            bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("RAW 内嵌 JPEG 预览无法解码")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            rgb = _normalize_image(np.asarray(thumbnail.data))
            if rgb.dtype != np.uint8:
                rgb = _normalize_image(rgb).clip(0, 255).astype(np.uint8)
        if flip == 3:
            rgb = cv2.rotate(rgb, cv2.ROTATE_180)
        elif flip == 5:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
        elif flip == 6:
            rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
        height, width = rgb.shape[:2]
        scale = min(1.0, max_dimension / max(1, width, height))
        if scale < 1.0:
            rgb = cv2.resize(
                rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        return np.ascontiguousarray(rgb)
    except Exception:
        # Some cameras omit the embedded preview. A camera-generated same-stem
        # JPEG is the next-cheapest faithful proxy; only then demosaic RAW.
        if fallback_path is not None and fallback_path != path:
            return screening_preview(fallback_path, max_dimension)
        return screening_preview(path, max_dimension)


def match_screening_display_tone(rgb: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match RAW display tone to the first camera preview, before 8-bit output.

    Centered samples at first-preview resolution fit a monotone channel curve.
    Zero and sensor white stay fixed; bright-tail anchors retain small stars
    and thin trails that a much smaller fitting sample would average away.
    Image contents and analysis arrays remain untouched.
    """
    def sample(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        scale = min(1.0, 1400 / max(height, width))
        return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA) if scale < 1 else image

    # RAW/JPEG often differ by a small camera border. Center-crop only the
    # fitting samples to a common aspect; never crop the displayed full frame.
    source_sample, target_sample = sample(rgb), sample(reference)
    aspect = min(source_sample.shape[1] / source_sample.shape[0],
                 target_sample.shape[1] / target_sample.shape[0])
    def center_crop(image: np.ndarray) -> np.ndarray:
        width = max(1, min(image.shape[1], round(image.shape[0] * aspect)))
        left = (image.shape[1] - width) // 2
        return image[:, left:left + width]
    source_sample, target_sample = center_crop(source_sample), center_crop(target_sample)
    maximum = int(np.iinfo(rgb.dtype).max)
    levels = np.arange(maximum + 1, dtype=np.float64)
    percentiles = [0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98,
                   99, 99.5, 99.8, 99.9, 99.95, 99.99, 99.995]
    output = np.empty(rgb.shape, dtype=np.uint8)
    for channel in range(3):
        source_points = np.percentile(source_sample[..., channel], percentiles)
        target_points = np.percentile(target_sample[..., channel], percentiles)
        # Repeated black levels are common in night images. One anchor per
        # source level avoids ambiguous interpolation and preserves true black.
        valid = (source_points > 0) & (source_points < maximum)
        points, first = np.unique(source_points[valid], return_index=True)
        values = target_points[valid][first]
        lut = np.rint(np.interp(levels, np.r_[0, points, maximum],
                                np.r_[0, values, 255])).clip(0, 255).astype(np.uint8)
        output[..., channel] = lut[rgb[..., channel]]
    return output


def read_screening_display_image(path: Path, reference: np.ndarray | None = None) -> np.ndarray:
    """Full display pixels; detection keeps read_screening_image's policy."""
    if path.suffix.lower() not in RAW_SUFFIXES:
        return read_screening_image(path, None)
    if reference is None:
        reference = screening_fast_preview(path)
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            half_size=False, demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            use_camera_wb=True, use_auto_wb=False, no_auto_bright=True,
            output_bps=16,
        )
    return match_screening_display_tone(_normalize_image(np.asarray(rgb)), reference)


def capture_sort_key(path: Path) -> tuple[str, str]:
    """Prefer EXIF capture time and fall back to the stable filename order."""
    captured = ""
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            captured = str(exif.get(36867) or exif.get(306) or "")
    except Exception:
        pass
    if not captured and path.suffix.lower() in {".tif", ".tiff"}:
        try:
            with tifffile.TiffFile(path) as tif:
                tags = tif.pages[0].tags
                captured = str(tags[306].value) if 306 in tags else ""
                nested = tags.get("ExifTag")
                if nested is not None and isinstance(nested.value, dict):
                    captured = str(nested.value.get("DateTimeOriginal") or captured)
        except Exception:
            pass
    return captured or "9999", path.name.casefold()


def screening_feedback_file_path() -> Path:
    # The screening and compositing workspaces intentionally share one model
    # data directory, so explicit screening labels can improve the same AI.
    from meteor_composer import user_model_file_path
    return user_model_file_path().parent / "screening_candidate_feedback.json"


def screening_diagnostics_file_path() -> Path:
    """Developer-readable false-positive/false-negative case history."""
    return screening_feedback_file_path().with_name("screening_diagnostic_cases.json")


def save_screening_diagnostic_event(record: dict, path: Path | None = None) -> Path:
    """Append one reviewed failure case without touching any source image."""
    destination = path or screening_diagnostics_file_path()
    records: list[dict] = []
    try:
        if destination.is_file():
            payload = json.loads(destination.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                records = [item for item in payload if isinstance(item, dict)]
    except (OSError, ValueError, TypeError):
        records = []
    records.append(record)
    records = records[-10000:]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".writing.json")
    temporary.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination


def confirmed_track_item(
    source_path: Path, exported_name: str, result_data: dict,
    preview_size: tuple[int, int] | None = None,
) -> dict | None:
    """Build a normalized, cross-workspace track record for one photograph."""
    confirmed = [
        candidate for candidate in result_data.get("candidates", [])
        if candidate.get("label") == "meteor"
    ]
    if not confirmed:
        return None
    width = int(result_data.get("analysis_width", 0))
    height = int(result_data.get("analysis_height", 0))
    if (width <= 1 or height <= 1) and preview_size is not None:
        width, height = map(int, preview_size)
    if width <= 1 or height <= 1:
        return None
    tracks = []
    for candidate in confirmed:
        start = [int(value) for value in candidate["start"]]
        end = [int(value) for value in candidate["end"]]
        tracks.append({
            "start": start,
            "end": end,
            "start_normalized": [start[0] / (width - 1), start[1] / (height - 1)],
            "end_normalized": [end[0] / (width - 1), end[1] / (height - 1)],
            "score": int(candidate.get("score", 100)),
            "manual": bool(candidate.get("manual", False)),
            "locked": True,
        })
    return {
        "source_path": str(source_path),
        "source_name": source_path.name,
        "exported_name": exported_name,
        "analysis_size": {"width": width, "height": height},
        "tracks": tracks,
    }


def screening_autosave_file_path() -> Path:
    from meteor_composer import autosave_file_path
    return autosave_file_path().parent / "screening_autosave.json"


def screening_analysis_checkpoint_file_path() -> Path:
    """Persistent in-progress batch state, separate from reviewed UI state."""
    return screening_autosave_file_path().with_name("screening_analysis_checkpoint.json")


def screening_sequence_signature(sources: list[ScreeningSource]) -> str:
    """Fingerprint ordered inputs without reading or modifying image contents."""
    digest = hashlib.sha256()
    for source in sources:
        for role, path in (("source", source.path), ("proxy", source.proxy_path)):
            if role == "proxy" and path == source.path:
                continue
            try:
                stat = path.stat()
                metadata = f"{stat.st_size}:{stat.st_mtime_ns}"
            except OSError:
                metadata = "missing"
            normalized = os.path.normcase(os.path.abspath(path))
            digest.update(f"{role}\0{normalized}\0{metadata}\n".encode("utf-8"))
    return digest.hexdigest()


def screening_candidate_from_json(payload: dict) -> ScreeningCandidate:
    return ScreeningCandidate(
        tuple(int(value) for value in payload["start"]),
        tuple(int(value) for value in payload["end"]),
        int(payload.get("score", 0)),
        legacy_score=float(payload.get("legacy_score", 0.0)),
        label=str(payload.get("label", "")),
        manual=bool(payload.get("manual", False)),
        features=[float(value) for value in payload.get("features", [])],
        classification_start=(tuple(int(v) for v in payload["classification_start"])
                              if payload.get("classification_start") is not None else None),
        classification_end=(tuple(int(v) for v in payload["classification_end"])
                            if payload.get("classification_end") is not None else None),
        model_label=str(payload.get("model_label", "")),
        model_confidence=float(payload.get("model_confidence", 0.0)),
    )


def screening_result_from_json(payload: dict) -> ScreeningResult:
    candidates = [
        screening_candidate_from_json(item) for item in payload.get("candidates", [])
    ]
    result = ScreeningResult(
        str(payload.get("path", "")), candidates, int(payload.get("score", 0)),
        plane_count=int(payload.get("plane_count", 0)),
        temporal_hits=int(payload.get("temporal_hits", 0)),
        note=str(payload.get("note", "")),
        analysis_width=int(payload.get("analysis_width", 0)),
        analysis_height=int(payload.get("analysis_height", 0)),
        sequence_index=int(payload.get("sequence_index", -1)),
    )
    suppressed = suppress_dense_temporal_clutter(result)
    if suppressed:
        result.note = f"连续多帧云层/结构已抑制 {suppressed} 条候选"
    return result


def load_screening_checkpoint(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if payload.get("format") == "meteor-screening-checkpoint-v1" else None
    except (OSError, ValueError, TypeError):
        return None


def write_screening_checkpoint(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing.json")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_screening_feedback(records: list[dict]) -> Path | None:
    if not records:
        return None
    path = screening_feedback_file_path()
    existing: dict[str, dict] = {}
    try:
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            existing = {str(item["id"]): item for item in payload if isinstance(item, dict) and "id" in item}
    except (OSError, ValueError, TypeError):
        existing = {}
    for record in records:
        existing[str(record["id"])] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing.json")
    temporary.write_text(
        json.dumps(list(existing.values()), ensure_ascii=False, indent=2), encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


def estimate_neighbor_transform(neighbor: np.ndarray, current: np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate a conservative temporary neighbor-to-current similarity transform."""
    if neighbor.shape != current.shape:
        raise ValueError("相邻照片尺寸不一致")
    first = cv2.cvtColor(neighbor, cv2.COLOR_RGB2GRAY)
    second = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    identity = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)

    # A small phase-correlation pass is much cheaper than SIFT. Tripod
    # sequences normally have strong correlation and sub-pixel movement, so
    # avoid extracting thousands of features when registration would later be
    # discarded anyway. Low-confidence or moving frames still use full SIFT.
    quick_scale = min(1.0, 480.0 / max(first.shape))
    quick_size = (max(32, round(first.shape[1] * quick_scale)), max(32, round(first.shape[0] * quick_scale)))
    quick_first = cv2.resize(first, quick_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    quick_second = cv2.resize(second, quick_size, interpolation=cv2.INTER_AREA).astype(np.float32)
    quick_first -= cv2.GaussianBlur(quick_first, (0, 0), 3.0)
    quick_second -= cv2.GaussianBlur(quick_second, (0, 0), 3.0)
    quick_shift, quick_response = cv2.phaseCorrelate(quick_first, quick_second)
    quick_displacement = float(np.hypot(*quick_shift) / max(quick_scale, 1e-6))
    if quick_response >= 0.55 and quick_displacement < 0.8:
        return identity, quick_displacement

    # High-pass images emphasize stars and suppress broad exposure/cloud changes.
    first_hp = cv2.subtract(first, cv2.GaussianBlur(first, (0, 0), 5.0))
    second_hp = cv2.subtract(second, cv2.GaussianBlur(second, (0, 0), 5.0))
    detector = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.015, edgeThreshold=8)
    kp1, des1 = detector.detectAndCompute(first_hp, None)
    kp2, des2 = detector.detectAndCompute(second_hp, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return identity, 0.0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [first_match for first_match, second_match in matches if first_match.distance < 0.72 * second_match.distance]
    if len(good) < 8:
        return identity, 0.0
    source = np.asarray([kp1[item.queryIdx].pt for item in good], np.float32)
    target = np.asarray([kp2[item.trainIdx].pt for item in good], np.float32)
    matrix, inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5,
        maxIters=5000, confidence=0.995, refineIters=20,
    )
    if matrix is None or inliers is None or int(inliers.sum()) < 7:
        return identity, 0.0
    a, b = float(matrix[0, 0]), float(matrix[0, 1])
    scale = float(np.hypot(a, b))
    angle = float(np.degrees(np.arctan2(b, a)))
    height, width = current.shape[:2]
    shift = float(np.hypot(matrix[0, 2], matrix[1, 2]))
    if not 0.975 <= scale <= 1.025 or abs(angle) > 2.5 or shift > max(width, height) * 0.08:
        return identity, 0.0
    projected = cv2.transform(source[:, None, :], matrix)[:, 0, :]
    displacement = float(np.median(np.linalg.norm(projected - source, axis=1)))
    if displacement < 1.2:
        return identity, displacement
    return matrix.astype(np.float32), displacement


def temporal_reference(current: np.ndarray, neighbors: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Create a meteor-free reference from registered neighboring photographs."""
    if not neighbors:
        raise ValueError("至少需要一张相邻照片")
    height, width = current.shape[:2]
    registered = []
    displacements = []
    for neighbor in neighbors:
        if neighbor.shape != current.shape:
            continue
        matrix, displacement = estimate_neighbor_transform(neighbor, current)
        aligned = cv2.warpAffine(
            neighbor, matrix, (width, height), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT101,
        )
        registered.append(aligned)
        displacements.append(displacement)
    if not registered:
        raise ValueError("没有尺寸一致的相邻照片")
    reference = np.median(np.stack(registered, axis=0), axis=0)
    return np.clip(reference, 0, 255).astype(np.uint8), float(np.median(displacements))


def _refine_foreground_sky_mask(
    current: np.ndarray, reference: np.ndarray, mask: np.ndarray,
) -> np.ndarray:
    """Refine a coarse horizon and exclude current foreground-connected lights.

    Shared current/reference silhouette evidence sharpens the coarse cells;
    current-only clouds cannot create a new horizon. A current light-painting
    path connected into excluded terrain is foreground even above that horizon.
    """
    if not np.any(mask):
        return mask
    height, width = mask.shape
    scale = max(1.0, max(mask.shape)/1400.0)
    gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    has_sky = np.any(mask > 0, axis=0)
    boundary = np.where(has_sky, height-np.argmax((mask > 0)[::-1], axis=0), 0).astype(float)
    smooth = cv2.GaussianBlur(gray, (0, 0), 3*scale)
    reference_smooth = cv2.GaussianBlur(reference_gray, (0, 0), 3*scale)
    span = max(1, round(6*scale))
    drop = np.zeros_like(gray)
    reference_drop = np.zeros_like(gray)
    drop[span:-span] = smooth[:-2*span]-smooth[2*span:]
    reference_drop[span:-span] = reference_smooth[:-2*span]-reference_smooth[2*span:]
    strength = np.minimum(
        drop/np.maximum(4.0, smooth*.12),
        reference_drop/np.maximum(4.0, reference_smooth*.12),
    )
    ys = np.arange(height)[:, None]
    eligible = ((ys >= boundary[None, :]-height/18.0)
                & (ys <= boundary[None, :]+3*scale) & (strength >= 1.0))
    scores = np.where(eligible, strength, 0)
    found = np.max(scores, axis=0) > 0
    measured = np.argmax(scores, axis=0)-span
    refined = np.where(found, np.minimum(boundary, measured), boundary).astype(np.float32)
    refined = cv2.medianBlur(refined[None, :], 5)[0]
    result = mask.copy()
    result[ys >= refined[None, :]] = 0

    highpass = gray-cv2.GaussianBlur(gray, (0, 0), 2.2*scale)
    values = highpass[result > 0]
    if not values.size:
        return result
    median = float(np.median(values))
    mad = float(np.median(np.abs(values-median)))
    threshold = max(8.0, median+4*1.4826*max(.7, mad))
    lights = ((highpass > threshold)
              & (gray > cv2.GaussianBlur(gray, (0, 0), 8*scale)+threshold)).astype(np.uint8)
    close_size = 2*max(1, round(scale))+1
    lights = cv2.morphologyEx(lights, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8))
    count, labels, stats, _centers = cv2.connectedComponentsWithStats(lights)
    touching = np.unique(labels[(result == 0) & (lights > 0)])
    sky_labels = np.unique(labels[(result > 0) & (lights > 0)])
    anchored = np.intersect1d(touching, sky_labels)
    anchored = anchored[(anchored > 0) & (stats[anchored, cv2.CC_STAT_AREA] >= 16*scale*scale)]
    # Merely touching an uncertain coarse boundary is insufficient. Require
    # multiple luminous pixels at least half a coarse cell inside foreground.
    ground = ys >= refined[None, :]
    foreground_distance = cv2.distanceTransform(ground.astype(np.uint8), cv2.DIST_L2, 5)
    deep = (lights > 0) & ground & (foreground_distance >= max(6*scale, height/36.0))
    deep_counts = np.bincount(labels[deep], minlength=count)
    # At high star density the small closing kernel can link thousands of sky
    # points into one network that barely brushes the excluded ground. That is
    # not a foreground light path; cutting every occupied column would erase
    # nearly the whole sky. Require meaningful support deep in foreground.
    anchored = anchored[
        (deep_counts[anchored] >= 8*scale*scale)
        & (deep_counts[anchored] >= .06 * stats[anchored, cv2.CC_STAT_AREA])
    ]
    selected = np.zeros(count, np.uint8)
    selected[anchored] = 255
    rejected = selected[labels]
    pad_size = 2*max(1, round(2*scale))+1
    rejected = cv2.dilate(rejected, np.ones((pad_size, pad_size), np.uint8))
    occupied_columns = np.any(rejected > 0, axis=0)
    object_top = np.argmax(rejected > 0, axis=0)
    result[(ys >= object_top[None, :]) & occupied_columns[None, :]] = 0
    return result


def estimate_star_sky_mask(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Estimate the star-bearing sky above a possibly uneven foreground."""
    if current.shape[:2] != reference.shape[:2]:
        raise ValueError("当前照片与相邻参考图尺寸不一致")
    from pretrained_detection import sky_mask
    pretrained = sky_mask(current)
    if pretrained is not None:
        return pretrained
    gray_reference = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # The temporal reference excludes the current frame and is therefore
    # already meteor-free. Deriving the horizon from it also averages moving
    # cloud detail. Taking min(current, reference) made detailed RAW clouds in
    # DSC06006 look like bottom-connected terrain (22% sky), while the same
    # neighbor median alone gives a stable geometric sky around 87%.
    gray = gray_reference
    height, width = gray.shape

    # In projected frames the upper image rows may be entirely black padding.
    # Look for compact stars in the upper portion of actual image content,
    # per column, so that padding cannot make a star field look starless.
    def upper_content_band(image: np.ndarray) -> np.ndarray:
        valid = np.max(image, axis=2) > 1
        present = np.any(valid, axis=0)
        first = np.argmax(valid, axis=0)
        ys = np.arange(height)[:, None]
        return (valid & present[None, :]
                & (ys >= first[None, :] + 5)
                & (ys < first[None, :] + np.maximum(30, ((height - first) * .35).astype(np.int32))[None, :]))

    def has_compact_stars(image: np.ndarray, image_gray: np.ndarray) -> bool:
        band = upper_content_band(image)
        blurred = cv2.GaussianBlur(image_gray, (0, 0), 2.2)
        peaks = image_gray - blurred
        maxima = image_gray >= cv2.dilate(image_gray, np.ones((5, 5), np.uint8))
        count = int(np.count_nonzero(band & maxima & (peaks > 15)))
        return count >= max(8, int(np.count_nonzero(band) * .00008))

    # Daylight/twilight frames have no usable star-density evidence. A strongly
    # blue upper sky provides independent geometry; textured green/brown terrain
    # must not become sky merely because its highlights resemble star seeds.
    rgb = reference.astype(np.float32)
    blue_excess = (rgb[..., 2] - np.maximum(rgb[..., 0], rgb[..., 1])) / np.maximum(20.0, np.mean(rgb, axis=2))
    upper = blue_excess[:max(1, height // 4)]
    top_gray = gray[:max(1, height // 4)]
    has_stars = has_compact_stars(reference, gray_reference)
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
    current_top = current_gray[:max(1, height//4)]
    current_has_stars = has_compact_stars(current, current_gray)
    current_rgb = current[:max(1, height//4)].astype(np.float32)
    current_blue = ((current_rgb[..., 2]-np.maximum(current_rgb[..., 0], current_rgb[..., 1]))
                    / np.maximum(20.0, np.mean(current_rgb, axis=2)))
    if not has_stars and not current_has_stars:
        # A differently exposed/unregistered neighbor must not override clear
        # daylight in the actual photograph. Gray/white dawn is not always blue.
        blue_day = float(np.median(current_blue)) > .10 and float(np.median(current_top)) > 80
        bright_neutral_day = (float(np.median(current_top)) > 160
                              and float(np.percentile(current_top, 10)) > 100
                              and float(np.median(top_gray)) > 100)
        if blue_day or bright_neutral_day:
            return np.zeros((height, width), np.uint8)
    if not has_stars and float(np.median(upper)) > 0.10 and float(np.median(top_gray)) > 45:
        # Bright smooth daytime sky has no star-bearing region to analyze.
        if float(np.median(top_gray)) > 80:
            return np.zeros((height, width), np.uint8)
        smooth_blue = cv2.GaussianBlur(blue_excess, (0, 0), max(2.0, width / 350.0))
        possible_sky = (smooth_blue > max(0.035, float(np.median(upper)) * 0.15)).astype(np.uint8)
        count, labels = cv2.connectedComponents(possible_sky)
        top_labels = np.unique(labels[:max(1, height // 30)])
        top_labels = top_labels[top_labels > 0]
        if top_labels.size:
            mask = np.isin(labels, top_labels).astype(np.uint8) * 255
            return _refine_foreground_sky_mask(current, reference, cv2.erode(mask, np.ones((7, 7), np.uint8)))

    background = cv2.GaussianBlur(gray, (0, 0), 2.2)
    peaks = gray - background
    median = float(np.median(peaks))
    mad = float(np.median(np.abs(peaks - median)))
    threshold = max(median + 3.2 * max(0.7, mad), float(np.percentile(peaks, 96.5)))
    local_maximum = gray >= cv2.dilate(gray, np.ones((5, 5), np.uint8))
    star_seeds = local_maximum & (peaks >= threshold)

    rows, columns = 18, 28
    y_edges = np.linspace(0, height, rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, width, columns + 1, dtype=np.int32)
    ys, xs = np.nonzero(star_seeds)
    cell_y = np.clip(np.searchsorted(y_edges, ys, side="right") - 1, 0, rows - 1)
    cell_x = np.clip(np.searchsorted(x_edges, xs, side="right") - 1, 0, columns - 1)
    star_density = np.zeros((rows, columns), np.float32)
    np.add.at(star_density, (cell_y, cell_x), 1.0)
    star_density = cv2.GaussianBlur(star_density, (3, 3), 0.65)

    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    gradient_x = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    edges = cv2.Canny(gray_u8, 28, 75).astype(np.float32) / 255.0

    def cell_means(values: np.ndarray) -> np.ndarray:
        result = np.zeros((rows, columns), np.float32)
        for row in range(rows):
            for column in range(columns):
                block = values[y_edges[row]:y_edges[row + 1], x_edges[column]:x_edges[column + 1]]
                result[row, column] = float(np.mean(block)) if block.size else 0.0
        return result

    edge_density = cell_means(edges)
    texture = cell_means(gradient)
    luminance = cell_means(gray)

    # PTGui projections can have a curved black area above the actual sky.
    # Treating that padding as the first sky cells makes its hard lower edge
    # look like a horizon and excludes the star field beneath it. Locate the
    # first real image content in each coarse column before scoring a horizon.
    content = np.max(reference, axis=2) > 1
    content = cv2.morphologyEx(content.astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((5, 5), np.uint8)) > 0
    content_columns = np.any(content, axis=0)
    first_content = np.argmax(content, axis=0)
    sky_start_rows = np.zeros(columns, dtype=np.int32)
    for column in range(columns):
        lo, hi = x_edges[column], x_edges[column + 1]
        present = first_content[lo:hi][content_columns[lo:hi]]
        if present.size:
            first_y = float(np.median(present))
            # Skip the mixed cell along the projection edge itself.
            sky_start_rows[column] = max(0, int(np.searchsorted(y_edges, first_y, side="right")))

    def robust_unit(values: np.ndarray) -> np.ndarray:
        low, high = (float(value) for value in np.percentile(values, (15.0, 90.0)))
        return np.clip((values - low) / max(1e-5, high - low), 0.0, 1.0)

    # Illuminated grass and foliage also contain compact local maxima. Without
    # independent star evidence above the landscape, normalizing those bottom
    # peaks would make the brightest vegetation the strongest "sky" cells.
    # Keep the geometric sky search active, but do not invent stellar evidence.
    star_score = robust_unit(star_density) if has_stars else np.zeros_like(star_density)
    edge_score = robust_unit(edge_density)
    texture_score = robust_unit(texture)
    luminance_score = robust_unit(luminance)
    vertical_prior = np.linspace(0.20, -0.08, rows, dtype=np.float32)[:, None]
    sky_score = 1.45 * star_score - 0.90 * edge_score - 0.35 * texture_score + vertical_prior

    # Choose one smooth but non-flat horizon across the frame. This follows
    # mountains and roofs instead of assuming that the bottom N% is ground.
    data_cost = np.zeros((columns, rows + 1), np.float32)
    for column in range(columns):
        values = sky_score[:, column]
        sky_start = int(sky_start_rows[column])
        for boundary in range(max(2, sky_start + 2), rows + 1):
            sky_cost = -float(np.mean(values[sky_start:boundary]))
            ground_cost = float(np.mean(values[boundary:])) if boundary < rows else 0.10
            boundary_row = min(boundary, rows - 1)
            boundary_edge = float(max(
                edge_score[max(0, boundary_row - 1), column],
                edge_score[boundary_row, column],
            ))
            # A real foreground silhouette normally creates an abrupt cell-to-
            # cell luminance transition even when the ground is brighter than
            # the sky. Cloud texture alone has many edges but much smaller
            # coherent vertical jumps. This prevents a cloud top from becoming
            # the horizon in detailed RAW demosaics such as DSC06006.
            luminance_jump = abs(float(
                luminance_score[boundary_row, column]
                - luminance_score[max(0, boundary_row - 1), column]
            ))
            if not has_stars:
                # A cloudy sky falls to a dark mountain silhouette. The later
                # rise from dark ground into torch-lit plants is not a skyline.
                luminance_jump = max(0.0, float(
                    luminance_score[max(0, boundary_row - 1), column]
                    - luminance_score[boundary_row, column]
                ))
            data_cost[column, boundary] = (
                sky_cost + ground_cost
                - 0.42 * boundary_edge
                - 1.10 * luminance_jump
            )
        data_cost[column, :max(2, sky_start + 2)] = 50.0

    path_cost = np.full_like(data_cost, np.inf)
    previous = np.zeros_like(data_cost, dtype=np.int16)
    path_cost[0] = data_cost[0]
    heights = np.arange(rows + 1, dtype=np.float32)
    horizon_continuity = 0.055 if has_stars else 0.20
    for column in range(1, columns):
        for boundary in range(2, rows + 1):
            transitions = path_cost[column - 1] + horizon_continuity * np.abs(heights - boundary)
            best = int(np.argmin(transitions))
            path_cost[column, boundary] = data_cost[column, boundary] + transitions[best]
            previous[column, boundary] = best
    horizon = np.zeros(columns, dtype=np.int16)
    horizon[-1] = int(np.argmin(path_cost[-1]))
    for column in range(columns - 1, 0, -1):
        horizon[column - 1] = previous[column, horizon[column]]

    coarse_x = (x_edges[:-1] + x_edges[1:] - 1) * 0.5
    pixel_horizon = np.interp(np.arange(width), coarse_x, y_edges[np.clip(horizon, 0, rows)])
    # Keep the uncertain boundary cell out of the detection region. A meteor
    # crossing the horizon is ambiguous; admitting lamps, grass and buildings
    # creates far more false positives than this conservative half-cell inset.
    pixel_horizon -= max(3.0, height / rows * 0.65)
    mask = np.zeros((height, width), np.uint8)
    for x, bottom in enumerate(pixel_horizon):
        mask[:int(np.clip(round(bottom), 1, height)), x] = 255
    return _refine_foreground_sky_mask(current, reference, mask)


def _normal_samples(
    gray: np.ndarray, points: np.ndarray, normal: np.ndarray, offsets: np.ndarray,
) -> np.ndarray:
    xy = points[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    return cv2.remap(gray, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def screening_ridge_shape(
    gray: np.ndarray, start: tuple[int, int], end: tuple[int, int],
) -> dict[str, float | bool]:
    """Check the source's narrow luminous core, independently of AI confidence.

    A broad cloud ridge can be brighter than both sides, and a landscape step
    can have a large positive temporal residual. Neither proves a narrow trail.
    Subsegments with a real core protect the whole candidate including weak tails.
    """
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = max(1.0, float(np.linalg.norm(b - a)))
    normal = np.array([-(b-a)[1], (b-a)[0]]) / length
    scale = max(1.0, max(gray.shape) / 1400.0)
    offsets = np.arange(-16, 17, dtype=np.float32) * scale
    points = a + np.linspace(.1, .9, int(np.clip(length, 32, 256)))[:, None] * (b-a)
    cross = _normal_samples(gray, points, normal, offsets)

    def measure(values: np.ndarray) -> tuple[float, float, float, int]:
        inner = np.max(values[:, 13:20], axis=1)
        left = np.mean(values[:, :9], axis=1)
        right = np.mean(values[:, 24:], axis=1)
        near_left = np.mean(values[:, 10:13], axis=1)
        near_right = np.mean(values[:, 20:23], axis=1)
        broad = float(np.median(inner - np.maximum(left, right)))
        fine = float(np.median(inner - np.maximum(near_left, near_right)))
        step = float(np.median(np.abs(left-right)))
        local = values[:, 4:29]
        baseline = left[:, None] + np.linspace(0, 1, 25)[None, :] * (right-left)[:, None]
        profile = np.median(local-baseline, axis=0)
        peak = int(9 + np.argmax(profile[9:16]))
        half = max(0.0, float(profile[peak]) * .5)
        lo = hi = peak
        while lo > 0 and profile[lo-1] > half: lo -= 1
        while hi < 24 and profile[hi+1] > half: hi += 1
        return broad, fine, step, hi-lo+1

    broad, fine, step, width = measure(cross)
    blocks = np.array_split(cross, 5)
    narrow_blocks = 0
    for block in blocks:
        block_broad, block_fine, _step, block_width = measure(block)
        if block_width <= 6 and block_broad > 0 and block_fine > 0 and block_fine >= block_broad * .55:
            narrow_blocks += 1
    has_core = narrow_blocks >= 2
    diffuse = width >= 8 and fine < max(0.0, broad) * .55
    # A source boundary is monotone across the track, unlike a luminous ridge.
    # This also rejects dark rock edges with positive registration residuals.
    one_sided = step > max(4.0, max(0.0, fine) * 6.0) and broad <= max(0.0, step) * .08
    unsupported = fine <= 0 and broad <= 0
    return {"reject": one_sided or unsupported or (not has_core and diffuse), "has_core": has_core,
            "broad": broad, "fine": fine, "step": step, "width": float(width),
            "background": float(np.median(np.mean(cross[:, :9], axis=1)*.5
                                           + np.mean(cross[:, 24:], axis=1)*.5))}


def _extend_source_ridge(
    gray: np.ndarray, sky: np.ndarray, start: tuple[int, int], end: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Follow only a bounded, coherent source ridge; isolated stars cannot extend it."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = max(1.0, float(np.linalg.norm(b-a)))
    direction = (b-a) / length
    normal = np.array([-direction[1], direction[0]])
    extension = min(240, max(48, round(length * 4)))
    ts = np.arange(-extension, length+extension+1, dtype=np.float32)
    offsets = np.arange(-20, 21, dtype=np.float32)
    cross = _normal_samples(gray, a + ts[:, None] * direction, normal, offsets)
    fine = np.zeros_like(cross)
    for k in range(6, 35):
        fine[:, k] = cross[:, k] - .25 * (cross[:, k-6] + cross[:, k-4] + cross[:, k+4] + cross[:, k+6])
    smooth = np.stack([np.median(fine[max(0, i-5):i+6], axis=0) for i in range(len(ts))])
    core_columns = np.arange(14, 27)
    best = core_columns[np.argmax(smooth[:, core_columns], axis=1)]
    peak = smooth[np.arange(len(ts)), best]
    controls = smooth[:, [7, 10, 30, 33]]
    median = float(np.median(controls))
    noise = max(.05, float(1.4826 * np.median(np.abs(controls-median))))
    core = (ts >= 0) & (ts <= length)
    core_signal = float(np.percentile(peak[core], 25))
    fit_window = min(120.0, length * 2.5)
    strong = ((peak > max(median+3*noise, core_signal*.30))
              & (ts > -fit_window) & (ts < length+fit_window))
    if np.count_nonzero(strong) < 12:
        return start, end
    support = a + ts[strong, None] * direction + offsets[best[strong], None] * normal
    fit = cv2.fitLine(support.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    fitted_direction = fit[:2].astype(float)
    fitted_direction *= np.sign(float(fitted_direction @ direction))
    if float(fitted_direction @ direction) < np.cos(np.deg2rad(4)):
        return start, end
    center = fit[2:].astype(float)
    fitted_normal = np.array([-fitted_direction[1], fitted_direction[0]])
    projected = np.array([(a-center) @ fitted_direction, (b-center) @ fitted_direction])
    along = np.arange(np.floor(projected.min())-extension,
                      np.ceil(projected.max())+extension+1, dtype=np.float32)
    points = center + along[:, None] * fitted_direction
    cross = _normal_samples(gray, points, fitted_normal, offsets)
    signal = cross[:, 20] - .25 * (cross[:, 14]+cross[:, 16]+cross[:, 24]+cross[:, 26])
    signal = np.asarray([np.median(signal[max(0, i-5):i+6]) for i in range(len(along))])
    threshold = max(noise*.65, core_signal*.10)
    x, y = np.rint(points).astype(int).T
    inside = (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
    in_sky = np.zeros(len(along), bool)
    in_sky[inside] = sky[y[inside], x[inside]] > 0
    active = (signal > threshold) & in_sky
    seed_indices = np.flatnonzero((along >= projected.min()) & (along <= projected.max()))
    if not seed_indices.size:
        return start, end
    lo, hi = int(seed_indices[0]), int(seed_indices[-1])
    for sign, initial in ((-1, lo), (1, hi)):
        last_supported, gap = initial, 0
        for index in range(initial+sign, -1 if sign < 0 else len(along), sign):
            if not in_sky[index]: break
            if active[index]:
                last_supported, gap = index, 0
            else:
                gap += 1
                if gap >= 8: break
        if sign < 0: lo = last_supported
        else: hi = last_supported
    return tuple(int(v) for v in np.rint(points[lo])), tuple(int(v) for v in np.rint(points[hi]))


def source_ridge_is_persistent(
    gray: np.ndarray, start: tuple[int, int], end: tuple[int, int],
    raw_neighbors: list[np.ndarray],
) -> bool:
    """Require two unregistered neighbors supporting the same local narrow ridge.

    Star registration can move stationary landscape lights out of the reference.
    Sample only this bounded track's normal profiles in the existing RGB cache;
    a two-pixel tolerance allows slight drift/flicker without searching a sky path.
    One neighboring exposure alone cannot establish persistent structure.
    """
    if len(raw_neighbors) < 2:
        return False
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = max(1.0, float(np.linalg.norm(b-a)))
    direction = (b-a)/length
    normal = np.array([-direction[1], direction[0]])
    scale = max(1.0, max(gray.shape)/1400.0)
    points = a + np.linspace(.1, .9, int(np.clip(length, 32, 256)))[:, None]*(b-a)
    offsets = np.arange(-26, 27, dtype=np.float32)*scale
    current = _normal_samples(gray, points, normal, offsets)
    rows = np.arange(len(points))
    peaks = 23 + np.argmax(current[:, 23:30], axis=1)
    blocks = np.array_split(rows, 5)

    def contrast(cross: np.ndarray, peak: np.ndarray) -> np.ndarray:
        # Move the side bands with the selected peak. A shifted nucleus must
        # not fall into, and subtract itself through, a fixed background band.
        left = np.mean(cross[rows[:, None], peak[:, None]+np.array([-6, -5, -4])], axis=1)
        right = np.mean(cross[rows[:, None], peak[:, None]+np.array([4, 5, 6])], axis=1)
        return cross[rows, peak]-np.maximum(left, right)

    def significant_ridge(cross: np.ndarray) -> bool:
        search = peaks[:, None]+np.arange(-2, 3)[None, :]
        peak = search[rows, np.argmax(cross[rows[:, None], search], axis=1)]
        fine = contrast(cross, peak)
        controls = []
        for shift in (-16, -10, 10, 16):
            columns = 26+shift+np.arange(-2, 3)
            control_peak = columns[np.argmax(cross[:, columns], axis=1)]
            controls.append(contrast(cross, control_peak))
        controls = np.stack(controls)
        # Whole-profile variation includes terrain texture and changes in lamp
        # brightness. Estimate high-frequency noise independently in this frame
        # via second differences; sqrt(6) is their independent-noise scale.
        # Short proposals use oversampled geometry profiles. Noise observations
        # must be at least 1.5 analysis pixels apart, rather than treating nearby
        # interpolated samples as independent measurements.
        sample_step = .8*length/(len(points)-1)
        noise_stride = max(1, int(np.ceil(1.5*scale/sample_step)))
        high_frequency = np.diff(controls[:, ::noise_stride], n=2, axis=1)
        center = float(np.median(high_frequency))
        noise = float(1.4826*np.median(np.abs(high_frequency-center))/np.sqrt(6))
        # Retain the controls' positive peak-search bias. The half-level floor
        # accounts for quantization/interpolation of these 8-bit analysis frames.
        threshold = max(0.0, float(np.median(controls)))+3*max(.5, noise)
        present = fine > threshold
        return (float(np.mean(present)) >= .5
                and sum(float(np.mean(present[block])) >= .5 for block in blocks) >= 3)

    if not significant_ridge(current):
        return False
    matches = 0
    for neighbor in raw_neighbors[:6]:
        if neighbor.shape[:2] != gray.shape:
            continue
        supported = False
        for along in (-2.0, 0.0, 2.0):
            # Convert this tiny sampled RGB profile, never the full neighbor.
            sampled = _normal_samples(neighbor, points+along*scale*direction, normal, offsets)
            cross = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY).astype(np.float32)
            if significant_ridge(cross):
                supported = True
                break
        if supported:
            matches += 1
            if matches >= 2:
                return True
    return False


def screening_sky_support_valid(
    sky_distance: np.ndarray, start: tuple[int, int], end: tuple[int, int],
) -> bool:
    """The narrow-core support band must remain in the estimated sky.

    A centreline alone can lie just inside a coarse horizon while its core and
    near-background samples mix foreground. Distance is from excluded sky pixels,
    not the image border, so frame-edge sky trails remain eligible.
    """
    length = float(np.linalg.norm(np.asarray(end, float)-start))
    points = np.rint(np.linspace(start, end, int(np.clip(length, 30, 256)))).astype(int)
    x = points[:, 0].clip(0, sky_distance.shape[1]-1)
    y = points[:, 1].clip(0, sky_distance.shape[0]-1)
    margin = 6*max(1.0, max(sky_distance.shape)/1400.0)
    inside = sky_distance[y, x] >= margin
    middle = inside[len(inside)//4:3*len(inside)//4]
    return float(np.mean(inside)) >= .90 and float(np.mean(middle)) >= .95


def source_ridge_proposals(
    gray: np.ndarray, reference_gray: np.ndarray, sky: np.ndarray,
    raw_neighbors: list[np.ndarray] | None = None,
    sky_distance: np.ndarray | None = None,
) -> list[tuple[tuple[int, int], tuple[int, int], int]]:
    """One low-contrast source pass supplements residuals hidden by background mismatch."""
    from meteor_composer import (
        merge_collinear_candidates, normalize_lsd_lines, _LSD_DETECT_LIMIT,
        content_distance_map, line_inside_valid_content,
    )
    values = gray[sky > 0]
    if values.size < 100:
        return []
    narrow = np.maximum(gray-cv2.GaussianBlur(gray, (0, 0), 2.2), 0)
    low, high = np.percentile(narrow[sky > 0], (80, 98))
    enhanced = np.clip((narrow-low)*255/max(1.0, high-low), 0, 255).astype(np.uint8)
    enhanced[sky == 0] = 0
    with _LSD_DETECT_LIMIT:
        lines = normalize_lsd_lines(cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV).detect(enhanced)[0])
    fragments = []
    minimum = max(12.0, max(gray.shape)*.010)
    # Bound physical profiling before any expensive per-line work, even on a
    # noisy/star-rich image. The one source pass supplements the primary pass.
    lengths = np.hypot(lines[:, 2]-lines[:, 0], lines[:, 3]-lines[:, 1]) if len(lines) else np.empty(0)
    selected = np.flatnonzero(lengths >= minimum)
    selected = sorted(selected, key=lambda i: float(lengths[i]), reverse=True)[:80]
    distance = content_distance_map(np.repeat(gray[..., None], 3, axis=2))
    if sky_distance is None:
        sky_distance = cv2.distanceTransform(sky, cv2.DIST_L2, 5)

    def allowed(a: tuple[int, int], b: tuple[int, int]) -> bool:
        if not line_inside_valid_content(distance, a, b):
            return False
        if not screening_sky_support_valid(sky_distance, a, b):
            return False
        points = np.rint(np.linspace(a, b, max(30, round(np.linalg.norm(np.asarray(b)-a))))).astype(int)
        points[:, 0] = points[:, 0].clip(0, sky.shape[1]-1)
        points[:, 1] = points[:, 1].clip(0, sky.shape[0]-1)
        inside = sky[points[:, 1], points[:, 0]] > 0
        middle = inside[len(inside)//4:3*len(inside)//4]
        return float(np.mean(inside)) >= .90 and float(np.mean(middle)) >= .95

    for i in selected:
        x, y, ex, ey = lines[i]
        length = float(np.hypot(ex-x, ey-y))
        if length < minimum:
            continue
        start, end = (round(float(x)), round(float(y))), (round(float(ex)), round(float(ey)))
        if not allowed(start, end):
            continue
        shape = screening_ridge_shape(gray, start, end)
        if shape['reject'] or not shape['has_core']:
            continue
        ref_shape = screening_ridge_shape(reference_gray, start, end)
        exposure_gain = float(np.clip(float(shape['background'])
                                       / max(1.0, float(ref_shape['background'])), .25, 4.0))
        # Registered persistent ridges/star trails do not become new meteors.
        if float(shape['fine']) <= 0 or float(ref_shape['fine'])*exposure_gain >= float(shape['fine'])*.75:
            continue
        score = float(shape['fine']) * length**2.2
        fragments.append((score, length, float(np.arctan2(ey-y, ex-x)),
                          ((x+ex)*.5, (y+ey)*.5), start, end))
    merged = merge_collinear_candidates(sorted(fragments, reverse=True, key=lambda c: c[0])[:40])
    extended = []
    for _score, _length, _angle, _center, start, end in merged[:12]:
        start, end = _extend_source_ridge(gray, sky, start, end)
        if not allowed(start, end):
            continue
        shape = screening_ridge_shape(gray, start, end)
        if shape['reject'] or not shape['has_core']:
            continue
        ref_shape = screening_ridge_shape(reference_gray, start, end)
        exposure_gain = float(np.clip(float(shape['background'])
                                       / max(1.0, float(ref_shape['background'])), .25, 4.0))
        if float(ref_shape['fine'])*exposure_gain >= float(shape['fine'])*.75:
            continue
        if raw_neighbors and source_ridge_is_persistent(gray, start, end, raw_neighbors):
            continue
        score = float(shape['fine']) * float(np.linalg.norm(np.asarray(end)-start))**2.2
        extended.append((start, end, score))
    strongest = max((item[2] for item in extended), default=0)
    return [(a, b, int(np.clip(round(100*(score/strongest)**.35), 1, 100)))
            for a, b, score in extended] if strongest > 0 else []


def merge_screening_proposals(
    primary: list[tuple], supplement: list[tuple], core_evidence: dict | None = None,
) -> list[tuple]:
    """Keep one physical trail and preserve a verified supplement's weak tail."""
    trails = list(primary)
    for a, b, rank in supplement:
        direction = np.asarray(b, float)-a
        length = max(1.0, float(np.linalg.norm(direction)))
        direction /= length
        normal = np.array([-direction[1], direction[0]])
        center = (np.asarray(a)+b)*.5
        matched = False
        for index, (first, last, existing_rank) in enumerate(trails):
            other = np.asarray(last, float)-first
            other_length = max(1.0, float(np.linalg.norm(other)))
            other_center = (np.asarray(first)+last)*.5
            if (abs(float(direction @ (other/other_length))) >= np.cos(np.deg2rad(7))
                    and abs(float((other_center-center) @ normal)) <= 2.5
                    and abs(float((other_center-center) @ direction)) <= (length+other_length)*.5):
                origin = np.asarray(a, float)
                other_direction = other/other_length
                first_projection = float((np.asarray(first)-origin) @ direction)
                last_projection = float((np.asarray(last)-origin) @ direction)
                overlap_start = max(0.0, min(first_projection, last_projection))
                overlap_end = min(length, max(first_projection, last_projection))
                if overlap_end-overlap_start < min(length, other_length)*.35:
                    continue
                # Centre proximity alone swallows shallow crossing trails.
                # Require both ends of their shared interval to lie on the
                # same narrow ridge, also preserving separate parallel cores.
                normal_errors = []
                for projection in (overlap_start, overlap_end):
                    along_other = (projection-first_projection) / float(other_direction @ direction)
                    point_other = np.asarray(first)+along_other*other_direction
                    normal_errors.append(abs(float((point_other-origin) @ normal)))
                if max(normal_errors) > 2.5:
                    continue
                if length > other_length*1.15:
                    projections = (np.asarray([a, b, first, last])-origin) @ direction
                    start = tuple(int(v) for v in np.rint(origin+direction*projections.min()))
                    end = tuple(int(v) for v in np.rint(origin+direction*projections.max()))
                    if core_evidence is not None:
                        original = core_evidence.pop((first, last), (first, last, existing_rank))
                        core_evidence[(start, end)] = original
                    trails[index] = (start, end, max(rank, existing_rank))
                matched = True
                break
        if not matched:
            trails.append((a, b, rank))
    return trails[:72]


def classify_screening_proposal(
    maps: tuple[np.ndarray, ...], start: tuple[int, int], end: tuple[int, int],
    legacy_score: float, model: dict | None, core: tuple | None = None,
) -> tuple[int, np.ndarray, tuple[int, int] | None, tuple[int, int] | None]:
    """A verified weak tail must not dilute a nucleus's positive model evidence.

    Both geometries use the same features/model. Keep the winning feature vector
    together with its exact geometry for subsequent explicit candidate labels.
    No fixed score floor or photo-level confidence adjustment is applied.
    """
    features = candidate_feature_vector(maps, start, end, legacy_score)
    posterior = predict_gradient_boosting(features, model) if model is not None else legacy_score/100.0
    classification_start = classification_end = None
    if model is not None and core is not None:
        core_start, core_end, core_legacy = core
        if screening_ridge_shape(maps[0], core_start, core_end)['has_core']:
            core_features = candidate_feature_vector(maps, core_start, core_end, core_legacy)
            core_posterior = predict_gradient_boosting(core_features, model)
            if core_posterior > posterior:
                posterior, features = core_posterior, core_features
                classification_start, classification_end = core_start, core_end
    return (int(np.clip(round(100*posterior), 0, 100)), features,
            classification_start, classification_end)


def mark_temporal_repeats(results: list[ScreeningResult], image_shape: tuple[int, int]) -> None:
    """Flag repeating, similarly directed trails typical of planes or satellites."""
    height, width = image_shape
    diagonal = float(np.hypot(width, height))
    moving_tracks = _continuous_moving_track_ids(results, diagonal)
    repeat_data: list[tuple[int, list[int]]] = []
    sequence_positions = [result.sequence_index if result.sequence_index >= 0 else i
                          for i, result in enumerate(results)]
    for index, result in enumerate(results):
        hits = 0
        candidate_hits: list[int] = []
        for candidate in result.candidates:
            candidate_repeat_frames = 0
            sx, sy = candidate.start
            ex, ey = candidate.end
            angle = float(np.arctan2(ey - sy, ex - sx))
            direction = np.asarray((np.cos(angle), np.sin(angle)), np.float32)
            normal = np.asarray((-direction[1], direction[0]), np.float32)
            candidate_length = float(np.hypot(ex - sx, ey - sy))
            center = np.asarray(((sx + ex) * 0.5, (sy + ey) * 0.5), np.float32)
            for other_index in range(max(0, index - 3), min(len(results), index + 4)):
                if other_index == index:
                    continue
                if abs(sequence_positions[other_index] - sequence_positions[index]) > 3:
                    continue
                broad_matched = False
                strict_matched = False
                for other in results[other_index].candidates:
                    osx, osy = other.start
                    oex, oey = other.end
                    other_angle = float(np.arctan2(oey - osy, oex - osx))
                    delta = abs(np.arctan2(np.sin(2 * (angle - other_angle)), np.cos(2 * (angle - other_angle)))) / 2
                    other_center = np.asarray(((osx + oex) * 0.5, (osy + oey) * 0.5), np.float32)
                    center_delta = other_center - center
                    distance = float(np.linalg.norm(center_delta))
                    perpendicular = abs(float(np.dot(center_delta, normal)))
                    other_length = float(np.hypot(oex - osx, oey - osy))
                    length_ratio = other_length / max(1.0, candidate_length)
                    broad = (
                        delta < np.deg2rad(9)
                        and diagonal * 0.015 < distance < diagonal * 0.38
                    )
                    broad_matched = broad_matched or broad
                    if (
                        broad
                        and diagonal * 0.01 < distance < diagonal * 0.28
                        and perpendicular < max(18.0, diagonal * 0.045)
                        and 0.32 <= length_ratio <= 3.1
                    ):
                        strict_matched = True
                    if broad_matched and strict_matched:
                        break
                hits += int(broad_matched)
                candidate_repeat_frames += int(strict_matched)
            candidate_hits.append(candidate_repeat_frames)
        repeat_data.append((hits, candidate_hits))

    # Measure the complete immutable sequence first. Removing a weak trail from
    # frame N while still measuring frame N+1 otherwise erases its previous-frame
    # evidence, so only the first item in a moving sequence gets suppressed.
    for result, (hits, candidate_hits) in zip(results, repeat_data):
        result.temporal_hits = hits
        had_candidates = bool(result.candidates)
        repeat_counts = {
            id(candidate): repeat_count
            for candidate, repeat_count in zip(result.candidates, candidate_hits)
        }
        suppressed = suppress_dense_temporal_clutter(result, candidate_hits)
        repeated_low = suppress_repeating_low_confidence_tracks(
            result,
            candidate_hits=[repeat_counts.get(id(candidate), 0) for candidate in result.candidates],
        )
        moving_removed = sum(id(candidate) in moving_tracks for candidate in result.candidates)
        result.candidates[:] = [candidate for candidate in result.candidates if id(candidate) not in moving_tracks]
        retained_top = max((candidate.score for candidate in result.candidates), default=0)
        if had_candidates:
            result.score = retained_top
        if moving_removed or repeated_low:
            repeated_low += moving_removed
            result.note = f"连续运动的飞机/卫星轨迹已自动排除 {repeated_low} 条"
        elif suppressed:
            result.note = f"连续多帧云层/结构已抑制 {suppressed} 条候选"
        elif hits >= 2:
            result.note = "疑似连续飞机/卫星，请复查"
        elif result.plane_count:
            result.note = "检测到断续灯迹，请复查"


def _continuous_moving_track_ids(results: list[ScreeningResult], diagonal: float) -> set[int]:
    """Require three collinear exposures with consistent motion, not direction alone."""
    rejected: set[int] = set()
    sequence_positions = [result.sequence_index if result.sequence_index >= 0 else i
                          for i, result in enumerate(results)]
    for index, result in enumerate(results):
        for candidate in result.candidates:
            if candidate.manual or candidate.label:
                continue
            start, end = np.asarray(candidate.start, float), np.asarray(candidate.end, float)
            length = float(np.linalg.norm(end - start))
            direction = (end - start) / max(1.0, length)
            normal = np.array([-direction[1], direction[0]])
            center = (start + end) * 0.5
            matches = []
            for other_index in range(max(0, index - 3), min(len(results), index + 4)):
                if index == other_index:
                    continue
                time_delta = sequence_positions[other_index] - sequence_positions[index]
                if not 0 < abs(time_delta) <= 3:
                    continue
                for other in results[other_index].candidates:
                    a, b = np.asarray(other.start, float), np.asarray(other.end, float)
                    other_length = float(np.linalg.norm(b - a))
                    if not 0.4 <= other_length / max(1.0, length) <= 2.5:
                        continue
                    if abs(float(np.dot((b - a) / max(1.0, other_length), direction))) < np.cos(np.deg2rad(5)):
                        continue
                    delta = (a + b) * 0.5 - center
                    along, across = float(delta @ direction), float(delta @ normal)
                    # Merged weak fragments can shift a fitted centre by several
                    # pixels. Keep direction and velocity strict, while allowing
                    # that small cross-track fitting uncertainty.
                    if abs(across) > max(3.0, diagonal * 0.004) or not max(5.0, length * 0.18) < abs(along) < min(diagonal * 0.30, length * 4.0):
                        continue
                    matches.append((time_delta, along))
            for first in matches:
                for second in matches:
                    if first[0] == second[0]:
                        continue
                    v1, v2 = first[1] / first[0], second[1] / second[0]
                    if v1 * v2 > 0 and abs(v1 - v2) < max(3.0, max(abs(v1), abs(v2)) * 0.30):
                        rejected.add(id(candidate))
                        break
    return rejected


def _candidate_looks_like_luminous_transient(candidate: ScreeningCandidate) -> bool:
    """Protect one-frame positive light trails from dense cloud-edge cleanup."""
    features = candidate.features
    if candidate.manual or candidate.label == "meteor":
        return True
    if len(features) < 32:
        return candidate.score >= 55
    positive_fraction = float(features[29])
    negative_fraction = float(features[30])
    signed_mean = float(features[31])
    return (
        candidate.score >= 55
        or (
            positive_fraction >= 0.82
            and negative_fraction <= 0.18
            and signed_mean >= 1.5
        )
    )


def suppress_dense_temporal_clutter(
    result: ScreeningResult, candidate_hits: list[int] | None = None,
) -> int:
    """Remove dense moving cloud/structure edges while retaining transient light."""
    total = len(result.candidates)
    if total < 6 or result.temporal_hits < int(np.ceil(total * 1.5)):
        return 0
    kept = []
    for index, candidate in enumerate(result.candidates):
        repeats = candidate_hits[index] if candidate_hits is not None else 2
        luminous = _candidate_looks_like_luminous_transient(candidate)
        removable = candidate.label != "not_meteor" and (
            not luminous
            or repeats >= 3 and luminous and candidate.score < 50
        )
        if not removable:
            kept.append(candidate)
    removed = total - len(kept)
    if not removed:
        return 0
    result.candidates[:] = kept
    retained_top = max((candidate.score for candidate in kept), default=0)
    result.score = min(int(result.score), int(retained_top))
    return removed


def suppress_repeating_low_confidence_tracks(
    result: ScreeningResult, candidate_hits: list[int] | None = None,
    *, score_cutoff: int = 50,
) -> int:
    """Drop weak multi-frame aircraft/satellite tracks from the candidate list.

    A meteor is normally a one-frame transient. A weak track that moves with
    the same direction through several adjacent exposures is useful evidence
    for rejection, but keeping it as a visible meteor candidate is misleading.
    Explicit user labels and manual marks are always preserved. When loading an
    older checkpoint without per-candidate repeat counts, apply the conservative
    rule only to a single-candidate result.
    """
    total = len(result.candidates)
    if not total:
        return 0
    if candidate_hits is None:
        if result.temporal_hits < 2 or total != 1:
            return 0
        candidate_hits = [result.temporal_hits]
    kept = []
    for index, candidate in enumerate(result.candidates):
        repeats = candidate_hits[index] if index < len(candidate_hits) else 0
        removable = (
            repeats >= 2
            and candidate.score < score_cutoff
            and not candidate.manual
            and not candidate.label
        )
        if not removable:
            kept.append(candidate)
    removed = total - len(kept)
    if removed:
        result.candidates[:] = kept
        retained_top = max((candidate.score for candidate in kept), default=0)
        result.score = min(int(result.score), int(retained_top))
    return removed


class MeteorScreeningWindow(tk.Toplevel):
    def __init__(
        self, master: tk.Misc,
        return_callback: Callable[[Path], None] | None = None,
    ):
        super().__init__(master)
        self.return_callback = return_callback
        self.title("流星批量筛选（无需底图）")
        self.geometry("1280x820")
        self.minsize(980, 650)
        self.source_dir = tk.StringVar()
        self.output_dir = tk.StringVar()
        self.last_export_dir = tk.StringVar()
        # User-facing sensitivity is intentionally the inverse of the internal
        # score cutoff: moving right always means “show me more candidates”.
        self.sensitivity = tk.IntVar(value=42)
        self.sensitivity_hint = tk.StringVar(value="标准 · 平衡漏检和误选")
        self.analysis_mode = tk.StringVar(value="标准两阶段")
        self.filter_name = tk.StringVar()
        self.filter_status = tk.StringVar(value="全部状态")
        self.filter_label = tk.StringVar(value="全部标签")
        self.filter_score_min = tk.IntVar(value=0)
        self.filter_score_max = tk.IntVar(value=100)
        self.filter_summary = tk.StringVar(value="显示 0/0")
        self.filter_after_id: str | None = None
        self.filtered_result_indices: list[int] = []
        self.status = tk.StringVar(value="")
        self.summary = tk.StringVar(value="尚未分析")
        self.files: list[Path] = []
        self.results: list[ScreeningResult] = []
        self.results_algorithm_version = SCREENING_ALGORITHM_VERSION
        self.decisions: dict[str, str] = {}
        self.decision_sources: dict[str, str] = {}
        self.active_candidates: dict[str, int] = {}
        self.selected_candidates: dict[str, set[int]] = {}
        self.candidate_multi_select_mode = tk.BooleanVar(value=False)
        proxy_budget, full_budget = screening_memory_budgets()
        self.preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.preview_cache_bytes = 0
        self.preview_cache_budget = proxy_budget
        # Camera display pixels must not be replaced by an analysis render
        # (e.g. highest-precision LibRaw's automatic exposure).
        self.display_preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.proxy_preview_loading: set[str] = set()
        self.proxy_preview_active_path: str | None = None
        self.full_preview_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.full_preview_cache_bytes = 0
        self.full_preview_cache_budget = full_budget
        self.full_preview_loading: set[str] = set()
        self.full_preview_active_path: str | None = None
        self.full_preview_window_paths: list[str] = []
        self.analysis_generation = 0
        self.analysis_running = False
        self.export_running = False
        self.use_original_preview = tk.BooleanVar(value=False)
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_render_rgb: np.ndarray | None = None
        self.preview_path: str | None = None
        self.preview_zoom = 1.0
        self.preview_pan_x = 0.0
        self.preview_pan_y = 0.0
        self.preview_drag_start: tuple[int, int] | None = None
        self.preview_drag_origin: tuple[float, float] | None = None
        self.preview_dragged = False
        self.preview_resize_after: str | None = None
        self.show_candidate_marks = tk.BooleanVar(value=True)
        self.candidate_marks_temporarily_hidden = False
        self.manual_mark_mode = False
        self.manual_mark_start: tuple[int, int] | None = None
        self.manual_mark_label = tk.StringVar(value="手动标记漏检流星")
        self.candidate_status = tk.StringVar(value="")
        self.autosave_status = tk.StringVar(value="自动保存：等待修改")
        self.autosave_after_id: str | None = None
        self._restoring_autosave = False
        self.work_queue: queue.Queue = queue.Queue()
        self.background_tasks = BackgroundTaskScheduler(
            max_workers=3, thread_name_prefix="meteor-screening"
        )
        self._build_ui()
        from action_icons import iconize_actions
        iconize_actions(self)
        for variable in (
            self.filter_name, self.filter_status, self.filter_label,
            self.filter_score_min, self.filter_score_max,
        ):
            variable.trace_add("write", self._filters_changed)
        self.source_dir.trace_add("write", self._source_directory_changed)
        self.output_dir.trace_add("write", lambda *_args: self._schedule_autosave())
        self.protocol("WM_DELETE_WINDOW", self._close_window)
        self._restore_autosave()
        self.after(120, self._poll_queue)
        self.after(350, self._resume_analysis_checkpoint)

    def destroy(self) -> None:
        from ui_navigation import cancel_widget_timers
        cancel_widget_timers(self)
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is not None:
            scheduler.shutdown(wait=False)
            self.background_tasks = None
        super().destroy()

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)
        header = ttk.Frame(root)
        header.pack(fill="x", pady=(0, 8))
        ttk.Label(header, text="流星批量筛选", style="Title.TLabel").pack(side="left")
        ttk.Button(header, text="返回流星合成功能", command=self._return_to_composer).pack(side="right")

        inspector = ttk.Frame(root, width=320)
        self.edit_inspector = inspector
        inspector.pack(side="right", fill="y", padx=(10, 0))
        inspector.pack_propagate(False)
        settings = ttk.LabelFrame(inspector, text="筛选设置", padding=8)
        settings.pack(fill="x")
        self._path_row(settings, 0, "连续照片文件夹", self.source_dir, self._browse_source)
        self._path_row(settings, 1, "筛选结果保存位置", self.output_dir, self._browse_output)
        ttk.Label(settings, text="筛选灵敏度").grid(row=2, column=0, sticky="w", pady=(7, 0))
        sensitivity_row = ttk.Frame(settings)
        sensitivity_row.grid(row=2, column=1, columnspan=2, sticky="ew", padx=6, pady=(7, 0))
        ttk.Label(sensitivity_row, text="候选更少").pack(side="left")
        sensitivity_scale = ttk.Scale(
            sensitivity_row, from_=5, to=95, variable=self.sensitivity, orient="horizontal",
            command=self._sensitivity_changed,
        )
        sensitivity_scale.pack(side="left", fill="x", expand=True, padx=8)
        from workspace_layout import enable_slider_editing
        enable_slider_editing(sensitivity_scale)
        ttk.Label(sensitivity_row, text="候选更多").pack(side="left")
        ttk.Label(sensitivity_row, textvariable=self.sensitivity_hint, width=22).pack(side="left", padx=(10, 0))
        ttk.Label(sensitivity_row, text="分析模式").pack(side="left", padx=(12, 4))
        analysis_mode = ttk.Combobox(
            sensitivity_row, textvariable=self.analysis_mode, state="readonly", width=10,
            values=("快速预筛", "标准两阶段", "最高精度"),
        )
        analysis_mode.pack(side="left")
        analysis_mode.bind("<<ComboboxSelected>>", lambda _event: self._schedule_autosave())
        self.analyze_button = ttk.Button(settings, text="开始分析", command=self.analyze)
        self.analyze_button.grid(row=0, column=4, rowspan=2, padx=(10, 0), sticky="nsew")
        self.export_button = ttk.Button(settings, text="导出已选流星照片", command=self.copy_selected)
        self.export_button.grid(row=2, column=4, padx=(10, 0), pady=(7, 0), sticky="ew")
        ttk.Label(settings, text="最近实际导出位置").grid(row=3, column=0, sticky="w", pady=(7, 0))
        ttk.Entry(settings, textvariable=self.last_export_dir, state="readonly").grid(
            row=3, column=1, columnspan=3, sticky="ew", padx=6, pady=(7, 0),
        )
        ttk.Button(settings, text="打开文件夹", command=self._open_export_folder).grid(
            row=3, column=4, padx=(10, 0), pady=(7, 0), sticky="ew",
        )
        settings.columnconfigure(1, weight=1)

        body = ttk.Panedwindow(root, orient="horizontal")
        body.pack(fill="both", expand=True, pady=8)
        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=2)
        body.add(right, weight=3)
        filters = ttk.LabelFrame(left, text="列表筛选", padding=5)
        filters.pack(fill="x", pady=(0, 5))
        ttk.Label(filters, text="照片名").grid(row=0, column=0, sticky="w")
        self.filter_name_entry = ttk.Entry(
            filters, textvariable=self.filter_name, width=14,
        )
        self.filter_name_entry.grid(
            row=0, column=1, columnspan=3, sticky="ew", padx=(4, 7),
        )
        ttk.Label(filters, text="状态").grid(row=1, column=0, sticky="w", pady=(5, 0))
        self.filter_status_combo = ttk.Combobox(
            filters, textvariable=self.filter_status, state="readonly", width=9,
            values=(
                "全部状态", "自动保留", "自动排除", "人工保留", "人工排除",
                "候选保留", "候选排除",
            ),
        )
        self.filter_status_combo.grid(
            row=1, column=1, sticky="w", padx=(4, 7), pady=(5, 0),
        )
        ttk.Label(filters, text="标签").grid(row=1, column=2, sticky="w", pady=(5, 0))
        self.filter_label_combo = ttk.Combobox(
            filters, textvariable=self.filter_label, state="readonly", width=13,
            values=(
                "全部标签", "有候选", "无候选", "未确认候选",
                "已确认流星", "已确认误选", "需人工复核", "飞机/卫星",
            ),
        )
        self.filter_label_combo.grid(
            row=1, column=3, columnspan=2, sticky="ew", padx=(4, 0), pady=(5, 0),
        )
        ttk.Label(filters, text="评分").grid(row=2, column=0, sticky="w", pady=(5, 0))
        score_range = ttk.Frame(filters)
        score_range.grid(row=2, column=1, sticky="w", padx=(4, 7), pady=(5, 0))
        ttk.Spinbox(
            score_range, from_=0, to=100, width=4,
            textvariable=self.filter_score_min,
        ).pack(side="left")
        ttk.Label(score_range, text="–").pack(side="left", padx=2)
        ttk.Spinbox(
            score_range, from_=0, to=100, width=4,
            textvariable=self.filter_score_max,
        ).pack(side="left")
        ttk.Button(filters, text="清空", command=self._reset_filters).grid(
            row=0, column=4, sticky="e",
        )
        ttk.Label(filters, textvariable=self.filter_summary).grid(
            row=2, column=2, columnspan=3, sticky="e", pady=(5, 0),
        )
        filters.columnconfigure(1, weight=1)
        filters.columnconfigure(3, weight=1)
        tree_frame = ttk.Frame(left)
        columns = ("decision", "score", "candidates", "note")
        self.tree = ttk.Treeview(tree_frame, columns=columns, show="tree headings", selectmode="browse")
        self.tree.heading("#0", text="照片")
        self.tree.heading("decision", text="状态")
        self.tree.heading("score", text="流星评分")
        self.tree.heading("candidates", text="候选")
        self.tree.heading("note", text="提示")
        self.tree.column("#0", width=180)
        self.tree.column("decision", width=90, anchor="center")
        self.tree.column("score", width=65, anchor="center")
        self.tree.column("candidates", width=55, anchor="center")
        self.tree.column("note", width=120)
        self.tree.tag_configure("manual_accept", background="#c8f2d0", foreground="#125a28")
        self.tree.tag_configure("auto_accept", background="#e5f5e8", foreground="#245c31")
        self.tree.tag_configure("manual_reject", background="#f7d2d2", foreground="#812323")
        self.tree.tag_configure("auto_reject", background="#f5eeee", foreground="#6b5555")
        self.tree.tag_configure("candidate_accept", background="#d8ecff", foreground="#174f7a")
        self.tree.tag_configure("candidate_reject", background="#eadcf7", foreground="#5f3478")
        self.tree.tag_configure("warning", background="#ffe8bd", foreground="#744600")
        scroll = ttk.Scrollbar(tree_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        legend = ttk.Frame(left)
        legend.pack(fill="x", pady=(0, 4))
        legend_items = (
            ("自动保留", "#e5f5e8"), ("人工保留", "#c8f2d0"),
            ("自动排除", "#f5eeee"), ("人工排除", "#f7d2d2"),
            ("候选保留", "#d8ecff"), ("候选排除", "#eadcf7"),
            ("飞机/卫星", "#ffe8bd"),
        )
        for index, (text, color) in enumerate(legend_items):
            item = ttk.Frame(legend)
            item.grid(row=index // 4, column=index % 4, sticky="w", padx=(0, 8), pady=1)
            tk.Label(item, text="  ", background=color, relief="solid", borderwidth=1).pack(side="left", padx=(0, 2))
            ttk.Label(item, text=text).pack(side="left")
        tree_frame.pack(fill="both", expand=True)
        horizontal = ttk.Scrollbar(tree_frame, orient="horizontal", command=self.tree.xview)
        horizontal.pack(side="bottom", fill="x")
        self.tree.configure(xscrollcommand=horizontal.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._show_selected)
        self.tree.bind("<Double-1>", lambda _event: self.accept_selected())

        preview_tools = ttk.Frame(right)
        preview_tools.pack(fill="x", pady=(0, 5))
        ttk.Button(preview_tools, text="适应窗口", command=self._fit_preview).pack(side="left")
        ttk.Button(preview_tools, text="1:1", command=self._actual_size_preview).pack(side="left", padx=(5, 0))
        ttk.Checkbutton(
            preview_tools, text="候选标记", variable=self.show_candidate_marks,
            command=self._candidate_marks_changed,
        ).pack(side="left", padx=(10, 0))
        ttk.Checkbutton(
            preview_tools, text="原图精细预览", variable=self.use_original_preview,
            command=self._original_preview_changed,
        ).pack(side="left", padx=(10, 0))
        for widget in preview_tools.winfo_children():
            widget.pack_forget()
        for index, widget in enumerate(preview_tools.winfo_children()):
            widget.grid(row=index//2, column=index%2, sticky="w", padx=(0, 5), pady=2)

        self.canvas = tk.Canvas(right, background="#151515", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", self._canvas_configured)
        self.canvas.bind("<MouseWheel>", self._canvas_wheel)
        self.canvas.bind("<Button-4>", lambda event: self._canvas_wheel(event, 1))
        self.canvas.bind("<Button-5>", lambda event: self._canvas_wheel(event, -1))
        self.canvas.bind("<ButtonPress-1>", self._canvas_press)
        self.canvas.bind("<B1-Motion>", self._canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._canvas_release)
        self.canvas.bind("<Delete>", self._remove_selected_candidates)

        candidate_actions = ttk.Frame(inspector)
        candidate_actions.pack(fill="x", pady=(6, 0))
        candidate_labels = ttk.Frame(candidate_actions)
        candidate_labels.pack(fill="x")
        ttk.Label(candidate_labels, text="候选判断：").pack(side="left")
        ttk.Button(
            candidate_labels, text="✓ 选中是流星",
            command=lambda: self._label_candidate("meteor"),
        ).pack(side="left")
        ttk.Button(
            candidate_labels, text="✕ 选中不是流星",
            command=lambda: self._label_candidate("not_meteor"),
        ).pack(side="left", padx=6)
        ttk.Button(
            candidate_labels, text="清除判断（保留候选）",
            command=lambda: self._label_candidate(""),
        ).pack(side="left")
        manual_actions = ttk.Frame(candidate_actions)
        manual_actions.pack(fill="x", pady=(5, 0))
        ttk.Button(
            manual_actions, textvariable=self.manual_mark_label,
            command=self._toggle_manual_mark,
        ).pack(side="left")
        ttk.Button(
            manual_actions, text="打开误判记录",
            command=self._open_diagnostic_folder,
        ).pack(side="right")
        candidate_selection = ttk.Frame(candidate_actions)
        candidate_selection.pack(fill="x", pady=(5, 0))
        ttk.Checkbutton(
            candidate_selection, text="多选", variable=self.candidate_multi_select_mode,
            command=self._candidate_selection_mode_changed,
        ).pack(side="left")
        self.select_all_candidates_button = ttk.Button(
            candidate_selection, text="全选", command=self._select_all_candidates,
        )
        self.select_all_candidates_button.pack(side="left", padx=(6, 0))
        self.remove_selected_candidates_button = ttk.Button(
            candidate_selection, text="清除选中候选",
            command=self._remove_selected_candidates,
        )
        self.remove_selected_candidates_button.pack(side="left", padx=6)
        self.remove_all_candidates_button = ttk.Button(
            candidate_selection, text="清除全部候选",
            command=self._remove_all_candidates,
        )
        self.remove_all_candidates_button.pack(side="left")
        ttk.Label(inspector, textvariable=self.candidate_status).pack(fill="x", pady=(3, 0))

        image_actions = ttk.Frame(inspector)
        image_actions.pack(fill="x", pady=(5, 0))
        ttk.Label(image_actions, text="当前照片：").pack(side="left")
        ttk.Button(image_actions, text="✓ 保留这张照片", command=self.accept_selected).pack(side="left")
        ttk.Button(image_actions, text="✕ 排除这张照片", command=self.reject_selected).pack(side="left", padx=6)
        ttk.Button(image_actions, text="恢复自动判断", command=self.reset_selected).pack(side="left")
        ttk.Label(image_actions, textvariable=self.summary).pack(side="right")

        bottom = ttk.Frame(root)
        bottom.pack(side="bottom", fill="x", before=inspector)
        ttk.Label(bottom, textvariable=self.status).pack(side="left", fill="x", expand=True)
        ttk.Label(bottom, textvariable=self.autosave_status).pack(side="right", padx=(8, 10))
        self.progress = ttk.Progressbar(bottom, length=260, mode="determinate")
        self.progress.pack(side="right")
        from workspace_layout import scroll_controls
        scroll_controls(inspector, 295)
        self.bind("<KeyPress-h>", self._hide_candidate_marks)
        self.bind("<KeyRelease-h>", self._show_candidate_marks)
        self.bind("<KeyPress-H>", self._hide_candidate_marks)
        self.bind("<KeyRelease-H>", self._show_candidate_marks)
        self.bind("<Escape>", self._cancel_manual_mark)

    @staticmethod
    def _path_row(parent, row: int, label: str, variable: tk.StringVar, command: Callable) -> None:
        ttk.Label(parent, text=label, width=18).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, columnspan=2, sticky="ew", padx=6)
        ttk.Button(parent, text="选择…", command=command).grid(row=row, column=3, sticky="ew")

    def _autosave_payload(self) -> dict:
        score_min, score_max = self._filter_score_bounds()
        return {
            "format": "meteor-screening-autosave-v1",
            "algorithm_version": getattr(self, "results_algorithm_version", SCREENING_ALGORITHM_VERSION),
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "source_dir": self.source_dir.get(),
            "output_dir": self.output_dir.get(),
            "last_export_dir": self.last_export_dir.get(),
            "sensitivity": int(self.sensitivity.get()),
            "analysis_mode": self.analysis_mode.get(),
            "use_original_preview": bool(self.use_original_preview.get()),
            "filters": {
                "name": self.filter_name.get(),
                "status": self.filter_status.get(),
                "label": self.filter_label.get(),
                "score_min": score_min,
                "score_max": score_max,
            },
            "decisions": self.decisions,
            "decision_sources": self.decision_sources,
            "results": [asdict(result) for result in self.results],
        }

    def _schedule_autosave(self, _event=None) -> None:
        if self._restoring_autosave:
            return
        if self.autosave_after_id is not None:
            try:
                self.after_cancel(self.autosave_after_id)
            except tk.TclError:
                pass
        self.autosave_status.set("自动保存：等待写入…")
        self.autosave_after_id = self.after(900, self._save_autosave)

    def _save_autosave(self) -> bool:
        self.autosave_after_id = None
        try:
            path = screening_autosave_file_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".writing.json")
            temporary.write_text(
                json.dumps(self._autosave_payload(), ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            os.replace(temporary, path)
            self.autosave_status.set("自动保存：" + datetime.now().strftime("%H:%M:%S"))
            return True
        except Exception as exc:
            self.autosave_status.set(f"自动保存失败：{exc}")
            return False

    @staticmethod
    def _candidate_from_json(payload: dict) -> ScreeningCandidate:
        return screening_candidate_from_json(payload)

    def _restore_autosave(self) -> None:
        path = screening_autosave_file_path()
        if not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("format") != "meteor-screening-autosave-v1":
                return
            restored = []
            for item in payload.get("results", []):
                source_path = Path(str(item.get("path", "")))
                if not source_path.is_file():
                    continue
                restored_result = ScreeningResult(
                    str(source_path),
                    [self._candidate_from_json(value) for value in item.get("candidates", [])],
                    int(item.get("score", 0)),
                    plane_count=int(item.get("plane_count", 0)),
                    temporal_hits=int(item.get("temporal_hits", 0)),
                    note=str(item.get("note", "")),
                    analysis_width=int(item.get("analysis_width", 0)),
                    analysis_height=int(item.get("analysis_height", 0)),
                    sequence_index=int(item.get("sequence_index", -1)),
                )
                suppressed = suppress_dense_temporal_clutter(restored_result)
                repeated_low = suppress_repeating_low_confidence_tracks(restored_result)
                if repeated_low:
                    restored_result.note = (
                        f"连续多帧低置信飞机/卫星轨迹已自动排除 {repeated_low} 条"
                    )
                elif suppressed:
                    restored_result.note = (
                        f"连续多帧云层/结构已抑制 {suppressed} 条候选"
                    )
                restored.append(restored_result)
            self._restoring_autosave = True
            self.source_dir.set(str(payload.get("source_dir", "")))
            self.output_dir.set(str(payload.get("output_dir", "")))
            restored_export = Path(str(payload.get("last_export_dir", ""))).expanduser()
            self.last_export_dir.set(str(restored_export) if restored_export.is_dir() else "")
            self.sensitivity.set(int(payload.get("sensitivity", 42)))
            restored_mode = str(payload.get("analysis_mode", "标准两阶段"))
            self.analysis_mode.set(
                restored_mode if restored_mode in {"快速预筛", "标准两阶段", "最高精度"}
                else "标准两阶段"
            )
            self.use_original_preview.set(bool(payload.get("use_original_preview", False)))
            # Candidate marks are a review aid, not a persistent project choice.
            # Always enter the screening workspace with them visible; otherwise
            # one old unchecked autosave makes later analyses look as if no
            # meteors were detected.  The user can still hide them for the
            # current session, or hold H for a temporary clean-image view.
            self.show_candidate_marks.set(True)
            restored_filters = payload.get("filters", {})
            self.filter_name.set(str(restored_filters.get("name", "")))
            status_filter = str(restored_filters.get("status", "全部状态"))
            self.filter_status.set(status_filter if status_filter in {
                "全部状态", "自动保留", "自动排除", "人工保留", "人工排除",
                "候选保留", "候选排除",
            } else "全部状态")
            label_filter = str(restored_filters.get("label", "全部标签"))
            self.filter_label.set(label_filter if label_filter in {
                "全部标签", "有候选", "无候选", "未确认候选",
                "已确认流星", "已确认误选", "需人工复核", "飞机/卫星",
            } else "全部标签")
            try:
                restored_score_min = int(restored_filters.get("score_min", 0))
                restored_score_max = int(restored_filters.get("score_max", 100))
            except (TypeError, ValueError):
                restored_score_min, restored_score_max = 0, 100
            self.filter_score_min.set(int(np.clip(restored_score_min, 0, 100)))
            self.filter_score_max.set(int(np.clip(restored_score_max, 0, 100)))
            valid_paths = {item.path for item in restored}
            self.decisions = {
                str(key): str(value) for key, value in payload.get("decisions", {}).items()
                if str(key) in valid_paths and value in {"accept", "reject"}
            }
            restored_sources = payload.get("decision_sources", {})
            self.decision_sources = {
                key: str(restored_sources.get(key, "manual"))
                for key in self.decisions
                if restored_sources.get(key, "manual") in {"manual", "candidate"}
            }
            self.results_algorithm_version = str(payload.get("algorithm_version", "legacy"))
            self.results = restored
            self.files = [Path(item.path) for item in restored]
            self._restoring_autosave = False
            self._sensitivity_changed()
            if self.results:
                self._refresh_tree(False)
                self._show_selected()
                self.status.set(
                    f"已恢复上次筛选结果：{len(self.results)} 张 · "
                    f"保存于 {payload.get('saved_at', '未知时间')}"
                )
            if self.results and self.results_algorithm_version != SCREENING_ALGORITHM_VERSION:
                self.analyze_button.configure(text="重新分析（算法已更新）")
                self.status.set(self.status.get() + "；旧版检测结果，重新分析可使用新版算法")
            self.autosave_status.set("自动保存：已恢复")
        except Exception as exc:
            self._restoring_autosave = False
            self.autosave_status.set(f"自动保存恢复失败：{exc}")

    def _close_window(self) -> None:
        if (self.analysis_running or self.export_running) and not messagebox.askyesno(
            "流星批量筛选正在运行",
            "后台分析或导出尚未完成。关闭会取消后续处理；已经复制的文件会保留。确定关闭吗？",
            parent=self,
        ):
            return
        if self.autosave_after_id is not None:
            try:
                self.after_cancel(self.autosave_after_id)
            except tk.TclError:
                pass
            self.autosave_after_id = None
        if self.filter_after_id is not None:
            try:
                self.after_cancel(self.filter_after_id)
            except tk.TclError:
                pass
            self.filter_after_id = None
        self._save_autosave()
        self.analysis_generation += 1
        self.background_tasks.shutdown(wait=False)
        self.destroy()

    def _return_to_composer(self) -> None:
        text = self.last_export_dir.get().strip()
        exported = Path(text).expanduser() if text else None
        callback = self.return_callback
        master = self.master
        self._close_window()
        if not self.winfo_exists():
            if exported is not None and exported.is_dir() and callback is not None:
                callback(exported)
            if hasattr(master, "show_composite_workspace"):
                master.show_composite_workspace()

    def _browse_source(self) -> None:
        value = filedialog.askdirectory(title="选择连续拍摄照片文件夹", parent=self)
        if value:
            self.source_dir.set(value)
            if not self.output_dir.get().strip():
                self.output_dir.set(str(Path(value) / "MeteorStudio_Output"))

    def _source_directory_changed(self, *_args) -> None:
        self._schedule_autosave()
        scheduler = getattr(self, "background_tasks", None)
        if scheduler is None:
            return
        scheduler.cancel("proxy_preview")
        scheduler.cancel("full_preview")
        self.proxy_preview_loading.clear()
        self.proxy_preview_active_path = None
        self.full_preview_loading.clear()
        self.full_preview_active_path = None
        self.full_preview_window_paths = []
        if self.analysis_running:
            self.analysis_generation += 1
            scheduler.cancel("analysis")
            self.analysis_running = False
            self.analyze_button.configure(state="normal", text=(
                "重新分析（算法已更新）" if self.results_algorithm_version != SCREENING_ALGORITHM_VERSION
                else "开始分析"
            ))
            self.status.set("照片文件夹已变化，旧分析任务已取消")

    def _browse_output(self) -> None:
        value = filedialog.askdirectory(title="选择筛选结果保存位置", parent=self)
        if value:
            self.output_dir.set(value)

    def _resume_analysis_checkpoint(self) -> None:
        """Automatically continue an interrupted batch after reopening the workspace."""
        if self.analysis_running:
            return
        checkpoint = load_screening_checkpoint(screening_analysis_checkpoint_file_path())
        if not checkpoint:
            return
        source = Path(self.source_dir.get().strip()).expanduser()
        if (
            not source.is_dir()
            or checkpoint.get("source_dir") != os.path.normcase(os.path.abspath(source))
            or checkpoint.get("analysis_mode") != self.analysis_mode.get()
            or checkpoint.get("algorithm_version") != SCREENING_ALGORITHM_VERSION
        ):
            return
        from meteor_composer import load_meteor_ranker
        if checkpoint.get("model_signature") != screening_model_signature(load_meteor_ranker()):
            self.status.set("分析断点的模型无法验证或已变化；已保留断点，请点击分析重新检测")
            return
        self.status.set("检测到未完成的分析断点，正在自动继续…")
        self.analyze()

    def analyze(self) -> None:
        if self.analysis_running:
            self.status.set("已有分析任务正在运行，请等待完成")
            return
        source = Path(self.source_dir.get().strip()).expanduser()
        if not source.is_dir():
            show_copyable_error("流星批量筛选", "请选择有效的照片文件夹", parent=self)
            return
        # Directory enumeration and capture-time sorting open image metadata.
        # A real shoot can contain 1000+ RAW/TIFF files on a removable drive,
        # so doing this before submitting the worker freezes Tk for minutes.
        # Keep existing review data and its file list until successful commit.
        # Cancellation, failure and close/autosave must not erase human labels.
        self.preview_cache.clear()
        self.preview_cache_bytes = 0
        getattr(self, "display_preview_cache", {}).clear()
        self.proxy_preview_loading.clear()
        self.proxy_preview_active_path = None
        self.full_preview_cache.clear()
        self.full_preview_cache_bytes = 0
        self.full_preview_loading.clear()
        self.full_preview_active_path = None
        self.full_preview_window_paths = []
        self.background_tasks.cancel("proxy_preview")
        self.background_tasks.cancel("full_preview")
        self.progress["value"] = 0
        self.status.set("正在后台扫描照片和读取拍摄时间…")
        self.analysis_generation += 1
        generation = self.analysis_generation
        analysis_mode = self.analysis_mode.get()
        self.analysis_running = True
        self.analyze_button.configure(state="disabled", text=f"{analysis_mode}…")
        self.background_tasks.submit(
            "analysis",
            lambda token: self._analyze_worker(
                source, generation, str(source), token, analysis_mode,
                screening_analysis_checkpoint_file_path(),
            ),
            replace=True,
        )

    def _analyze_worker(
        self, source: Path, generation: int, source_signature: str,
        token: CancellationToken, analysis_mode: str = "标准两阶段",
        checkpoint_path: Path | None = None,
    ) -> None:
        try:
            from meteor_composer import detect_trails, load_meteor_ranker
            self.work_queue.put((
                "analysis_progress", generation, source_signature, 0,
                "正在后台扫描照片文件…",
            ))
            discovered = discover_screening_sources(source)
            if token.cancelled:
                return
            if len(discovered) < 3:
                raise ValueError("至少需要 3 张连续照片；推荐 5 张以上")
            decorated = []
            for index, item in enumerate(discovered, start=1):
                if token.cancelled:
                    return
                decorated.append((capture_sort_key(item.proxy_path), item))
                if index == 1 or index == len(discovered) or index % 25 == 0:
                    self.work_queue.put((
                        "analysis_progress", generation, source_signature,
                        index / len(discovered) * 4.0,
                        f"整理拍摄序列 {index}/{len(discovered)}：{item.path.name}",
                    ))
            decorated.sort(key=lambda item: item[0])
            sources = [item for _sort_key, item in decorated]
            files = [item.path for item in sources]
            proxy_files = [item.proxy_path for item in sources]
            sequence_signature = screening_sequence_signature(sources)
            normalized_source = os.path.normcase(os.path.abspath(source))
            model = load_meteor_ranker()
            model_signature = screening_model_signature(model)
            cache: OrderedDict[str, np.ndarray] = OrderedDict()
            analysis_workers, decode_workers = screening_worker_counts(len(files))
            cache_limit = analysis_workers + 8
            results_by_index: dict[int, ScreeningResult] = {}
            decode_errors: list[tuple[str, str]] = []
            analysis_errors: dict[str, str] = {}
            refine_errors: dict[str, str] = {}
            failed_paths: set[str] = set()
            first_preview: np.ndarray | None = None
            shape = (1, 1)
            previous_cv_threads = cv2.getNumThreads()
            refined_paths: set[str] = set()
            checkpoint_stage = ""
            first_pass_inputs: dict[str, dict[str, str]] = {}
            original_inputs: set[str] = set()
            frame_signatures: dict[str, str] = {}

            checkpoint = load_screening_checkpoint(checkpoint_path)
            if checkpoint and (
                checkpoint.get("source_dir") == normalized_source
                and checkpoint.get("analysis_mode") == analysis_mode
                and checkpoint.get("sequence_signature") == sequence_signature
                and checkpoint.get("algorithm_version") == SCREENING_ALGORITHM_VERSION
                and checkpoint.get("model_signature") == model_signature
            ):
                file_indices = {str(path): index for index, path in enumerate(files)}
                for item in checkpoint.get("results", []):
                    result = screening_result_from_json(item)
                    suppress_repeating_low_confidence_tracks(result)
                    index = file_indices.get(result.path)
                    if index is not None:
                        result.sequence_index = index
                        results_by_index[index] = result
                decode_errors = [
                    (str(path), str(message))
                    for path, message in checkpoint.get("decode_errors", [])
                    if str(path) in file_indices
                ]
                failed_paths = {path for path, _message in decode_errors}
                analysis_errors = {
                    str(path): str(message)
                    for path, message in checkpoint.get("analysis_errors", [])
                    if str(path) in file_indices
                }
                refine_errors = {
                    str(path): str(message)
                    for path, message in checkpoint.get("refine_errors", [])
                    if str(path) in file_indices
                }
                refined_paths = {
                    str(path) for path in checkpoint.get("refined_paths", [])
                    if str(path) in file_indices and str(path) not in refine_errors
                }
                first_pass_inputs = checkpoint.get("first_pass_inputs", {})
                original_inputs = set(checkpoint.get("original_inputs", []))
                saved_shape = checkpoint.get("image_shape", [1, 1])
                if isinstance(saved_shape, list) and len(saved_shape) == 2:
                    shape = (max(1, int(saved_shape[0])), max(1, int(saved_shape[1])))
                checkpoint_stage = str(checkpoint.get("stage", "first_pass"))
                resume_progress = (
                    0.0 if checkpoint_stage == "refine" else
                    99.5 if checkpoint_stage == "completed" else
                    4.0 + len(results_by_index) / max(1, len(files)) * 95.5
                )
                self.work_queue.put((
                    "analysis_progress", generation, source_signature, resume_progress,
                    f"已恢复分析断点：首轮 {len(results_by_index)}/{len(files)}，"
                    f"精确复核 {len(refined_paths)} 张",
                ))

            def save_checkpoint(stage: str) -> None:
                write_screening_checkpoint(checkpoint_path, {
                    "format": "meteor-screening-checkpoint-v1",
                    "algorithm_version": SCREENING_ALGORITHM_VERSION,
                    "scheduling_version": SCREENING_SCHEDULING_VERSION,
                    "model_signature": model_signature,
                    "saved_at": datetime.now().isoformat(timespec="seconds"),
                    "source_dir": normalized_source,
                    "analysis_mode": analysis_mode,
                    "sequence_signature": sequence_signature,
                    "stage": stage,
                    "image_shape": [int(shape[0]), int(shape[1])],
                    "results": [
                        asdict(results_by_index[index]) for index in sorted(results_by_index)
                    ],
                    "decode_errors": decode_errors,
                    "analysis_errors": list(analysis_errors.items()),
                    "refine_errors": list(refine_errors.items()),
                    "refined_paths": sorted(refined_paths),
                    "first_pass_inputs": first_pass_inputs,
                    "original_inputs": sorted(original_inputs),
                })

            def load_first_pass(index: int) -> np.ndarray:
                if analysis_mode == "最高精度":
                    return screening_preview(files[index])
                if files[index].suffix.lower() in RAW_SUFFIXES:
                    return screening_fast_preview(
                        files[index], fallback_path=proxy_files[index],
                    )
                return screening_fast_preview(proxy_files[index])

            def analyze_frame(
                index: int, frame_cache: OrderedDict[str, np.ndarray],
            ) -> ScreeningResult | None:
                if token.cancelled:
                    return None
                path = files[index]
                current = frame_cache.get(str(path))
                if current is None:
                    return None
                neighbor_indices = [
                    other for other in range(max(0, index - 3), min(len(files), index + 4))
                    if other != index
                ]
                neighbors = []
                for other in neighbor_indices:
                    neighbor = frame_cache.get(str(files[other]))
                    if neighbor is not None and neighbor.shape == current.shape:
                        neighbors.append(neighbor)
                reference, displacement = temporal_reference(current, neighbors)
                sky_mask = estimate_star_sky_mask(current, reference)
                sky_distance = cv2.distanceTransform(sky_mask, cv2.DIST_L2, 5)
                trails, planes = detect_trails(
                    current, reference, ranked=True, valid_region=sky_mask,
                )
                from pretrained_detection import PretrainedTrails
                if isinstance(trails, PretrainedTrails):
                    candidates = pretrained_screening_candidates(current, reference, trails)
                    return ScreeningResult(
                        str(path), candidates, candidates[0].score if candidates else 0,
                        note=f"MetDetPy · 星空区域 {float(np.mean(sky_mask > 0)):.0%}",
                        analysis_width=int(current.shape[1]),
                        analysis_height=int(current.shape[0]), sequence_index=index,
                    )
                gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
                reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
                trails = [(a, b, rank) for a, b, rank in trails
                          if screening_sky_support_valid(sky_distance, a, b)
                          and not screening_ridge_shape(gray, a, b)['reject']]
                core_evidence = {}
                trails = merge_screening_proposals(
                    trails, source_ridge_proposals(gray, reference_gray, sky_mask, neighbors, sky_distance), core_evidence,
                )
                # Always retain the shared model's feature vector. It is used
                # only if the user explicitly labels this exact candidate.
                maps = prepare_ml_maps(current, reference) if trails else None
                measured = []
                # Geometry ranking is only a proposal stage. Classify every
                # bounded detector proposal (at most 72), otherwise a faint
                # meteor behind twelve strong cloud edges never reaches AI.
                for start, end, legacy_score in trails:
                    score, features, classification_start, classification_end = classify_screening_proposal(
                        maps, start, end, legacy_score, model, core_evidence.get((start, end)),
                    )
                    measured.append((
                        int(np.clip(score, 0, 100)), start, end,
                        float(legacy_score), features, classification_start, classification_end,
                    ))
                calibrated = calibrate_secondary_candidate_scores([
                    (score, start, end, legacy_score)
                    for score, start, end, legacy_score, _features, _classification_start, _classification_end in measured
                ])
                candidates = []
                for (score, start, end, legacy_score), measured_item in zip(calibrated, measured):
                    features = measured_item[4]
                    candidates.append(ScreeningCandidate(
                        start, end, int(np.clip(score, 0, 100)), legacy_score=float(legacy_score),
                        features=features.tolist(),
                        classification_start=measured_item[5], classification_end=measured_item[6],
                    ))
                candidates.sort(key=lambda item: item.score, reverse=True)
                top = candidates[0].score if candidates else 0
                sky_fraction = float(np.mean(sky_mask > 0))
                note_parts = [f"星空区域 {sky_fraction:.0%}"]
                if displacement >= 1.2:
                    note_parts.append(f"相邻星点配准 {displacement:.1f}px")
                note = "；".join(note_parts)
                return ScreeningResult(
                    str(path), candidates, top, planes, note=note,
                    analysis_width=int(current.shape[1]),
                    analysis_height=int(current.shape[0]),
                    sequence_index=index,
                )

            try:
                # OpenCV otherwise creates a full CPU-sized worker pool inside
                # every frame. Give each frame one OpenCV thread and parallelize
                # independent frames instead; this provides much higher batch
                # throughput and avoids severe nested-thread oversubscription.
                cv2.setNumThreads(1)
                with (
                    # MSVC vcomp shares its default between threads. Hold its
                    # baseline until both pools drain, so overlapping per-task
                    # scopes cannot restore an unrestricted default mid-decode.
                    # Per-task scopes still cover thread-local OpenMP builds.
                    threadpool_limits(limits=1, user_api="openmp"),
                    ThreadPoolExecutor(max_workers=decode_workers, thread_name_prefix="meteor-decode") as decoder,
                    ThreadPoolExecutor(max_workers=analysis_workers, thread_name_prefix="meteor-analyze") as analyzer,
                ):
                    def neighborhood(index: int) -> list[int]:
                        return list(range(max(0, index - 3), min(len(files), index + 4)))

                    def run_stage(indices: list[int], stage_cache: OrderedDict, loader, precise: bool) -> None:
                        """Bound queued work to one wave plus a small next-wave runway.

                        Each analysis receives an immutable neighborhood snapshot. Its
                        dependencies becoming ready starts work immediately; decoding
                        the next neighborhood overlaps the current analysis wave.
                        """
                        nonlocal first_preview, shape
                        stage = "refine" if precise else "first_pass"
                        decode_pending = {}
                        unavailable = set(failed_paths)
                        completed = 0
                        total = len(indices)
                        for group_start in range(0, total, analysis_workers):
                            core = indices[group_start:group_start + analysis_workers]
                            lookahead = indices[group_start + analysis_workers:
                                                group_start + analysis_workers + decode_workers]
                            required = sorted({other for index in core + lookahead
                                               for other in neighborhood(index)})
                            pinned = {str(files[other]) for other in required}
                            # No worker reads this mutable LRU: snapshots below own
                            # their arrays until the analysis has actually finished.
                            for path_text in list(stage_cache):
                                if path_text not in pinned:
                                    stage_cache.pop(path_text, None)
                            for other in required:
                                path_text = str(files[other])
                                if (path_text not in stage_cache and path_text not in unavailable
                                        and other not in decode_pending):
                                    decode_pending[other] = decoder.submit(
                                        screening_decode_task, loader, other,
                                    )
                            remaining = set(core)
                            running = {}
                            failures = []

                            def inputs_for(index: int) -> dict[str, str]:
                                return {str(files[other]): frame_signatures.get(str(files[other]), "")
                                        if str(files[other]) in stage_cache else ""
                                        for other in neighborhood(index)}

                            def commit(index: int, result, evidence: dict[str, str]) -> None:
                                nonlocal first_preview, shape, completed
                                if result is not None:
                                    results_by_index[index] = result
                                    if precise:
                                        refined_paths.add(str(files[index]))
                                        refine_errors.pop(str(files[index]), None)
                                    else:
                                        first_pass_inputs[str(files[index])] = evidence
                                        shape = stage_cache[str(files[index])].shape[:2]
                                        result.analysis_height, result.analysis_width = map(int, shape)
                                        if first_preview is None:
                                            first_preview = stage_cache[str(files[index])]
                                completed += 1
                                label = "阶段 2/2 · 原始素材精确复核" if precise else (
                                    "阶段 1/2 · 首轮分析" if analysis_mode == "标准两阶段" else "照片分析"
                                )
                                progress = completed / max(1, total) * 99.5 if precise else (
                                    4.0 + (len(results_by_index) + len(failed_paths)) / len(files) * 95.5
                                )
                                self.work_queue.put((
                                    "analysis_progress", generation, source_signature, min(99.5, progress),
                                    f"{label} {completed}/{total}（分析 {analysis_workers} / 解码 {decode_workers} 线程）",
                                ))

                            while remaining or running or failures:
                                if token.cancelled:
                                    # Running analyses can finish valid results. Commit
                                    # these before saving, while cancelling queued work.
                                    for future in decode_pending.values():
                                        future.cancel()
                                    for future in running:
                                        future.cancel()
                                    for future in as_completed(running):
                                        index, snapshot, evidence = running[future]
                                        if future.cancelled():
                                            continue
                                        try:
                                            result = future.result()
                                        except Exception:
                                            continue
                                        if result is not None:
                                            commit(index, result, evidence)
                                    save_checkpoint(stage)
                                    return
                                # Pause new analyses after a native failure until
                                # its parallel wave drains, then retry synchronously.
                                if not failures:
                                    for index in sorted(remaining):
                                        neighbors = neighborhood(index)
                                        if any(other in decode_pending for other in neighbors):
                                            continue
                                        remaining.remove(index)
                                        path_text = str(files[index])
                                        evidence = inputs_for(index)
                                        if path_text not in stage_cache or (precise and not all(evidence.values())):
                                            if precise:
                                                refine_errors[path_text] = "原始素材或相邻帧读取失败；保留首轮结果，待重新复核"
                                            commit(index, None, evidence)
                                            continue
                                        if precise and first_pass_inputs.get(path_text) == evidence:
                                            # Exact pixels for current AND all temporal
                                            # inputs are identical; preserve the result.
                                            commit(index, results_by_index[index], evidence)
                                            continue
                                        snapshot = {str(files[other]): stage_cache[str(files[other])]
                                                    for other in neighbors if str(files[other]) in stage_cache}
                                        running[analyzer.submit(analyze_frame, index, snapshot)] = (index, snapshot, evidence)
                                if failures and not running:
                                    for index, snapshot, evidence, first_error in failures:
                                        if token.cancelled:
                                            break
                                        try:
                                            result = analyze_frame(index, snapshot)
                                        except Exception as retry_error:
                                            path_text = str(files[index])
                                            message = (f"首次：{type(first_error).__name__}: {first_error}\n"
                                                       f"串行重试：{type(retry_error).__name__}: {retry_error}")
                                            if precise:
                                                refine_errors[path_text] = message
                                                result = None
                                            else:
                                                analysis_errors[path_text] = message
                                                result = ScreeningResult(
                                                    path_text, [], 100, 0,
                                                    note="OpenCV 分析失败；已默认保留，必须人工复核",
                                                    sequence_index=index,
                                                )
                                        commit(index, result, evidence)
                                    failures.clear()
                                    continue
                                pending = list(running) + list(decode_pending.values())
                                if not pending:
                                    break
                                done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                                for other, future in list(decode_pending.items()):
                                    if future not in done:
                                        continue
                                    del decode_pending[other]
                                    path_text = str(files[other])
                                    try:
                                        image = future.result()
                                    except Exception as exc:
                                        unavailable.add(path_text)
                                        if precise:
                                            refine_errors[path_text] = f"{type(exc).__name__}: {exc}"
                                        else:
                                            failed_paths.add(path_text)
                                            decode_errors.append((path_text, f"{type(exc).__name__}: {exc}"))
                                        continue
                                    stage_cache[path_text] = image
                                    frame_signatures[path_text] = screening_frame_signature(image)
                                    if precise:
                                        refine_errors.pop(path_text, None)
                                    if not precise and (
                                        analysis_mode == "最高精度" or
                                        (files[other].suffix.lower() not in RAW_SUFFIXES
                                         and proxy_files[other] == files[other])
                                    ):
                                        original_inputs.add(path_text)
                                for future in list(running):
                                    if future not in done:
                                        continue
                                    index, snapshot, evidence = running.pop(future)
                                    try:
                                        result = future.result()
                                    except Exception as exc:
                                        failures.append((index, snapshot, evidence, exc))
                                        continue
                                    commit(index, result, evidence)
                            save_checkpoint(stage)
                            if token.cancelled:
                                for future in decode_pending.values():
                                    future.cancel()
                                return
                        # Only the limited runway can still be pending here.
                        for future in decode_pending.values():
                            future.cancel()

                    if checkpoint_stage not in {"refine", "completed"}:
                        run_stage([
                            index for index in range(len(files))
                            if index not in results_by_index and str(files[index]) not in failed_paths
                        ], cache, load_first_pass, False)
                    if token.cancelled:
                        return
                    if analysis_mode == "标准两阶段" and checkpoint_stage != "completed":
                        candidate_indices = [
                            index for index, result in sorted(results_by_index.items())
                            if (result.candidates or result.plane_count)
                            and str(files[index]) not in refined_paths
                        ]
                        # The original decoder and proxy decoder coincide for these
                        # inputs. All relevant frames must have that source evidence;
                        # a neighboring RAW/proxy prevents this shortcut.
                        duplicate_indices = [
                            index for index in candidate_indices
                            if first_pass_inputs.get(str(files[index]))
                            and all(digest and path in original_inputs
                                    for path, digest in first_pass_inputs[str(files[index])].items())
                        ]
                        for index in duplicate_indices:
                            refined_paths.add(str(files[index]))
                            refine_errors.pop(str(files[index]), None)
                        candidate_indices = [index for index in candidate_indices if index not in duplicate_indices]
                        save_checkpoint("refine")
                        self.work_queue.put((
                            "analysis_progress", generation, source_signature, 0.0,
                            f"阶段 2/2 · 原始素材精确复核 {len(candidate_indices)} 张；"
                            f"相同输入复用 {len(duplicate_indices)} 张（分析 {analysis_workers} / 解码 {decode_workers} 线程）",
                        ))
                        # Reuse original first-pass pixels that are still resident.
                        precise_cache = OrderedDict((path, image) for path, image in cache.items()
                                                    if path in original_inputs)
                        def load_precise(index: int) -> np.ndarray:
                            return screening_preview(files[index])
                        run_stage(candidate_indices, precise_cache, load_precise, True)
                        if token.cancelled:
                            return
            finally:
                cv2.setNumThreads(previous_cv_threads)
            results = [
                results_by_index[index] for index in sorted(results_by_index)
            ]
            while len(cache) > 12:
                cache.popitem(last=False)
            trim_array_cache(cache, self.preview_cache_budget)
            if len(results) < 3:
                raise ValueError(
                    f"可读取的连续照片不足 3 张；发现 {len(files)} 个素材，"
                    f"其中 {len(decode_errors)} 个无法读取"
                )
            first_index = min(results_by_index)
            first_path = results_by_index[first_index].path
            if first_path not in cache and not token.cancelled:
                try:
                    first_preview = load_first_pass(first_index)
                    cache[first_path] = first_preview
                    shape = first_preview.shape[:2]
                except Exception:
                    first_preview = None
            pending_refinement = bool(refine_errors) and analysis_mode == "标准两阶段"
            if pending_refinement:
                # Temporal cleanup removes tracks. Preserve the unfiltered
                # neighbor evidence for a later retry of failed precise frames.
                save_checkpoint("refine")
            if checkpoint_stage != "completed":
                mark_temporal_repeats(results, shape)
            if not pending_refinement:
                save_checkpoint("completed")
            # The UI selects the first result after completion. Keep that proxy
            # ready so completion cannot synchronously decode a large RAW/TIFF
            # on the Tk thread after a long analysis.
            if first_path not in cache and first_preview is not None and not token.cancelled:
                cache[first_path] = first_preview
                cache.move_to_end(first_path)
                trim_array_cache(cache, self.preview_cache_budget)
            if not token.cancelled:
                self.work_queue.put((
                    "analysis_finished", generation, source_signature,
                    results, cache, decode_errors, {
                        "analysis_mode": analysis_mode,
                        "paired_count": sum(
                            source_item.proxy_path != source_item.path for source_item in sources
                        ),
                        "refined_count": len(refined_paths),
                        "analysis_errors": list(analysis_errors.items()),
                        "refine_errors": list(refine_errors.items()),
                    },
                ))
        except Exception as exc:
            import traceback
            if not token.cancelled:
                self.work_queue.put((
                    "analysis_error", generation, source_signature, str(exc), traceback.format_exc()
                ))

    def _automatic_decision(self, result: ScreeningResult) -> bool:
        return result.score >= self._score_cutoff()

    def _score_cutoff(self) -> int:
        return int(np.clip(100 - int(self.sensitivity.get()), 5, 95))

    def _effective_decision(self, result: ScreeningResult) -> bool:
        decision = self.decisions.get(result.path)
        return decision == "accept" if decision else self._automatic_decision(result)

    def _decision_label(self, result: ScreeningResult) -> str:
        manual = self.decisions.get(result.path)
        if self.decision_sources.get(result.path) == "candidate":
            return "候选保留" if manual == "accept" else "候选排除"
        if manual == "accept":
            return "人工保留"
        if manual == "reject":
            return "人工排除"
        return "自动保留" if self._automatic_decision(result) else "自动排除"

    def _decision_tag(self, result: ScreeningResult) -> str:
        if "飞机/卫星" in result.note:
            return "warning"
        manual = self.decisions.get(result.path)
        if self.decision_sources.get(result.path) == "candidate":
            return "candidate_accept" if manual == "accept" else "candidate_reject"
        if manual == "accept":
            return "manual_accept"
        if manual == "reject":
            return "manual_reject"
        return "auto_accept" if self._automatic_decision(result) else "auto_reject"

    def _result_matches_filters(self, result: ScreeningResult) -> bool:
        name_query = self.filter_name.get().strip().casefold()
        if name_query and name_query not in Path(result.path).name.casefold():
            return False
        status_filter = self.filter_status.get()
        if status_filter != "全部状态" and self._decision_label(result) != status_filter:
            return False
        low, high = self._filter_score_bounds()
        if not low <= int(result.score) <= high:
            return False
        label_filter = self.filter_label.get()
        labels = {candidate.label for candidate in result.candidates}
        model_aircraft = any(candidate.model_label == "PLANE/SATELLITE" and not candidate.label
                             for candidate in result.candidates)
        if label_filter == "有候选" and not result.candidates:
            return False
        if label_filter == "无候选" and result.candidates:
            return False
        if label_filter == "未确认候选" and not any(
            not candidate.label for candidate in result.candidates
        ):
            return False
        if label_filter == "已确认流星" and "meteor" not in labels:
            return False
        if label_filter == "已确认误选" and "not_meteor" not in labels:
            return False
        if label_filter == "需人工复核" and not (
            "复核" in result.note or "分析失败" in result.note or model_aircraft
        ):
            return False
        if label_filter == "飞机/卫星" and "飞机/卫星" not in result.note and not model_aircraft:
            return False
        return True

    def _filter_score_bounds(self) -> tuple[int, int]:
        try:
            first = int(self.filter_score_min.get())
            second = int(self.filter_score_max.get())
        except (TypeError, ValueError, tk.TclError):
            first, second = 0, 100
        return tuple(sorted((
            int(np.clip(first, 0, 100)),
            int(np.clip(second, 0, 100)),
        )))

    def _filters_changed(self, *_args) -> None:
        if self._restoring_autosave:
            return
        if self.filter_after_id is not None:
            try:
                self.after_cancel(self.filter_after_id)
            except tk.TclError:
                pass
        self.filter_after_id = self.after(120, self._apply_filters)

    def _reset_filters(self) -> None:
        self.filter_name.set("")
        self.filter_status.set("全部状态")
        self.filter_label.set("全部标签")
        self.filter_score_min.set(0)
        self.filter_score_max.set(100)
        if self.filter_after_id is not None:
            try:
                self.after_cancel(self.filter_after_id)
            except tk.TclError:
                pass
            self.filter_after_id = None
        self._apply_filters()

    def _apply_filters(self, preserve_selection: bool = True) -> None:
        self.filter_after_id = None
        selected_path = None
        selected_index = None
        selection = self.tree.selection()
        if preserve_selection and selection:
            index = int(selection[0])
            if 0 <= index < len(self.results):
                selected_path = self.results[index].path
                selected_index = index
        if preserve_selection and selected_path is None:
            selected_path = self.preview_path
            selected_index = next(
                (i for i, item in enumerate(self.results) if item.path == selected_path), None,
            )
        indices = [
            index for index, result in enumerate(self.results)
            if self._result_matches_filters(result)
        ]
        self.filtered_result_indices = indices
        unchanged_rows = tuple(self.tree.get_children()) == tuple(map(str, indices))
        if not unchanged_rows:
            self.tree.delete(*self.tree.get_children())
        for index in indices:
            result = self.results[index]
            row = dict(text=Path(result.path).name,
                values=(
                    self._decision_label(result), result.score,
                    len(result.candidates), result.note or "—",
                ),
                tags=(self._decision_tag(result),),
            )
            if unchanged_rows:
                self.tree.item(str(index), **row)
            else:
                self.tree.insert("", "end", iid=str(index), **row)
        fallback = indices[0] if indices else None
        if selected_index is not None and indices:
            fallback = next(
                (i for i in indices if i > selected_index), indices[-1],
            )
        chosen = next(
            (index for index in indices if self.results[index].path == selected_path),
            fallback,
        )
        if chosen is not None:
            iid = str(chosen)
            if self.tree.selection() != (iid,):
                self.tree.selection_set(iid)
            self.tree.focus(iid)
            self.tree.see(iid)
        else:
            self.preview_path = None
            self.preview_render_rgb = None
            self.preview_photo = None
            self.canvas.delete("all")
            self.candidate_status.set("当前筛选条件下没有照片。")
        self.filter_summary.set(f"显示 {len(indices)}/{len(self.results)}")
        kept = sum(self._effective_decision(item) for item in self.results)
        manual = sum(
            self.decision_sources.get(path, "manual") == "manual"
            for path in self.decisions
        )
        linked = sum(
            self.decision_sources.get(path) == "candidate" for path in self.decisions
        )
        exact = sum(
            candidate.label in {"meteor", "not_meteor"}
            for item in self.results for candidate in item.candidates
        )
        self.summary.set(
            f"显示 {len(indices)}/{len(self.results)} · 保留 {kept} · "
            f"照片手动 {manual} · 候选联动 {linked} · 候选确认 {exact}"
        )
        self._schedule_autosave()

    def _refresh_tree(self, preserve_selection: bool = True) -> None:
        self._apply_filters(preserve_selection)

    def _visible_preview_paths(self) -> list[str]:
        indices = self.filtered_result_indices
        if not indices and self.results:
            return []
        return [self.results[index].path for index in indices]

    def _sensitivity_changed(self, _value=None) -> None:
        value = int(self.sensitivity.get())
        if value < 30:
            self.sensitivity_hint.set("严格 · 误选更少")
        elif value > 60:
            self.sensitivity_hint.set("宽松 · 尽量不漏")
        else:
            self.sensitivity_hint.set("标准 · 平衡漏检和误选")
        if self.results and getattr(self,'_sensitivity_refresh_after',None) is None:
            self._sensitivity_refresh_after=self.after(45,self._refresh_sensitivity_results)
        self._schedule_autosave()

    def _refresh_sensitivity_results(self):
        self._sensitivity_refresh_after=None
        self._refresh_tree()
        self._show_selected()

    def _selected_result(self) -> ScreeningResult | None:
        selection = self.tree.selection()
        if not selection:
            return None
        index = int(selection[0])
        return self.results[index] if 0 <= index < len(self.results) else None

    def _store_proxy_preview(self, path: str, image: np.ndarray) -> None:
        display_cache = getattr(self, "display_preview_cache", None)
        if display_cache is not None:
            display_cache[path] = image
            display_cache.move_to_end(path)
            trim_array_cache(display_cache, self.preview_cache_budget)
            # Preserve any analysis frame already loaded. Its pixel policy and
            # coordinate dimensions belong to detection, not display rendering.
            if path in self.preview_cache:
                return
        previous = self.preview_cache.pop(path, None)
        if previous is not None:
            self.preview_cache_bytes -= int(previous.nbytes)
        self.preview_cache[path] = image
        self.preview_cache_bytes += int(image.nbytes)
        self.preview_cache.move_to_end(path)
        while self.preview_cache_bytes > self.preview_cache_budget and len(self.preview_cache) > 1:
            _old_path, removed = self.preview_cache.popitem(last=False)
            self.preview_cache_bytes -= int(removed.nbytes)

    def _store_full_preview(self, path: str, image: np.ndarray) -> None:
        previous = self.full_preview_cache.pop(path, None)
        if previous is not None:
            self.full_preview_cache_bytes -= int(previous.nbytes)
        self.full_preview_cache[path] = image
        self.full_preview_cache_bytes += int(image.nbytes)
        self.full_preview_cache.move_to_end(path)
        protected = set(self.full_preview_window_paths)
        while (
            self.full_preview_cache_bytes > self.full_preview_cache_budget
            and len(self.full_preview_cache) > 1
        ):
            removable = [
                cached for cached in self.full_preview_cache
                if cached != self.preview_path and cached not in protected
            ]
            if not removable:
                removable = [
                    cached for cached in reversed(self.full_preview_window_paths)
                    if cached in self.full_preview_cache and cached != self.preview_path
                ]
            if not removable:
                break
            removed = self.full_preview_cache.pop(removable[0])
            self.full_preview_cache_bytes -= int(removed.nbytes)

    def _show_selected(self, _event=None) -> None:
        selection = self.tree.selection()
        if selection:
            # Scroll first, before cache lookup/RAW decoding, so keyboard review
            # never outruns the visible list position.
            keep_tree_row_in_navigation_runway(self.tree, selection[0])
        result = self._selected_result()
        if result is None:
            return
        if self.preview_path != result.path:
            self.preview_path = result.path
            self.preview_zoom = 1.0
            self.preview_pan_x = self.preview_pan_y = 0.0
            self.manual_mark_mode = False
            self.manual_mark_start = None
            self.manual_mark_label.set("手动标记漏检流星")
            if result.candidates:
                self.active_candidates.setdefault(result.path, 0)
        display_cache = getattr(self, "display_preview_cache", self.preview_cache)
        image = display_cache.get(result.path)
        self._ensure_proxy_previews()
        if image is None:
            self.canvas.delete("candidate-overlay")
            # Keep the last fully rendered frame until the newly selected one
            # is ready. Clearing the canvas here produced a black flash every
            # time keyboard navigation outran RAW/TIFF decoding. Canvas-to-image
            # editing is already guarded by the selected frame's missing cache,
            # so the retained pixels are display-only and cannot be written to
            # the wrong photo.
            suffix = "（暂时保留上一张画面）" if self.preview_render_rgb is not None else ""
            self.status.set(
                f"正在后台读取预览：{Path(result.path).name}…{suffix}"
            )
            return
        display_cache.move_to_end(result.path)
        self._rebuild_preview_overlay()

    def _ensure_proxy_previews(self) -> None:
        current = self.preview_path
        if not current:
            return
        paths = self._visible_preview_paths()
        suffix = Path(current).suffix.lower()
        # Embedded RAW previews and JPEGs are cheap enough for a broad
        # navigation runway. TIFF must be fully read before downscaling, so a
        # smaller window avoids speculative I/O overwhelming foreground work.
        radius = 4 if suffix in {".tif", ".tiff"} else 8
        window = preview_window(paths, current, radius)
        missing = [
            path for path in window
            if path not in getattr(self, "display_preview_cache", self.preview_cache)
        ]
        if not missing:
            return
        if (
            self.proxy_preview_active_path == current
            and all(path in self.proxy_preview_loading for path in missing)
        ):
            return
        self.proxy_preview_active_path = current
        self.proxy_preview_loading = set(missing)
        generation = self.analysis_generation
        source_signature = str(Path(self.source_dir.get().strip()).expanduser())

        def worker(token: CancellationToken):
            for path in missing:
                if token.cancelled:
                    break
                try:
                    image = screening_fast_preview(Path(path), 1400)
                except Exception as exc:
                    self.work_queue.put((
                        "proxy_preview_error", generation, source_signature, path, str(exc),
                    ))
                    continue
                # The completed decode is still useful if navigation changed
                # while LibRaw was inside a non-interruptible native call.
                self.work_queue.put((
                    "proxy_preview", generation, source_signature, path, image,
                ))
            return None

        self.background_tasks.submit(
            "proxy_preview", worker, replace=True, retain_current=False,
        )

    def _original_preview_changed(self) -> None:
        if self.use_original_preview.get():
            self._ensure_original_preview()
        self._rebuild_preview_overlay()
        self._schedule_autosave()

    def _candidate_marks_changed(self) -> None:
        self._rebuild_preview_overlay()
        self._schedule_autosave()

    def _ensure_original_preview(self) -> None:
        current = self.preview_path
        if not current:
            return
        paths = self._visible_preview_paths()
        current_image = self.full_preview_cache.get(current)
        estimated_bytes = (
            int(current_image.nbytes) if current_image is not None else 128 << 20
        )
        capacity = int(np.clip(
            self.full_preview_cache_budget // max(1, estimated_bytes), 3, 65,
        ))
        # Preload a wide navigation runway on high-memory machines. Completed
        # frames remain in the larger LRU beyond this window, so reviewing a
        # sequence back and forth normally becomes entirely memory-backed.
        radius = max(1, min(12, (capacity - 1) // 2))
        window = preview_window(paths, current, radius)
        missing = [path for path in window if path not in self.full_preview_cache]
        self.full_preview_window_paths = window
        if not missing:
            return
        if (
            self.full_preview_active_path == current
            and all(path in self.full_preview_loading for path in missing)
        ):
            return
        self.full_preview_active_path = current
        self.full_preview_loading = set(missing)
        self.status.set(f"正在读取原图精细预览：{Path(current).name}…")
        generation = self.analysis_generation
        source_signature = str(Path(self.source_dir.get().strip()).expanduser())

        def worker(token: CancellationToken):
            for path in missing:
                if token.cancelled:
                    break
                try:
                    reference = getattr(self, "display_preview_cache", {}).get(path)
                    image = screening_decode_task(read_screening_display_image, Path(path), reference)
                except Exception as exc:
                    self.work_queue.put((
                        "full_preview_error", generation, source_signature, path, str(exc),
                    ))
                    continue
                self.work_queue.put((
                    "full_preview", generation, source_signature, path, image,
                ))
            return None

        self.background_tasks.submit(
            "full_preview", worker, replace=True, retain_current=False,
        )

    def _source_preview(self) -> np.ndarray | None:
        if not self.preview_path:
            return None
        if self.use_original_preview.get():
            original = self.full_preview_cache.get(self.preview_path)
            if original is not None:
                self.full_preview_cache.move_to_end(self.preview_path)
                return original
            self._ensure_original_preview()
        return getattr(self, "display_preview_cache", self.preview_cache).get(self.preview_path)

    @staticmethod
    def _draw_candidate_marker(
        canvas, start: np.ndarray, end: np.ndarray, score: int, color: str,
        active: bool, selected: bool = False, candidate_index: int | None = None,
        label_side: float = 1.0, show_score: bool = True,
    ) -> None:
        direction = end - start
        length = float(np.linalg.norm(direction))
        if length < 2:
            return
        normal = np.asarray((-direction[1], direction[0]), np.float32) / length
        unit = direction / length
        # All decoration is in canvas pixels; image zoom only moves endpoints.
        # Leave the core and the endpoints themselves completely unobscured.
        guide_color = "#70cbd9" if selected else color
        thickness = 1.5 if active or selected else 1
        tick = min(10.0, length * 0.35)
        tags = ("candidate-overlay", f"candidate:{candidate_index}")
        for sign in (-1.0, 1.0):
            a, b = start + normal * 8 * sign, end + normal * 8 * sign
            segments = [(a, b)] if active else [(a, a + unit * tick), (b - unit * tick, b)]
            for p1, p2 in segments:
                canvas.create_line(*p1, *p2, fill=guide_color, width=thickness,
                                   tags=tags)
        if active and show_score:
            label_point = (start + end) * 0.5 + normal * 22 * label_side
            canvas.create_text(*label_point, text=str(score), fill=guide_color,
                               font=("TkDefaultFont", -11), tags=tags)

    def _candidate_coordinate_size(self, result: ScreeningResult) -> tuple[int, int]:
        width, height = result.analysis_width, result.analysis_height
        if width > 0 and height > 0:
            return width, height
        analysis = self.preview_cache.get(result.path)
        if analysis is not None:
            return analysis.shape[1], analysis.shape[0]
        return self.preview_render_rgb.shape[1], self.preview_render_rgb.shape[0]

    def _candidate_canvas_points(self, candidate: ScreeningCandidate, result: ScreeningResult,
                                 geometry) -> tuple[np.ndarray, np.ndarray]:
        width, height = self._candidate_coordinate_size(result)
        scale, left, top, _cw, _ch = geometry
        shown_height, shown_width = self.preview_render_rgb.shape[:2]
        factor = np.asarray((shown_width * scale / width, shown_height * scale / height))
        origin = np.asarray((left, top))
        return (np.asarray(candidate.start) * factor + origin,
                np.asarray(candidate.end) * factor + origin)

    def _render_candidate_overlay(self) -> None:
        self.canvas.delete("candidate-overlay")
        result = self._selected_result()
        geometry = self._view_geometry()
        if (result is None or result.path != self.preview_path or geometry is None
                or self._source_preview() is not self.preview_render_rgb
                or not self.show_candidate_marks.get() or self.candidate_marks_temporarily_hidden):
            return
        active_index = self.active_candidates.get(result.path, 0)
        selected_indices = self.selected_candidates.get(result.path, set())
        projected = [self._candidate_canvas_points(c, result, geometry) for c in result.candidates]
        for index, candidate in enumerate(result.candidates):
            active = index == active_index
            color = ("#63b879" if candidate.label == "meteor" else
                     "#b57670" if candidate.label == "not_meteor" else
                     "#87919a" if candidate.score < 20 else "#b9a16c")
            start, end = projected[index]
            label_side = 1.0
            show_score = True
            length = float(np.linalg.norm(end - start))
            if active and length >= 2 and len(projected) > 1:
                delta = end - start
                normal = np.asarray((-delta[1], delta[0])) / length
                midpoint = (start + end) * 0.5
                clearance = [min(self._point_segment_distance(midpoint + normal * 22 * side, a, b)
                                 for j, (a, b) in enumerate(projected) if j != index)
                             for side in (1.0, -1.0)]
                if clearance[0] < 20 and clearance[1] > clearance[0]:
                    label_side = -1.0
                show_score = max(clearance) >= 20
            self._draw_candidate_marker(self.canvas, start, end, candidate.score, color,
                                        active, index in selected_indices, candidate_index=index,
                                        label_side=label_side, show_score=show_score)
        if self.manual_mark_start is not None:
            anchor = ScreeningCandidate(self.manual_mark_start, self.manual_mark_start, 100)
            point, _end = self._candidate_canvas_points(anchor, result, geometry)
            self.canvas.create_oval(point[0] - 5, point[1] - 5, point[0] + 5, point[1] + 5,
                                    outline="#70cbd9", width=1.5, tags="candidate-overlay")

    def _rebuild_preview_overlay(self) -> None:
        source = self._source_preview()
        result = self._selected_result()
        if source is None or result is None:
            return
        if result.path != self.preview_path:
            self._show_selected()
            return
        active_index = self.active_candidates.get(result.path, 0)
        selected_indices = self.selected_candidates.get(result.path, set())
        if self.preview_render_rgb is source and getattr(self, "preview_render_path", None) == result.path:
            self._render_candidate_overlay()
        else:
            self.preview_render_rgb = source
            self.preview_render_path = result.path
            self._render_canvas()
        if result.candidates and 0 <= active_index < len(result.candidates):
            candidate = result.candidates[active_index]
            if candidate.label == "meteor":
                state = "已确认是流星"
            elif candidate.label == "not_meteor":
                state = "已确认是误选"
            elif candidate.score < 20:
                state = "低置信候选，并非已确认流星"
            elif candidate.model_label == "PLANE/SATELLITE":
                state = "模型倾向飞机／卫星，待复核"
            else:
                state = "未确认候选，并非已确认流星"
            selected_note = (
                f" · 已选择 {len(selected_indices)} 条" if selected_indices else ""
            )
            self.candidate_status.set(
                f"第 {active_index + 1}/{len(result.candidates)} 条 · "
                f"候选分数 {candidate.score} · {state}{selected_note}"
            )
        else:
            self.candidate_status.set("没有自动候选；可用“手动标记漏检流星”补充。")
        if self.use_original_preview.get() and result.path in self.full_preview_cache:
            quality = f"原图 {source.shape[1]}×{source.shape[0]}"
        elif self.use_original_preview.get():
            quality = "原图载入中（暂显快速预览）"
        else:
            quality = "快速预览"
        self.status.set(
            f"{Path(result.path).name} · {self._decision_label(result)} · "
            f"{quality} · 候选分数 {result.score}"
        )

    def _view_geometry(self) -> tuple[float, float, float, int, int] | None:
        if self.preview_render_rgb is None:
            return None
        height, width = self.preview_render_rgb.shape[:2]
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        fit = min(canvas_width / max(1, width), canvas_height / max(1, height))
        scale = max(0.01, fit * self.preview_zoom)
        scaled_width, scaled_height = width * scale, height * scale
        max_pan_x = max(0.0, (scaled_width - canvas_width) * 0.5)
        max_pan_y = max(0.0, (scaled_height - canvas_height) * 0.5)
        self.preview_pan_x = float(np.clip(self.preview_pan_x, -max_pan_x, max_pan_x))
        self.preview_pan_y = float(np.clip(self.preview_pan_y, -max_pan_y, max_pan_y))
        left = canvas_width * 0.5 + self.preview_pan_x - scaled_width * 0.5
        top = canvas_height * 0.5 + self.preview_pan_y - scaled_height * 0.5
        return scale, left, top, canvas_width, canvas_height

    def _render_canvas(self) -> None:
        geometry = self._view_geometry()
        if geometry is None or self.preview_render_rgb is None:
            return
        scale, left, top, canvas_width, canvas_height = geometry
        height, width = self.preview_render_rgb.shape[:2]
        x0 = int(np.clip(np.floor((0.0 - left) / scale), 0, width - 1))
        y0 = int(np.clip(np.floor((0.0 - top) / scale), 0, height - 1))
        x1 = int(np.clip(np.ceil((canvas_width - left) / scale), x0 + 1, width))
        y1 = int(np.clip(np.ceil((canvas_height - top) / scale), y0 + 1, height))
        crop = self.preview_render_rgb[y0:y1, x0:x1]
        draw_width = max(1, round((x1 - x0) * scale))
        draw_height = max(1, round((y1 - y0) * scale))
        interpolation = cv2.INTER_NEAREST if scale >= 1.0 else cv2.INTER_AREA
        shown = cv2.resize(crop, (draw_width, draw_height), interpolation=interpolation)
        self.preview_photo = ImageTk.PhotoImage(Image.fromarray(shown))
        self.canvas.delete("all")
        self.canvas.create_image(left + x0 * scale, top + y0 * scale, image=self.preview_photo, anchor="nw")
        self._render_candidate_overlay()

    def _canvas_configured(self, _event=None) -> None:
        if self.preview_resize_after is not None:
            try:
                self.after_cancel(self.preview_resize_after)
            except tk.TclError:
                pass
        self.preview_resize_after = self.after(30, self._finish_canvas_resize)

    def _finish_canvas_resize(self) -> None:
        self.preview_resize_after = None
        self._render_canvas()

    def _fit_preview(self) -> None:
        self.preview_zoom = 1.0
        self.preview_pan_x = self.preview_pan_y = 0.0
        self._render_canvas()

    def _actual_size_preview(self) -> None:
        source = self._source_preview()
        if source is None:
            return
        self.canvas.update_idletasks()
        fit = min(
            max(1, self.canvas.winfo_width()) / source.shape[1],
            max(1, self.canvas.winfo_height()) / source.shape[0],
        )
        self.preview_zoom = float(np.clip(1.0 / max(fit, 1e-6), 1.0, 16.0))
        self.preview_pan_x = self.preview_pan_y = 0.0
        self._render_canvas()

    def _canvas_wheel(self, event, direction: int | None = None):
        if self.preview_render_rgb is None:
            return "break"
        if direction is None:
            direction = 1 if event.delta > 0 else -1
        old_geometry = self._view_geometry()
        if old_geometry is None:
            return "break"
        factor = 1.18 if direction > 0 else 1.0 / 1.18
        old_zoom = self.preview_zoom
        self.preview_zoom = float(np.clip(old_zoom * factor, 1.0, 16.0))
        actual_factor = self.preview_zoom / max(old_zoom, 1e-6)
        canvas_width = max(1, self.canvas.winfo_width())
        canvas_height = max(1, self.canvas.winfo_height())
        old_center_x = canvas_width * 0.5 + self.preview_pan_x
        old_center_y = canvas_height * 0.5 + self.preview_pan_y
        new_center_x = event.x - (event.x - old_center_x) * actual_factor
        new_center_y = event.y - (event.y - old_center_y) * actual_factor
        self.preview_pan_x = new_center_x - canvas_width * 0.5
        self.preview_pan_y = new_center_y - canvas_height * 0.5
        self._render_canvas()
        return "break"

    def _canvas_to_image(self, x: float, y: float) -> tuple[int, int] | None:
        geometry = self._view_geometry()
        source = self._source_preview()
        result = self._selected_result()
        if (geometry is None or source is None or result is None or result.path != self.preview_path
                or source is not self.preview_render_rgb):
            return None
        width, height = self._candidate_coordinate_size(result)
        scale, left, top, _cw, _ch = geometry
        ix = int(round((x - left) / scale))
        iy = int(round((y - top) / scale))
        if 0 <= ix < source.shape[1] and 0 <= iy < source.shape[0]:
            return (
                int(np.clip(round(ix * width / source.shape[1]), 0, width - 1)),
                int(np.clip(round(iy * height / source.shape[0]), 0, height - 1)),
            )
        return None

    def _canvas_press(self, event) -> None:
        self.canvas.focus_set()
        self.preview_drag_start = (event.x, event.y)
        self.preview_drag_origin = (self.preview_pan_x, self.preview_pan_y)
        self.preview_dragged = False

    def _canvas_drag(self, event) -> None:
        if self.preview_drag_start is None or self.preview_drag_origin is None:
            return
        dx = event.x - self.preview_drag_start[0]
        dy = event.y - self.preview_drag_start[1]
        if abs(dx) + abs(dy) >= 4:
            self.preview_dragged = True
        if self.preview_zoom > 1.0:
            self.preview_pan_x = self.preview_drag_origin[0] + dx
            self.preview_pan_y = self.preview_drag_origin[1] + dy
            self._render_canvas()

    @staticmethod
    def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
        delta = end - start
        denominator = float(np.dot(delta, delta))
        if denominator <= 1e-6:
            return float(np.linalg.norm(point - start))
        amount = float(np.clip(np.dot(point - start, delta) / denominator, 0.0, 1.0))
        return float(np.linalg.norm(point - (start + amount * delta)))

    def _canvas_release(self, event) -> None:
        dragged = self.preview_dragged
        self.preview_drag_start = None
        self.preview_drag_origin = None
        self.preview_dragged = False
        if dragged:
            return
        result = self._selected_result()
        if result is None or result.path != self.preview_path:
            return
        if self.manual_mark_mode:
            point = self._canvas_to_image(event.x, event.y)
            if point is None:
                return
            if self.manual_mark_start is None:
                self.manual_mark_start = point
                self.manual_mark_label.set("点击流星终点（Esc取消）")
            else:
                if np.hypot(point[0] - self.manual_mark_start[0], point[1] - self.manual_mark_start[1]) >= 6:
                    result.candidates.append(ScreeningCandidate(
                        self.manual_mark_start, point, 100, legacy_score=100.0,
                        label="meteor", manual=True,
                    ))
                    result.score = max(result.score, 100)
                    self.active_candidates[result.path] = len(result.candidates) - 1
                    self.selected_candidates[result.path] = {
                        len(result.candidates) - 1
                    }
                    self._sync_photo_decision_from_candidates(result)
                    self._record_screening_diagnostic(
                        result, len(result.candidates) - 1,
                        "false_negative_manual_mark",
                    )
                self.manual_mark_mode = False
                self.manual_mark_start = None
                self.manual_mark_label.set("手动标记漏检流星")
                self._refresh_tree()
                self._schedule_autosave()
            self._rebuild_preview_overlay()
            return
        if not result.candidates:
            return
        geometry = self._view_geometry()
        if geometry is None or self._source_preview() is not self.preview_render_rgb:
            return
        image_point = np.asarray((event.x, event.y), np.float32)
        distances = [
            self._point_segment_distance(
                image_point, *self._candidate_canvas_points(candidate, result, geometry)
            ) for candidate in result.candidates
        ]
        nearest = int(np.argmin(distances))
        # A click on a real core belongs to that track, even if another
        # candidate's text/guide overlaps it.
        index = nearest if distances[nearest] <= 6.0 else None
        items = () if index is not None else self.canvas.find_overlapping(
            event.x - 1, event.y - 1, event.x + 1, event.y + 1)
        for item in reversed(items):
            for tag in self.canvas.gettags(item):
                if tag.startswith("candidate:"):
                    value = tag.partition(":")[2]
                    if value.isdigit() and 0 <= int(value) < len(result.candidates):
                        index = int(value)
                        break
            if index is not None:
                break
        if index is None:
            if self._canvas_to_image(event.x, event.y) is None or geometry is None:
                return
            index = nearest
            if distances[index] > 18.0:
                return
        if index is not None:
            self.active_candidates[result.path] = index
            selected = self.selected_candidates.setdefault(result.path, set())
            if self.candidate_multi_select_mode.get():
                if index in selected:
                    selected.remove(index)
                else:
                    selected.add(index)
                if not selected:
                    self.selected_candidates.pop(result.path, None)
            else:
                self.selected_candidates[result.path] = {index}
            self._rebuild_preview_overlay()

    def _toggle_manual_mark(self) -> None:
        self.manual_mark_mode = not self.manual_mark_mode
        self.manual_mark_start = None
        self.manual_mark_label.set("点击流星起点" if self.manual_mark_mode else "手动标记漏检流星")
        self._rebuild_preview_overlay()

    def _cancel_manual_mark(self, _event=None) -> None:
        if not self.manual_mark_mode and self.manual_mark_start is None:
            return
        self.manual_mark_mode = False
        self.manual_mark_start = None
        self.manual_mark_label.set("手动标记漏检流星")
        self._rebuild_preview_overlay()

    def _active_candidate(self) -> ScreeningCandidate | None:
        result = self._selected_result()
        if result is None or not result.candidates:
            return None
        index = self.active_candidates.get(result.path, 0)
        return result.candidates[index] if 0 <= index < len(result.candidates) else None

    def _candidate_indices_for_action(self, result: ScreeningResult) -> list[int]:
        selected = sorted(
            index for index in self.selected_candidates.get(result.path, set())
            if 0 <= index < len(result.candidates)
        )
        if selected:
            return selected
        active = self.active_candidates.get(result.path, 0)
        return [active] if 0 <= active < len(result.candidates) else []

    def _candidate_selection_mode_changed(self) -> None:
        if not self.candidate_multi_select_mode.get():
            result = self._selected_result()
            if result is not None:
                selected = self.selected_candidates.get(result.path, set())
                if len(selected) > 1:
                    active = self.active_candidates.get(result.path, min(selected))
                    self.selected_candidates[result.path] = {
                        active if active in selected else min(selected)
                    }
        self._rebuild_preview_overlay()

    def _select_all_candidates(self) -> None:
        result = self._selected_result()
        if result is None or not result.candidates:
            return
        self.selected_candidates[result.path] = set(range(len(result.candidates)))
        self.active_candidates[result.path] = 0
        self.candidate_multi_select_mode.set(True)
        self._rebuild_preview_overlay()

    @staticmethod
    def _recalculate_candidate_score(result: ScreeningResult) -> None:
        score = max((candidate.score for candidate in result.candidates), default=0)
        result.score = int(np.clip(score, 0, 100))

    def _remove_candidate_indices(
        self, result: ScreeningResult, indices: set[int],
    ) -> int:
        valid = {
            index for index in indices if 0 <= index < len(result.candidates)
        }
        if not valid:
            return 0
        result.candidates[:] = [
            candidate for index, candidate in enumerate(result.candidates)
            if index not in valid
        ]
        self.selected_candidates.pop(result.path, None)
        if result.candidates:
            self.active_candidates[result.path] = 0
        else:
            self.active_candidates.pop(result.path, None)
        self._recalculate_candidate_score(result)
        self._sync_photo_decision_from_candidates(result)
        return len(valid)

    def _finish_candidate_removal(self, result: ScreeningResult, removed: int) -> None:
        if not removed:
            return
        self._refresh_tree()
        self._show_selected()
        self._schedule_autosave()
        self.status.set(
            f"已从 {Path(result.path).name} 清除 {removed} 条候选；原始照片未修改"
        )

    def _remove_selected_candidates(self, _event=None):
        result = self._selected_result()
        if result is None:
            return "break"
        selected = self.selected_candidates.get(result.path, set())
        if not selected:
            messagebox.showinfo(
                "清除候选", "请先点击候选，或使用“全选”。", parent=self,
            )
            return "break"
        removed = self._remove_candidate_indices(result, set(selected))
        self._finish_candidate_removal(result, removed)
        return "break"

    def _remove_all_candidates(self) -> None:
        result = self._selected_result()
        if result is None or not result.candidates:
            return
        removed = self._remove_candidate_indices(
            result, set(range(len(result.candidates))),
        )
        self._finish_candidate_removal(result, removed)

    def _sync_photo_decision_from_candidates(self, result: ScreeningResult) -> None:
        labels = [candidate.label for candidate in result.candidates]
        if any(label == "meteor" for label in labels):
            self.decisions[result.path] = "accept"
            self.decision_sources[result.path] = "candidate"
        elif labels and all(label == "not_meteor" for label in labels):
            self.decisions[result.path] = "reject"
            self.decision_sources[result.path] = "candidate"
        elif self.decision_sources.get(result.path) == "candidate":
            self.decisions.pop(result.path, None)
            self.decision_sources.pop(result.path, None)

    def _label_candidate(self, label: str) -> None:
        result = self._selected_result()
        if result is None:
            return
        indices = self._candidate_indices_for_action(result)
        if not indices:
            messagebox.showinfo("候选确认", "请先在预览中点击一条候选标记", parent=self)
            return
        for index in indices:
            result.candidates[index].label = label
            if label == "not_meteor":
                self._record_screening_diagnostic(
                    result, index, "false_positive_rejected_candidate",
                )
            elif label == "meteor" and result.candidates[index].score < self._score_cutoff():
                self._record_screening_diagnostic(
                    result, index, "false_negative_under_ranked_candidate",
                )
        self._sync_photo_decision_from_candidates(result)
        self._refresh_tree()
        self._show_selected()
        self._schedule_autosave()
        action = {
            "meteor": "标记为流星",
            "not_meteor": "标记为误选",
            "": "清除判断（候选仍保留）",
        }[label]
        self.status.set(f"已对 {len(indices)} 条候选执行：{action}")

    def _record_screening_diagnostic(
        self, result: ScreeningResult, candidate_index: int, error_type: str,
    ) -> Path | None:
        """Persist enough state for a developer to reproduce one wrong decision."""
        try:
            candidate = result.candidates[candidate_index]
            result_index = next(
                (index for index, item in enumerate(self.results) if item.path == result.path),
                -1,
            )
            neighbor_paths = []
            if result_index >= 0:
                neighbor_paths = [
                    str(self.files[index])
                    for index in range(
                        max(0, result_index - 3), min(len(self.files), result_index + 4),
                    )
                    if index != result_index
                ]
            recorded_at = datetime.now().isoformat(timespec="milliseconds")
            feature_values = [float(value) for value in candidate.features]
            named_features = {
                name: feature_values[index]
                for index, name in enumerate(ML_FEATURE_NAMES)
                if index < len(feature_values)
            }
            event_identity = (
                f"{recorded_at}|{error_type}|{result.path}|{candidate_index}|"
                f"{candidate.start}|{candidate.end}"
            )
            record = {
                "id": hashlib.sha256(event_identity.encode("utf-8")).hexdigest(),
                "recorded_at": recorded_at,
                "error_type": error_type,
                "suspected_stage": (
                    "candidate_generation"
                    if error_type == "false_negative_manual_mark"
                    else "candidate_ranking_or_suppression"
                    if error_type == "false_negative_under_ranked_candidate"
                    else "candidate_generation_or_classification"
                ),
                "algorithm_version": SCREENING_ALGORITHM_VERSION,
                "analysis_mode": self.analysis_mode.get(),
                "sensitivity": int(self.sensitivity.get()),
                "score_cutoff": int(self._score_cutoff()),
                "source_path": result.path,
                "neighbor_paths": neighbor_paths,
                "source_files_are_read_only_references": True,
                "result_snapshot": {
                    "score": int(result.score),
                    "plane_count": int(result.plane_count),
                    "temporal_hits": int(result.temporal_hits),
                    "note": result.note,
                },
                "reviewed_candidate": {
                    "candidate_index": int(candidate_index),
                    "start": list(candidate.start),
                    "end": list(candidate.end),
                    "classification_start": (list(candidate.classification_start)
                                             if candidate.classification_start is not None else None),
                    "classification_end": (list(candidate.classification_end)
                                           if candidate.classification_end is not None else None),
                    "score": int(candidate.score),
                    "legacy_score": float(candidate.legacy_score),
                    "manual": bool(candidate.manual),
                    "user_label": candidate.label,
                    "features": feature_values,
                    "named_features": named_features,
                },
                "all_candidates": [asdict(item) for item in result.candidates],
            }
            return save_screening_diagnostic_event(record)
        except Exception as exc:
            append_runtime_log("保存筛选误判诊断记录失败", str(exc))
            return None

    def _open_diagnostic_folder(self) -> None:
        path = screening_diagnostics_file_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        open_folder(path.parent)
        self.status.set(f"误判诊断记录：{path}")

    def _hide_candidate_marks(self, _event=None):
        if not self.candidate_marks_temporarily_hidden:
            self.candidate_marks_temporarily_hidden = True
            self._rebuild_preview_overlay()

    def _show_candidate_marks(self, _event=None):
        if self.candidate_marks_temporarily_hidden:
            self.candidate_marks_temporarily_hidden = False
            self._rebuild_preview_overlay()

    def _set_decision(self, value: str | None) -> None:
        result = self._selected_result()
        if result is None:
            return
        if value is None:
            self.decisions.pop(result.path, None)
            self.decision_sources.pop(result.path, None)
        else:
            self.decisions[result.path] = value
            self.decision_sources[result.path] = "manual"
        self._refresh_tree()
        self._show_selected()
        self._schedule_autosave()

    def accept_selected(self) -> None:
        self._set_decision("accept")

    def reject_selected(self) -> None:
        self._set_decision("reject")

    def reset_selected(self) -> None:
        self._set_decision(None)

    def copy_selected(self) -> None:
        if self.export_running:
            self.status.set("导出任务正在运行，请等待完成")
            return
        if not self.results:
            messagebox.showwarning("流星批量筛选", "请先完成分析", parent=self)
            return
        source = Path(self.source_dir.get().strip()).expanduser()
        output_text = self.output_dir.get().strip()
        output = (
            Path(output_text).expanduser()
            if output_text else source / "MeteorStudio_Output"
        )
        if not output_text:
            self.output_dir.set(str(output))
        output.mkdir(parents=True, exist_ok=True)
        if not output.is_dir():
            show_copyable_error("流星批量筛选", "请选择有效的筛选结果保存位置", parent=self)
            return
        selected = [item for item in self.results if self._effective_decision(item)]
        if not selected:
            messagebox.showwarning("流星批量筛选", "当前没有保留的照片", parent=self)
            return
        run_dir = output / ("meteor_selected_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        run_dir.mkdir(parents=True, exist_ok=False)
        explicit_feedback = []
        result_indices = {item.path: index for index, item in enumerate(self.results)}
        for result in self.results:
            index = result_indices[result.path]
            neighbor_paths = [
                str(self.files[other])
                for other in range(max(0, index - 3), min(len(self.files), index + 4))
                if other != index
            ]
            for candidate_index, candidate in enumerate(result.candidates):
                if candidate.label not in {"meteor", "not_meteor"}:
                    continue
                identity = (
                    f"{result.path}|{candidate.start[0]},{candidate.start[1]}|"
                    f"{candidate.end[0]},{candidate.end[1]}"
                )
                explicit_feedback.append({
                    "id": identity,
                    "source_path": result.path,
                    "neighbor_paths": neighbor_paths,
                    "candidate_index": candidate_index,
                    "start": list(candidate.classification_start or candidate.start),
                    "end": list(candidate.classification_end or candidate.end),
                    "classification_start": (list(candidate.classification_start)
                                             if candidate.classification_start is not None else None),
                    "classification_end": (list(candidate.classification_end)
                                           if candidate.classification_end is not None else None),
                    "label": 1 if candidate.label == "meteor" else 0,
                    "legacy": (float(candidate.features[0]) if candidate.features
                               else float(candidate.legacy_score) / 100.0),
                    "features": candidate.features,
                    "manual": bool(candidate.manual),
                    "updated_at": datetime.now().isoformat(timespec="seconds"),
                })
        selected_snapshot = [
            (
                Path(result.path), asdict(result), self._decision_label(result),
                self.decision_sources.get(result.path, "automatic"),
            )
            for result in selected
        ]
        # Legacy autosaves may not contain per-result analysis dimensions. The
        # in-memory proxy cache already has the exact screening coordinate size;
        # reuse it instead of reopening and decoding every copied RAW merely to
        # normalize two candidate endpoints for the JSON sidecar.
        fallback_preview_size = next((
            (int(result.analysis_width), int(result.analysis_height))
            for result in self.results
            if result.analysis_width > 1 and result.analysis_height > 1
        ), None)
        if fallback_preview_size is None:
            fallback_preview_size = next((
            (int(image.shape[1]), int(image.shape[0]))
            for image in self.preview_cache.values()
            if image is not None and image.ndim >= 2
            ), None)
        report_header = {
            "source_folder": str(source),
            "screening_sensitivity": int(self.sensitivity.get()),
            "sensitivity_description": self.sensitivity_hint.get(),
            "internal_score_cutoff": self._score_cutoff(),
            "selected_count": len(selected),
            "candidate_feedback_count": len(explicit_feedback),
            "learning_rule": "Only explicitly labeled candidates train the AI; image keep/reject decisions never do.",
        }
        self.export_running = True
        self.export_button.configure(state="disabled", text="导出中…")
        self.status.set(f"正在后台导出 {len(selected)} 张原图…")
        self.background_tasks.submit(
            "export",
            lambda token: self._copy_selected_worker(
                run_dir, selected_snapshot, explicit_feedback, report_header, token,
                fallback_preview_size,
            ),
            replace=True,
        )

    def _copy_selected_worker(
        self, run_dir: Path, selected: list[tuple[Path, dict, str, str]],
        explicit_feedback: list[dict], report_header: dict, token: CancellationToken,
        fallback_preview_size: tuple[int, int] | None = None,
    ) -> None:
        try:
            feedback_path = save_screening_feedback(explicit_feedback)
            report = []
            confirmed_track_items = []
            sizes = []
            for source_path, _item_data, _decision, _decision_source in selected:
                try:
                    sizes.append(int(source_path.stat().st_size))
                except OSError:
                    sizes.append(0)
            total_bytes = sum(sizes)
            copied_bytes = 0
            total_gib = total_bytes / float(1 << 30)
            self.work_queue.put((
                "export_progress", 0.0,
                f"准备复制 {len(selected)} 张原始文件，共 {total_gib:.2f} GiB；不会重新分析或解码",
            ))
            for index, (source_path, item_data, decision, decision_source) in enumerate(selected, start=1):
                if token.cancelled:
                    return
                destination = run_dir / source_path.name
                shutil.copy2(source_path, destination)
                copied_bytes += sizes[index - 1]
                track_item = confirmed_track_item(
                    source_path, destination.name, item_data, fallback_preview_size,
                )
                if track_item is not None:
                    confirmed_track_items.append(track_item)
                report.append({
                    **item_data, "copied_to": str(destination),
                    "decision": decision, "decision_source": decision_source,
                })
                self.work_queue.put((
                    "export_progress", index / max(1, len(selected)) * 100,
                    f"正在复制原图 {index}/{len(selected)} · "
                    f"{copied_bytes / float(1 << 30):.2f}/{total_gib:.2f} GiB：{source_path.name}",
                ))
            tracks_path = run_dir / "confirmed_meteor_tracks.json"
            tracks_path.write_text(json.dumps({
                "format": "meteor-confirmed-tracks-v1",
                "algorithm_version": SCREENING_ALGORITHM_VERSION,
                "coordinate_space": "normalized_source_image",
                "items": confirmed_track_items,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            payload = {
                **report_header,
                "candidate_feedback_file": str(feedback_path) if feedback_path else None,
                "confirmed_meteor_tracks_file": str(tracks_path),
                "confirmed_meteor_track_count": sum(
                    len(item["tracks"]) for item in confirmed_track_items
                ),
                "items": report,
            }
            (run_dir / "screening_report.json").write_text(
                json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            if not token.cancelled:
                self.work_queue.put((
                    "screening_exported", run_dir, len(selected), len(explicit_feedback)
                ))
        except Exception as exc:
            import traceback
            if not token.cancelled:
                self.work_queue.put(("screening_export_error", str(exc), traceback.format_exc()))

    def _open_export_folder(self) -> None:
        path = self.last_export_dir.get().strip() or self.output_dir.get().strip()
        try:
            open_folder(path)
        except Exception as exc:
            show_copyable_error("打开文件夹", str(exc), parent=self)

    def _poll_queue(self) -> None:
        try:
            while True:
                item = self.work_queue.get_nowait()
                if item[0] == "analysis_progress":
                    _, generation, source_signature, value, text = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                    ):
                        continue
                    self.progress["value"] = value
                    self.status.set(text)
                elif item[0] == "export_progress":
                    _, value, text = item
                    self.progress["value"] = value
                    self.status.set(text)
                elif item[0] == "analysis_finished":
                    (
                        _, generation, source_signature, results, preview_cache,
                        decode_errors, analysis_stats,
                    ) = item
                    if generation != self.analysis_generation:
                        continue
                    self.analysis_running = False
                    self.analyze_button.configure(state="normal", text="开始分析")
                    if source_signature != str(Path(self.source_dir.get().strip()).expanduser()):
                        self.status.set("分析期间照片文件夹已变化，旧结果已丢弃")
                        continue
                    self.decisions, self.decision_sources = merge_screening_user_reviews(
                        results, getattr(self, "results", []), getattr(self, "decisions", {}),
                        getattr(self, "decision_sources", {}), Path(source_signature),
                        [path for path, _message in decode_errors],
                    )
                    getattr(self, "active_candidates", {}).clear()
                    getattr(self, "selected_candidates", {}).clear()
                    self.results_algorithm_version = SCREENING_ALGORITHM_VERSION
                    self.results = results
                    self.files = [Path(result.path) for result in results]
                    self.preview_cache = preview_cache
                    self.preview_cache_bytes = trim_array_cache(
                        self.preview_cache, self.preview_cache_budget
                    )
                    self.progress["value"] = 100
                    self._refresh_tree(False)
                    self._show_selected()
                    kept = sum(self._effective_decision(result) for result in self.results)
                    skipped_note = ""
                    if decode_errors:
                        skipped_note = f"；跳过 {len(decode_errors)} 个无法读取文件（详情见运行日志）"
                        append_runtime_log(
                            f"流星批量筛选跳过 {len(decode_errors)} 个无法读取文件",
                            "\n".join(
                                f"{path}\n  {message}" for path, message in decode_errors
                            ),
                        )
                    analysis_errors = analysis_stats.get("analysis_errors", [])
                    if analysis_errors:
                        skipped_note += (
                            f"；{len(analysis_errors)} 张 OpenCV 分析重试后仍失败，"
                            "已默认保留并要求人工复核（详情见运行日志）"
                        )
                        append_runtime_log(
                            f"流星批量筛选分析失败 {len(analysis_errors)} 张",
                            "\n".join(
                                f"{path}\n  {message}" for path, message in analysis_errors
                            ),
                        )
                    refine_errors = analysis_stats.get("refine_errors", [])
                    if refine_errors:
                        skipped_note += (
                            f"；{len(refine_errors)} 张原始素材精确复核失败，"
                            "已保留快速预筛结果（详情见运行日志）"
                        )
                        append_runtime_log(
                            f"流星批量筛选精确复核失败 {len(refine_errors)} 张",
                            "\n".join(
                                f"{path}\n  {message}" for path, message in refine_errors
                            ),
                        )
                    mode_note = f"{analysis_stats.get('analysis_mode', '标准两阶段')}"
                    paired_count = int(analysis_stats.get("paired_count", 0))
                    refined_count = int(analysis_stats.get("refined_count", 0))
                    if paired_count:
                        mode_note += f"，合并 {paired_count} 组同名 RAW/JPG"
                    if refined_count:
                        mode_note += f"，精确复核 {refined_count} 张"
                    self.status.set(
                        f"分析完成：{len(self.results)} 张中自动保留 {kept} 张，"
                        f"请逐张复核（{mode_note}）{skipped_note}"
                    )
                    # Persist the completed UI state before removing the more
                    # granular worker checkpoint. If autosave itself fails, the
                    # completed checkpoint remains recoverable on next launch.
                    if self._save_autosave() and not refine_errors:
                        try:
                            screening_analysis_checkpoint_file_path().unlink(missing_ok=True)
                        except OSError as exc:
                            append_runtime_log("清理筛选分析断点失败", str(exc))
                elif item[0] == "proxy_preview":
                    _, generation, source_signature, path, image = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in {str(value) for value in self.files}
                    ):
                        self.proxy_preview_loading.discard(path)
                        continue
                    self.proxy_preview_loading.discard(path)
                    self._store_proxy_preview(path, image)
                    if path == self.preview_path:
                        self._rebuild_preview_overlay()
                elif item[0] == "proxy_preview_error":
                    _, generation, source_signature, path, message = item
                    self.proxy_preview_loading.discard(path)
                    if (
                        generation == self.analysis_generation
                        and source_signature == str(Path(self.source_dir.get().strip()).expanduser())
                        and path == self.preview_path
                    ):
                        self.status.set(f"预览读取失败：{message}")
                elif item[0] == "full_preview":
                    _, generation, source_signature, path, image = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                        or path not in {str(value) for value in self.files}
                    ):
                        self.full_preview_loading.discard(path)
                        if self.full_preview_active_path == path:
                            self.full_preview_active_path = None
                        continue
                    self.full_preview_loading.discard(path)
                    self._store_full_preview(path, image)
                    if path == self.preview_path and self.use_original_preview.get():
                        self._rebuild_preview_overlay()
                        self.status.set(
                            f"原图精细预览：{Path(path).name} · "
                            f"{image.shape[1]}×{image.shape[0]}"
                        )
                elif item[0] == "full_preview_error":
                    _, generation, source_signature, path, message = item
                    if (
                        generation != self.analysis_generation
                        or source_signature != str(Path(self.source_dir.get().strip()).expanduser())
                    ):
                        self.full_preview_loading.discard(path)
                        if self.full_preview_active_path == path:
                            self.full_preview_active_path = None
                        continue
                    self.full_preview_loading.discard(path)
                    if path == self.preview_path:
                        self.use_original_preview.set(False)
                        self._rebuild_preview_overlay()
                        self.status.set(f"原图精细预览读取失败：{message}")
                elif item[0] == "analysis_error":
                    _, generation, _source_signature, message, details = item
                    if generation != self.analysis_generation:
                        continue
                    self.analysis_running = False
                    self.analyze_button.configure(state="normal", text=(
                        "重新分析（算法已更新）" if getattr(self, "results_algorithm_version", SCREENING_ALGORITHM_VERSION)
                        != SCREENING_ALGORITHM_VERSION else "开始分析"
                    ))
                    self.status.set("分析失败：" + message)
                    show_copyable_error(
                        "流星批量筛选", message, parent=self, details=details
                    )
                elif item[0] == "screening_exported":
                    _, run_dir, count, feedback_count = item
                    self.export_running = False
                    self.export_button.configure(state="normal", text="导出已选流星照片")
                    self.progress["value"] = 100
                    self.last_export_dir.set(str(run_dir))
                    self._save_autosave()
                    feedback_note = f"；保存 {feedback_count} 条候选级模型反馈" if feedback_count else ""
                    self.status.set(f"已导出 {count} 张；实际导出位置：{run_dir}{feedback_note}")
                    if messagebox.askyesno(
                        "流星批量筛选",
                        f"已导出 {count} 张流星照片。{feedback_note}\n\n"
                        f"实际导出位置：\n{run_dir}\n\n"
                        "返回流星合成功能时会自动填入这个文件夹。\n\n是否现在打开？",
                        parent=self,
                    ):
                        self._open_export_folder()
                elif item[0] == "screening_export_error":
                    _, message, details = item
                    self.export_running = False
                    self.export_button.configure(state="normal", text="导出已选流星照片")
                    self.status.set("导出失败：" + message)
                    show_copyable_error(
                        "流星批量筛选 — 导出失败", message, parent=self, details=details
                    )
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(120, self._poll_queue)


def open_screening_workspace(
    master: tk.Misc, return_callback: Callable[[Path], None] | None = None,
) -> MeteorScreeningWindow:
    return MeteorScreeningWindow(master, return_callback)
