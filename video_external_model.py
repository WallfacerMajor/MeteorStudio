"""Portable public-data video track models, activated by an explicit file path."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np

from meteor_track_physics import CORRIDOR_FEATURES


SCHEMA = "meteorstudio-public-video-track-v1"
LIVE_KEYS = (
    "support_fraction", "contrast_p90", "motion_span_px", "moving_along_axis",
    "ridge_support", "peak_delta", "psf_fwhm_px", "psf_axis_match", "wing_ratio",
    "opposite_lobe", "fixed_edge", "fixed_edge_alignment", "near_wing_ratio",
    "sodium_like", "green_excess", "orange_white_support", "red_green_switches",
)
TIMELAPSE_KEYS = (
    "ridge_support", "peak_delta", "psf_fwhm_px", "psf_axis_match", "wing_ratio",
    "opposite_lobe", "fixed_edge", "fixed_edge_alignment", "near_wing_ratio",
    "sodium_like", "green_excess", "orange_white_support",
)
# The live vector describes a short time window. The timelapse version only
# uses scalar optical measurements from the current frame and its reference.
_FEATURE_COUNTS = {
    "live": len(LIVE_KEYS) + CORRIDOR_FEATURES,
    "timelapse": len(TIMELAPSE_KEYS),
    "live_clip": 29,
}


def evidence_vector(mode: str, evidence: dict) -> np.ndarray | None:
    if mode == "live_clip":
        vector = np.asarray(evidence.get("clip_vector", ()) if evidence else (), dtype=np.float32)
        return vector if vector.shape == (_FEATURE_COUNTS[mode],) and np.isfinite(vector).all() else None
    if not evidence or not evidence.get("length_px"):
        return None
    keys = LIVE_KEYS if mode == "live" else TIMELAPSE_KEYS
    values = [float(evidence.get(key, 0.)) for key in keys]
    if mode == "live":
        vector = evidence.get("vector", ())
        if len(vector) != CORRIDOR_FEATURES:
            return None
        values[LIVE_KEYS.index("motion_span_px")] /= max(1., float(evidence["length_px"]))
        values.extend(vector)
    result = np.asarray(values, dtype=np.float32)
    return result if np.isfinite(result).all() else None


def event_clip_features(frames, fps: float) -> np.ndarray | None:
    # Compute values from decoded pixels only. No published coordinate,
    # filename, station, crop size or label enters this representation.
    import cv2

    if len(frames) < 3 or fps <= 0.:
        return None
    gray = np.stack([cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in frames])
    references = np.linspace(0, len(gray) - 1, min(12, len(gray))).round().astype(int)
    background = np.minimum(gray[0], np.partition(gray[references], len(references) // 3, axis=0)[len(references) // 3])
    residual = np.maximum(gray.astype(np.int16) - background, 0).astype(np.float32)
    frames_flat = residual.reshape(len(residual), -1)
    strongest = np.argmax(frames_flat, axis=1)
    strength = frames_flat[np.arange(len(residual)), strongest]
    threshold = np.maximum(6., strength[:, None] * .38)
    area = np.count_nonzero(frames_flat >= threshold, axis=1)
    active = strength >= max(7., float(strength.max()) * .25)
    selected = np.flatnonzero(active)
    features = [len(frames) / fps, active.mean(), float(strength.max())]
    for sequence in (strength, area, np.abs(np.diff(strength))):
        features.extend(np.percentile(sequence, (25, 50, 75, 90)))
    first, last = (int(selected[0]), int(selected[-1])) if len(selected) else (0, 0)
    features.append((last - first) / fps)
    if len(selected) >= 3:
        y, x = np.unravel_index(strongest[selected], residual.shape[1:])
        positions = np.column_stack((x, y)).astype(np.float64)
        center = np.median(positions, axis=0)
        _, scale, axis = np.linalg.svd(positions - center, full_matrices=False)
        axis_position = (positions - center) @ axis[0]
        lateral = (positions - center) @ axis[1]
        steps = np.diff(positions, axis=0) / np.diff(selected)[:, None]
        speeds = np.linalg.norm(steps, axis=1) * fps
        advance = np.diff(axis_position)
        directed = max(np.mean(advance >= -.5), np.mean(advance <= .5))
        t = selected.astype(np.float64) - selected.mean()
        aligned = axis_position - axis_position.mean()
        correlation = abs(float(t @ aligned)) / max(1., float(np.linalg.norm(t) * np.linalg.norm(aligned)))
        features.extend((float(np.ptp(axis_position)), float(np.std(lateral)),
                         float(scale[1] / max(1., scale[0])), directed, correlation,
                         float(np.linalg.norm(positions[-1] - positions[0]))))
        features.extend(np.percentile(speeds, (25, 50, 75, 90)))
    else:
        features.extend([0.] * 10)
    peak = residual.max(axis=0)
    values = peak[peak >= max(5., float(peak.max()) * .18)]
    features.extend((len(values), float(np.mean(values)) if len(values) else 0.))
    if len(values):
        yy, xx = np.where(peak >= max(5., float(peak.max()) * .18))
        bounds = (int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1)
        features.append(len(values) / float(bounds[0] * bounds[1]))
    else:
        features.append(0.)
    return np.asarray(features, dtype=np.float32)


@dataclass(frozen=True)
class PublicTrackModel:
    mode: str
    title: str
    threshold: float
    intercept: float
    trees: tuple

    def probability(self, evidence: dict) -> float | None:
        values = evidence_vector(self.mode, evidence)
        if values is None:
            return None
        logit = self.intercept
        for tree in self.trees:
            index = 0
            feature, split, left, right = tree[index]
            while feature >= 0:
                index = left if values[feature] <= split else right
                feature, split, left, right = tree[index]
            logit += split
        return 1. / (1. + math.exp(-max(-40., min(40., logit))))


def public_track_review(model: PublicTrackModel, evidence: dict) -> dict | None:
    probability = model.probability(evidence)
    if probability is None:
        return None
    return {"model": model.title, "score": round(100. * probability, 2),
            "below_review_threshold": probability < model.threshold}


def read_public_model(path: str | Path, mode: str | tuple[str, ...]) -> PublicTrackModel:
    """Validate the JSON tree format before accepting a user-selected file."""
    path = Path(path).expanduser()
    try:
        if path.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("模型文件大于 16 MB")
        data = json.loads(path.read_text(encoding="utf-8"))
        modes = (mode,) if isinstance(mode, str) else mode
        mode = data["mode"]
        if data["schema"] != SCHEMA or mode not in modes:
            raise ValueError("模型类型和当前视频模式不匹配")
        count = _FEATURE_COUNTS[mode]
        threshold, intercept = float(data["threshold"]), float(data["intercept"])
        if not 0. < threshold < 1. or not math.isfinite(intercept):
            raise ValueError("模型阈值无效")
        title = data["title"]
        if not isinstance(title, str) or not title.strip() or len(title) > 140:
            raise ValueError("模型名称无效")
        trees = []
        if not 1 <= len(data["trees"]) <= 500:
            raise ValueError("模型树数量无效")
        for nodes in data["trees"]:
            if not 1 <= len(nodes) <= 1023:
                raise ValueError("模型树大小无效")
            tree = []
            for index, (feature, split, left, right) in enumerate(nodes):
                if not isinstance(feature, int) or not -1 <= feature < count or not math.isfinite(split):
                    raise ValueError("模型节点无效")
                if feature >= 0 and not (
                    isinstance(left, int) and isinstance(right, int) and
                    index < left < len(nodes) and index < right < len(nodes)
                ):
                    raise ValueError("模型节点顺序无效")
                tree.append((feature, split, left, right))
            trees.append(tuple(tree))
        return PublicTrackModel(mode, title, threshold, intercept, tuple(trees))
    except (OSError, UnicodeError, ValueError, TypeError, KeyError, OverflowError) as error:
        raise ValueError(f"无法加载视频复核模型：{error}") from error
