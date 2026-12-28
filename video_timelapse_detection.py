"""Scan-local inference and skyline reuse for fixed-camera timelapses."""
from __future__ import annotations

import sys
import threading
from dataclasses import dataclass

import cv2
import numpy as np
from sky_sequence import SceneLightVariance, estimate_ground


class TimelapseMeteorModel:
    def __init__(self, use_gpu, *, profile_prefix=None):
        self.model = None
        self.backend = None
        self.used = set()
        if not use_gpu or sys.platform != "win32":
            return
        from inference_runtime import enable_local_directml
        from pretrained_detection import _enabled, _verified

        if not _enabled():
            return

        try:
            enable_local_directml()
            import onnxruntime as ort

            if "DmlExecutionProvider" not in ort.get_available_providers():
                return
            from metdetpy_inference import YOLOModel

            model = YOLOModel(str(_verified("yolov5s_v2.onnx")), dtype="float32", nms=True,
                              warmup=True, multiscale_pred=2, multiscale_partition=2, providers_key="dml",
                              profile_prefix=profile_prefix)
            if model.backend.device == "DmlExecutionProvider":
                model.backend._global_lock = threading.Lock()
                self.model = model
        except Exception as error:
            from runtime_log import append_runtime_log

            append_runtime_log("延时流星的 DirectML 无法启动，使用 CPU 识别。", error)

    def detect(self, rgb, allowed):
        from pretrained_detection import detect_pretrained

        if self.model is not None:
            trails = detect_pretrained(rgb, allowed, screening_model=self.model)
            if trails is not None and self.model.backend.device == "DmlExecutionProvider":
                self.backend = "DmlExecutionProvider"
                self.used.add(self.backend)
                return trails
            from runtime_log import append_runtime_log

            append_runtime_log("延时流星的 DirectML 识别失败，当前帧及余下帧改用 CPU。")
            self.model = None
        trails = detect_pretrained(rgb, allowed)
        if trails is not None:
            self.backend = "CPUExecutionProvider"
            self.used.add(self.backend)
        return trails


def _scene_thumbnail(bgr):
    return cv2.resize(bgr, (96, 64), interpolation=cv2.INTER_AREA)


class _SceneReference:
    def __init__(self, image, sky):
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kernel = np.ones((5, 5), np.uint8)
        sky = sky.astype(np.uint8)
        border = cv2.morphologyEx(sky, cv2.MORPH_GRADIENT, kernel)
        self.interior = cv2.erode(sky, kernel) > 0
        self.patches = []
        for y in range(3, image.shape[0] - 15, 8):
            for x in range(3, image.shape[1] - 15, 8):
                patch = self.gray[y:y + 12, x:x + 12]
                if cv2.countNonZero(border[y:y + 12, x:x + 12]) >= 9 and patch.std() >= 3:
                    self.patches.append((y, x, patch))

    def matches_camera(self, gray):
        if len(self.patches) < 3:
            return float(cv2.absdiff(self.gray, gray).mean()) < 3.
        aligned = 0
        for y, x, patch in self.patches:
            area = gray[y - 2:y + 14, x - 2:x + 14]
            scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
            centre = scores[2, 2]
            # Correlation tolerates local light changes, while demanding a
            # well-aligned peak rejects pans, shifts and cuts.
            aligned += centre > .74 and float(scores.max() - centre) < .08
        return aligned >= .65 * len(self.patches)

    def matches(self, image, gray):
        if np.count_nonzero(self.interior) >= 30:
            difference = image[self.interior].astype(np.int16) - self.image[self.interior]
            offset = np.median(difference, axis=0)
            if np.any(np.abs(offset) > 18.) or np.mean(np.max(np.abs(difference - offset), axis=1) > 12.) > .09:
                return False
        return self.matches_camera(gray)


def _sky_agreement(masks):
    if any(mask is None for mask in masks):
        return None
    union = masks[0].copy()
    intersection = masks[0].copy()
    for mask in masks[1:]:
        cv2.bitwise_or(union, mask, dst=union)
        cv2.bitwise_and(intersection, mask, dst=intersection)
    sky = cv2.countNonZero(union)
    if sky < union.size * .1 or cv2.countNonZero(intersection) < sky * .92:
        return None
    first, middle, last = masks
    # A light or reflection found in only one anchor should not become sky
    # for the whole segment. Agreement keeps the real skyline expandable.
    return (first & middle) | (middle & last) | (first & last)


def _dilate_sky(mask, radius):
    size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    return cv2.dilate(mask, kernel)


def conservative_sky_mask(consensus):
    height, width = consensus.shape
    return _dilate_sky(consensus, max(3, round(min(height, width) * .010)))


def line_near_sky(line, mask):
    height, width = mask.shape
    points = np.linspace(line[:2], line[2:], 24)
    xy = np.rint(points * (width - 1, height - 1)).astype(int)
    return bool(np.any(mask[xy[:, 1], xy[:, 0]]))


@dataclass(frozen=True)
class _FixedSky:
    # Compare future batches to the original observations, so small camera
    # movements cannot accumulate through a chain of adjacent comparisons.
    first_frame: int
    last_frame: int
    references: tuple[_SceneReference, ...]
    semantic: np.ndarray
    conservative: np.ndarray
    ground: np.ndarray | None


class TimelapseSkyMasks:
    """Reuse three agreeing samples while each frame matches the fixed scene."""

    def __init__(self):
        self.samples = {}
        self.agreed = {}
        self.ground = {}
        self._variance = SceneLightVariance()
        self._last_frame = -1
        self.inferred = set()
        self.reused = set()
        self._fixed = None

    def _sample(self, frame, bgr):
        from pretrained_detection import detection_sky_mask

        if frame not in self.samples:
            self.samples[frame] = detection_sky_mask(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            self.inferred.add(frame)
        return self.samples[frame]

    def prepare(self, images):
        group = sorted(images)
        if not group:
            return None, ()
        thumbnails = {frame: _scene_thumbnail(images[frame]) for frame in group}
        grays = {frame: cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) for frame, image in thumbnails.items()}
        fixed = self._fixed
        if (fixed is not None and group[0] == fixed.last_frame + 1
                and group[-1] - fixed.first_frame < 240
                and images[group[0]].shape[:2] == fixed.semantic.shape):
            stable = [frame for frame in group if any(
                reference.matches(thumbnails[frame], grays[frame]) for reference in fixed.references)]
            if len(stable) >= max(1, round(.65 * len(group))):
                self._fixed = _FixedSky(fixed.first_frame, group[-1], fixed.references,
                                        fixed.semantic, fixed.conservative, fixed.ground)
                return self._assign(self._fixed, stable)
        if fixed is not None:
            self._variance = SceneLightVariance()
            self._fixed = None
        for frame in group:
            if frame > self._last_frame:
                self._variance.update(images[frame], bgr=True)
        self._last_frame = max(self._last_frame, group[-1])
        if len(group) < 4:
            return None, ()
        sample_frames = (group[0], group[len(group) // 2], group[-1])
        masks = [self._sample(frame, images[frame]) for frame in sample_frames]
        consensus = _sky_agreement(masks)
        if consensus is None:
            return None, ()
        observed_sky = cv2.resize(consensus, (96, 64), interpolation=cv2.INTER_AREA) >= 235
        references = tuple(_SceneReference(thumbnails[frame], observed_sky) for frame in sample_frames)
        if not all(references[0].matches_camera(grays[frame]) for frame in sample_frames[1:]):
            return None, ()
        stable = [frame for frame in group if any(
            reference.matches(thumbnails[frame], grays[frame]) for reference in references)]
        if len(stable) < 4:
            return None, ()
        indices = np.linspace(0, len(stable) - 1, min(9, len(stable)), dtype=int)
        rgb = [cv2.cvtColor(images[stable[index]], cv2.COLOR_BGR2RGB) for index in indices]
        # Use the measured consensus as the semantic input to the denoised
        # stack. The stack still contributes texture, star and light evidence.
        evidence = estimate_ground(rgb, segment=lambda _stack: consensus,
                                   light_variance=self._variance.variance(), confirm_camera=False)
        self._fixed = _FixedSky(group[0], group[-1], references,
                                _dilate_sky(consensus, 3), conservative_sky_mask(consensus),
                                evidence.ground if evidence is not None else None)
        return self._assign(self._fixed, stable)

    def _assign(self, fixed, stable):
        self.reused.update(set(stable) - self.inferred)
        self.agreed.update(dict.fromkeys(stable, fixed.semantic))
        if fixed.ground is not None:
            self.ground.update(dict.fromkeys(stable, fixed.ground))
        return fixed.conservative, stable

    def keep_only(self, frames):
        self.agreed = {frame: mask for frame, mask in self.agreed.items() if frame in frames}
        self.samples = {frame: mask for frame, mask in self.samples.items() if frame in frames}
        self.ground = {frame: ground for frame, ground in self.ground.items() if frame in frames}

    def ground_for(self, frame):
        return self.ground.get(frame)

    def mask(self, frame, current):
        if frame in self.agreed:
            return self.agreed[frame]
        return self._sample(frame, current)
