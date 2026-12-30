"""Align three read-only photographs and score a specific candidate track."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


TEMPORAL_INPUT = "timeline"
TEMPORAL_SHAPE = (9, 192, 512)
TEMPORAL_OUTPUTS = ("meteor_probability", "single_probability", "kind_probabilities")
TRACK_KINDS = ("meteor", "stationary", "satellite", "airplane", "other")


def _gray(image):
    if image is None:
        return None
    if image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("时序复核需要 8 位灰度或 RGB 照片")
    if image.ndim == 3:
        if image.shape[2] != 3:
            raise ValueError("时序复核需要 RGB 三通道")
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def _identity_translation(dx, dy):
    return np.array(((1., 0., dx), (0., 1., dy)), dtype=np.float32)


@dataclass(frozen=True)
class TemporalAlignment:
    before_matrix: np.ndarray | None
    after_matrix: np.ndarray | None
    before_response: float
    after_response: float
    shape: tuple[int, int]


@dataclass(frozen=True)
class PreparedTemporalTrack:
    tensor: np.ndarray | None
    alignment: dict
    evidence: dict


def _highpass(image):
    pixels = image.astype(np.float32)
    return pixels - cv2.GaussianBlur(pixels, (0, 0), 3.2)


def _phase(neighbor, current, max_shift, exclude=None):
    if min(neighbor.shape) < 48:
        return None, 0.
    first, second = _highpass(neighbor), _highpass(current)
    if exclude is not None:
        first[exclude] = second[exclude] = 0.
    # Field illumination and individual clipped bright stars must not dominate registration.
    lim = max(1., float(np.percentile(np.abs(second[::4, ::4]), 99.)))
    np.clip(first, -lim * 2, lim * 2, out=first)
    np.clip(second, -lim * 2, lim * 2, out=second)
    if min(float(first.std()), float(second.std())) < .20:
        return None, 0.
    window = cv2.createHanningWindow((current.shape[1], current.shape[0]), cv2.CV_32F)
    (dx, dy), response = cv2.phaseCorrelate(first, second, window)
    response = float(np.clip(response, 0., 1.)) if np.isfinite(response) else 0.
    if not np.isfinite(dx + dy) or np.hypot(dx, dy) > max_shift or response < .075:
        return None, response
    return (float(dx), float(dy)), response


def estimate_temporal_alignment(before, current, after):
    """One reusable coarse registration on identically sized consecutive photos."""
    center = _gray(current)
    if center is None:
        raise ValueError("必须提供当前照片")
    shape = center.shape
    scale = min(1., 1000. / max(shape))
    small_size = max(1, round(shape[1] * scale)), max(1, round(shape[0] * scale))
    small_center = cv2.resize(center, small_size, interpolation=cv2.INTER_AREA) if scale < 1 else center
    matrices, responses = [], []
    for frame in (before, after):
        neighbor = _gray(frame)
        if neighbor is None or neighbor.shape != shape:
            matrices.append(None)
            responses.append(0.)
            continue
        small = cv2.resize(neighbor, small_size, interpolation=cv2.INTER_AREA) if scale < 1 else neighbor
        shift, response = _phase(small, small_center, max(8., min(72., max(small_size) * .08)))
        matrices.append(_identity_translation(shift[0]/scale, shift[1]/scale) if shift else None)
        responses.append(response)
    return TemporalAlignment(matrices[0], matrices[1], responses[0], responses[1], shape)


def _local_translation(neighbor, center, start, end, coarse, response):
    mid = (start + end) * .5
    radius = int(np.clip(np.linalg.norm(end-start) * .6 + 135, 140, 365))
    height, width = center.shape
    x0, y0 = max(0, int(mid[0])-radius), max(0, int(mid[1])-radius)
    x1, y1 = min(width, int(mid[0])+radius), min(height, int(mid[1])+radius)
    if min(y1-y0, x1-x0) < 64:
        return coarse, response
    current_roi = center[y0:y1, x0:x1]
    incoming = neighbor[y0:y1, x0:x1]
    mask = np.zeros(current_roi.shape, np.uint8)
    cv2.line(mask, tuple(np.rint(start-(x0, y0)).astype(int)), tuple(np.rint(end-(x0, y0)).astype(int)), 1, 13)
    shift, local_response = _phase(incoming, current_roi, min(100., radius * .42), mask.astype(bool))
    if shift is None or local_response < .11:
        return coarse, response
    if coarse is not None and np.linalg.norm(np.subtract(shift, coarse[:, 2])) > 52 and local_response < .25:
        return coarse, response
    return _identity_translation(*shift), local_response


def _view(frame, center, along, across, scale, shift=None):
    height, width = TEMPORAL_SHAPE[1:]
    offset = center - along * scale * ((width-1) / 2.) - across * scale * ((height-1) / 2.)
    if shift is not None:
        offset = offset - shift[:, 2]
    transform = np.column_stack((along * scale, across * scale, offset)).astype(np.float32)
    return cv2.warpAffine(frame, transform, (width, height),
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _normalized_triplet(frames):
    valid = (frames[0] > 0) & (frames[1] > 0) & (frames[2] > 0)
    valid_sample = valid[::2, ::2]
    high = [_highpass(pixels) for pixels in frames]
    anchor = high[1][::2, ::2][valid_sample]
    if anchor.size <= 100:
        anchor = high[1][::2, ::2].ravel()
    noise = max(.75, float(np.percentile(np.abs(anchor), 65)) / .94)
    width = max(7.5, float(np.percentile(np.abs(anchor), 97)) * 1.6, 5. * noise)
    matched = []
    for plane in high:
        sample = plane[::2, ::2][valid_sample]
        sample = sample if sample.size > 100 else plane[::2, ::2].ravel()
        baseline = float(np.median(sample))
        contrast = max(.5, float(np.percentile(np.abs(sample-baseline), 76)))
        reference = max(.5, float(np.percentile(np.abs(anchor-np.median(anchor)), 76)))
        ratio = float(np.clip(reference / contrast, .76, 1.32))
        matched.append(np.where(valid, (plane-baseline)*ratio, 0.).astype(np.float32))
    return matched, width, noise, float(np.mean(valid))


def _single_channel(frame):
    detail = _highpass(frame)
    sample = detail[::2, ::2][frame[::2, ::2] > 0]
    if sample.size < 100:
        sample = detail[::2, ::2].ravel()
    median = float(np.median(sample))
    gain = max(7.5, float(np.percentile(np.abs(sample-median), 97)) * 1.6)
    return np.where(frame > 0, (detail-median)/gain, 0.)


def prepare_temporal_track(before, current, after, start, end, *, alignment=None):
    """Return candidate-centered channels with temporal and wide context evidence."""
    first, center, last = (_gray(image) for image in (before, current, after))
    state = {"status": "unavailable", "before_response": 0., "after_response": 0.}
    if center is None or first is None or last is None or first.shape != center.shape or last.shape != center.shape:
        return PreparedTemporalTrack(None, {**state, "reason": "missing_or_different_neighbor"}, {})
    a, b = np.asarray(start, dtype=np.float32), np.asarray(end, dtype=np.float32)
    height, width = center.shape
    limit = np.asarray((width-1, height-1))
    if a.shape != (2,) or b.shape != (2,) or not np.isfinite((a, b)).all():
        raise ValueError("候选端点必须为有效的 x,y 坐标")
    if np.any(a < 0) or np.any(b < 0) or np.any(a > limit) or np.any(b > limit):
        return PreparedTemporalTrack(None, {**state, "reason": "track_outside_photo"}, {})
    displacement = b-a
    length = float(np.linalg.norm(displacement))
    if length < 2.:
        return PreparedTemporalTrack(None, {**state, "reason": "track_too_short"}, {})
    if alignment is None:
        alignment = estimate_temporal_alignment(first, center, last)
    elif alignment.shape != center.shape:
        raise ValueError("配准缓存使用不同画幅")
    previous, response1 = _local_translation(first, center, a, b, alignment.before_matrix,
                                              alignment.before_response)
    following, response2 = _local_translation(last, center, a, b, alignment.after_matrix,
                                               alignment.after_response)
    state.update(before_response=response1, after_response=response2)
    if previous is None or following is None:
        return PreparedTemporalTrack(None, {**state, "reason": "unreliable_registration"}, {})
    xy = (a + b) * .5
    along = displacement/length
    across = np.array((-along[1], along[0]), dtype=np.float32)
    frames = (first, center, last)
    shifts = (previous, None, following)
    width_local = max(248., length*1.46)
    width_wide = max(1536., length*2.35)
    local = [_view(frame, xy, along, across, width_local / TEMPORAL_SHAPE[2], shift)
             for frame, shift in zip(frames, shifts)]
    wide = [_view(frame, xy, along, across, width_wide / TEMPORAL_SHAPE[2], shift)
            for frame, shift in zip(frames, shifts)]
    (p, c, n), local_scale, noise, valid = _normalized_triplet(local)
    wide_values, wide_scale, _wide_noise, wide_valid = _normalized_triplet(wide)
    if valid < .34:
        return PreparedTemporalTrack(None, {**state, "reason": "insufficient_area", "valid": valid}, {})
    flash = np.minimum(c-p, c-n)
    persistent = np.minimum(c, np.maximum(p, n))
    wings = (np.roll(c, 7, axis=0) + np.roll(c, -7, axis=0)) * .5
    contrast = c-wings
    h, w = c.shape
    x_half = max(3, round(length * .46 / width_local * w))
    stripe = np.s_[h//2-3:h//2+4, w//2-x_half:w//2+x_half+1]
    snr = lambda plane: float(np.percentile(plane[stripe], 85) / noise)
    tensor = np.stack([p/local_scale, _single_channel(local[1]), n/local_scale, flash/local_scale,
                       persistent/local_scale, contrast/local_scale, *(plane/wide_scale for plane in wide_values)])
    state.update(status="aligned", valid=valid, wide_valid=wide_valid,
                 before_shift=previous[:, 2].tolist(), after_shift=following[:, 2].tolist())
    evidence = {"center_snr": snr(c), "flash_snr": snr(flash),
                "persistent_snr": snr(persistent), "cross_track_snr": snr(contrast),
                "native_track_length": length}
    return PreparedTemporalTrack(np.clip(tensor, -1., 1.).astype(np.float32, copy=False), state, evidence)


class PhotoTemporalModel:
    def __init__(self, path: Path, *, gpu=False):
        import onnxruntime as ort

        providers = ort.get_available_providers()
        preferred = next((name for name in ("DmlExecutionProvider", "CUDAExecutionProvider")
                          if gpu and name in providers), "CPUExecutionProvider")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        if preferred == "DmlExecutionProvider":
            options.enable_mem_pattern = False
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            options.add_session_config_entry("ep.dml.disable_graph_fusion", "1")
        targets = [preferred, "CPUExecutionProvider"] if preferred != "CPUExecutionProvider" else [preferred]
        self._runtime = ort
        self._path = str(path)
        self.fallback = None
        try:
            self.session = ort.InferenceSession(self._path, sess_options=options, providers=targets)
        except Exception as error:
            if preferred == "CPUExecutionProvider":
                raise
            self.fallback = f"{preferred} initialization: {error}"
            self.session = self._cpu_session()
        self.provider = self.session.get_providers()[0]
        if preferred != "CPUExecutionProvider" and self.provider == "CPUExecutionProvider" and self.fallback is None:
            self.fallback = f"{preferred} unavailable after runtime initialization"
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != TEMPORAL_INPUT or inputs[0].type != "tensor(float)"
                or list(inputs[0].shape[1:]) != list(TEMPORAL_SHAPE)
                or tuple(item.name for item in outputs) != TEMPORAL_OUTPUTS):
            raise ValueError("ONNX 不符合三帧照片复核模型格式")

    def _cpu_session(self):
        options = self._runtime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        return self._runtime.InferenceSession(self._path, sess_options=options, providers=["CPUExecutionProvider"])

    def score_prepared(self, prepared):
        result = {"probability": None, "single_probability": None, "kind_probabilities": None,
                  "alignment": prepared.alignment, "evidence": prepared.evidence}
        if prepared.tensor is None:
            return result
        inputs = {TEMPORAL_INPUT: prepared.tensor[None]}
        try:
            values = self.session.run(list(TEMPORAL_OUTPUTS), inputs)
            if not all(np.isfinite(x).all() for x in values):
                raise FloatingPointError("三帧模型返回了非有限结果")
        except Exception as error:
            if self.provider == "CPUExecutionProvider":
                raise
            self.fallback = f"{self.provider} inference: {error}"
            self.session = self._cpu_session()
            self.provider = "CPUExecutionProvider"
            values = self.session.run(list(TEMPORAL_OUTPUTS), inputs)
        meteor, single, kinds = values
        if not all(np.isfinite(x).all() for x in (meteor, single, kinds)):
            raise FloatingPointError("三帧模型返回了非有限结果")
        result.update(probability=float(meteor.reshape(-1)[0]), single_probability=float(single.reshape(-1)[0]),
                      kind_probabilities=dict(zip(TRACK_KINDS, map(float, kinds.reshape(-1)))))
        return result

    def score(self, before, current, after, start, end, *, alignment=None):
        return self.score_prepared(prepare_temporal_track(before, current, after, start, end,
                                                          alignment=alignment))
