"""Read-only ONNX inference for the compact meteor vision experiment."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


SIZE = 384
BORDER = 5
STRIDE = 4


def prepare_gray(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    height, width = gray.shape
    scale = SIZE / max(height, width)
    rw, rh = max(1, round(width * scale)), max(1, round(height * scale))
    x0, y0 = (SIZE - rw) // 2, (SIZE - rh) // 2
    interp = cv2.INTER_AREA if scale <= 1 else cv2.INTER_LINEAR
    resized = cv2.resize(gray, (rw, rh), interpolation=interp)
    # Hide narrow frame-edge artifacts and position-only labels, also on letterboxed inputs.
    edge = min(BORDER, (min(rh, rw) - 1) // 2)
    if edge:
        resized[:edge] = resized[-edge:] = 0
        resized[:, :edge] = resized[:, -edge:] = 0
    padded = np.zeros((SIZE, SIZE), dtype=np.uint8)
    padded[y0:y0 + rh, x0:x0 + rw] = resized
    return padded, (rw, rh, x0, y0)


def decode_boxes(raw: np.ndarray, max_boxes: int = 12) -> np.ndarray:
    peak = cv2.dilate(raw[0], np.ones((3, 3), dtype=np.uint8))
    heat = np.where(raw[0] == peak, raw[0], -1e6).ravel()
    indices = np.argpartition(heat, -max_boxes)[-max_boxes:]
    indices = indices[np.argsort(heat[indices])[::-1]]
    y, x = np.unravel_index(indices, raw[0].shape)
    offsets = 1 / (1 + np.exp(-np.clip(raw[1:3, y, x].T, -30, 30)))
    score = 1 / (1 + np.exp(-np.clip(raw[0, y, x], -30, 30)))
    centers = (np.column_stack((x, y)) + offsets) * STRIDE
    half_span = np.exp(np.clip(raw[3:5, y, x].T, -1.4, 4.6)) * (STRIDE / 2)
    boxes = np.column_stack((np.clip(centers - half_span, 0, SIZE),
                             np.clip(centers + half_span, 0, SIZE), score))
    indices = cv2.dnn.NMSBoxes(np.column_stack((boxes[:, :2], boxes[:, 2:4] - boxes[:, :2])),
                               score, 0.001, 0.4)
    return boxes[np.asarray(indices, dtype=int).reshape(-1)]


class ExternalMeteorDetector:
    def __init__(self, model_path: Path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != "gray" or inputs[0].type != "tensor(float)"
                or inputs[0].shape != [1, 1, SIZE, SIZE] or len(outputs) != 1
                or outputs[0].name != "heatmap_geometry" or outputs[0].type != "tensor(float)"
                or outputs[0].shape != [1, 5, SIZE // STRIDE, SIZE // STRIDE]):
            raise ValueError("ONNX 模型不符合独立流星视觉复核的输入输出格式")

    def predict(self, gray: np.ndarray) -> np.ndarray:
        padded, (rw, rh, x0, y0) = prepare_gray(gray)
        values = self.session.run(["heatmap_geometry"], {"gray": padded[None, None].astype("float32") / 255})
        if not np.isfinite(values[0]).all():
            raise ValueError("独立流星视觉复核模型输出无效数值")
        boxes = decode_boxes(values[0][0])
        boxes[:, 0:4:2] = np.clip((boxes[:, 0:4:2] - x0) / rw, 0, 1)
        boxes[:, 1:4:2] = np.clip((boxes[:, 1:4:2] - y0) / rh, 0, 1)
        return boxes[np.all(boxes[:, 2:4] > boxes[:, :2], axis=1)]


def candidate_support(boxes: np.ndarray, start, end) -> dict | None:
    """Match known track endpoints to detector boxes in normalized image coordinates."""
    span = np.abs(np.subtract(end, start))
    if len(boxes) == 0 or np.max(span) == 0:
        return None
    # Equal-length samples avoid tiny incidental intersections with a candidate.
    pts = np.linspace(start, end, 33)
    inside = np.all((pts >= boxes[:, None, :2]) & (pts <= boxes[:, None, 2:4]), axis=2)
    coverage = inside.mean(axis=1)
    axis = int(np.argmax(span))
    extent = boxes[:, axis + 2] - boxes[:, axis]
    scale_match = np.minimum(1., np.divide(span[axis] * 2, np.maximum(extent, 1e-6)))
    support = np.where(coverage >= .25, coverage * scale_match * boxes[:, 4], 0.)
    best = int(np.argmax(support))
    if support[best] <= 0:
        return None
    return {"support": float(support[best]), "detector_score": float(boxes[best, 4]),
            "track_coverage": float(coverage[best]), "box_xyxy": boxes[best, :4].tolist()}


def review_candidate(model: ExternalMeteorDetector, gray: np.ndarray, full_boxes: np.ndarray,
                     start, end) -> dict | None:
    """Use a bounded second view for short candidates that shrink in full-frame inference."""
    full = candidate_support(full_boxes, start, end)
    if full:
        full["view"] = "full_frame"
    height, width = gray.shape
    dimensions = np.array((width, height))
    start_px, end_px = np.array((start, end)) * dimensions
    length = float(np.linalg.norm(end_px - start_px))
    if length == 0 or length > .08 * max(width, height):
        return full
    side = max(128, round(6 * length))
    center = (start_px + end_px) / 2
    lower = np.maximum(0, np.floor(center - side / 2)).astype(int)
    upper = np.minimum(dimensions, np.ceil(center + side / 2)).astype(int)
    extent = upper - lower
    if np.min(extent) < 32:
        return full
    tile = gray[lower[1]:upper[1], lower[0]:upper[0]]
    boxes = model.predict(tile)
    boxes[:, 0:4:2] = (boxes[:, 0:4:2] * extent[0] + lower[0]) / width
    boxes[:, 1:4:2] = (boxes[:, 1:4:2] * extent[1] + lower[1]) / height
    local = candidate_support(boxes, start, end)
    if local and (not full or local["support"] > full["support"]):
        local["view"] = "candidate_crop"
        return local
    return full
