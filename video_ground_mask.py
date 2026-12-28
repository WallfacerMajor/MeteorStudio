"""Read-only source-video ground exclusion for the *next* meteor scan only.

The saved PNG is a compact binary mask at review resolution. White pixels are
excluded from detection; source frames and rendered output are never changed.
"""
from __future__ import annotations

import base64
from pathlib import Path
import threading

import cv2
import numpy as np


class VideoGroundSamples:
    """Collect full-clip variance during the lightweight monochrome scan."""

    def __init__(self):
        from sky_sequence import SceneLightVariance

        self.variance = SceneLightVariance(192)
        self.lock = threading.Lock()

    def observe(self, frame):
        with self.lock:
            self.variance.update(frame, bgr=True)

    def finish(self, path, info, cancel_event=None):
        if self.variance.count < 3 or not path.is_file():
            return None
        return video_ground_evidence(path, info=info, light_variance=self.variance.variance(),
                                     cancel_event=cancel_event)


def sample_ground_evidence(collect, count, fps, *, frame_index=None, light_variance=None,
                           progress=None, cancel_event=None):
    """Sample the whole clip and denoise each of its representative windows."""
    from night_sky import resize_long_edge
    from sky_sequence import SceneLightVariance, _stack_rgb, estimate_ground

    if count < 3:
        return None
    window = min(5, count)
    groups = min(max(1, count // window), 9 if count / max(fps, 1) > 120 else 5)
    # Include the selected preview, but don't build the scene around an
    # individual candidate or an instantaneous moving headlight.
    starts = set(np.rint(np.linspace(0, count - window, groups)).astype(int))
    if frame_index is not None:
        starts.add(max(0, min(count - window, int(frame_index) - window // 2)))
    starts = sorted(starts)
    variance = SceneLightVariance()
    panels = []
    short_samples = []

    def project(frame):
        return cv2.cvtColor(resize_long_edge(frame, 800), cv2.COLOR_BGR2RGB)

    def check():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("扫描已取消")

    for number, start in enumerate(starts):
        check()
        frames = collect(start, start + window, project)
        if frames:
            panels.append(_stack_rgb(frames))
            if len(starts) < 3:
                short_samples.extend(frames)
        if light_variance is None:
            for frame in frames:
                variance.update(frame)
        if progress is not None:
            progress(round(18 * (number + 1) / len(starts)), "正在分析地景与全片灯光变化")
    samples = panels if len(panels) >= 3 else short_samples
    return estimate_ground(samples, maximum=800,
                           light_variance=variance.variance() if light_variance is None else light_variance,
                           check=check)


def video_ground_evidence(video_path, *, info=None, frame_index=None, light_variance=None,
                          progress=None, cancel_event=None):
    """Read-only scene evidence for an uncut, fixed-camera video."""
    from video_meteor_core import probe_video
    from video_review_windows import ReviewWindowCursor

    source = Path(video_path)
    info = probe_video(source) if info is None else info
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        cap.release()
        return None
    try:
        cursor = ReviewWindowCursor(cap, source, info)

        def collect(start, stop, project):
            if not cursor.advance_to(start):
                cursor.seek(start)
            output = []
            for _ in range(start, stop):
                ok, frame = cursor.read()
                if not ok:
                    return []
                output.append(project(frame))
            return output

        return sample_ground_evidence(collect, info.frames, info.fps, frame_index=frame_index,
                                      light_variance=light_variance, progress=progress,
                                      cancel_event=cancel_event)
    finally:
        cap.release()


def encode_mask(mask: np.ndarray) -> dict:
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("地景蒙版必须是 8 位单通道图像")
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    ok, encoded = cv2.imencode(".png", binary)
    if not ok:
        raise ValueError("地景蒙版编码失败")
    return {"version": 1, "width": int(binary.shape[1]), "height": int(binary.shape[0]),
            "png_base64": base64.b64encode(encoded).decode("ascii")}


def decode_mask(spec: dict | None, width: int, height: int) -> np.ndarray:
    """Return a binary exclusion bitmap at requested scan/display dimensions."""
    if width <= 0 or height <= 0:
        raise ValueError("地景蒙版尺寸无效")
    if not spec:
        return np.zeros((height, width), np.uint8)
    if not isinstance(spec, dict) or spec.get("version") != 1:
        raise ValueError("地景蒙版版本无效")
    raw = base64.b64decode(spec["png_base64"], validate=True)
    mask = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != (int(spec["height"]), int(spec["width"])):
        raise ValueError("地景蒙版内容无效")
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def paint_mask(spec: dict | None, points: list[tuple[float, float]],
               source_width: int, source_height: int, brush_px: int,
               erase: bool = False) -> dict:
    """Paint a normalized source-coordinate stroke; callers retain old specs for undo."""
    if not points or brush_px < 1:
        raise ValueError("画笔参数无效")
    width = min(960, source_width)
    height = max(2, round(source_height * width / source_width / 2) * 2)
    mask = decode_mask(spec, width, height)
    vertices = []
    for x, y in points:
        if not np.isfinite(x) or not np.isfinite(y):
            raise ValueError("画笔坐标无效")
        vertices.append((round(np.clip(x, 0, 1) * (width - 1)),
                         round(np.clip(y, 0, 1) * (height - 1))))
    diameter = max(1, round(brush_px * width / source_width))
    color = 0 if erase else 255
    if len(vertices) == 1:
        cv2.circle(mask, vertices[0], max(1, diameter // 2), color, -1, cv2.LINE_AA)
    else:
        cv2.polylines(mask, [np.asarray(vertices, np.int32)], False, color,
                      diameter, cv2.LINE_AA)
        for vertex in (vertices[0], vertices[-1]):
            cv2.circle(mask, vertex, max(1, diameter // 2), color, -1, cv2.LINE_AA)
    return encode_mask(mask)


def suggest_mask(video_path: str | Path, frame_index: int) -> tuple[dict, str]:
    """Offer high-confidence ground for editing, with the skyline left open."""
    from video_meteor_core import probe_video

    info = probe_video(Path(video_path))
    width = min(960, info.width)
    height = max(2, round(info.height * width / info.width / 2) * 2)
    empty = encode_mask(np.zeros((height, width), np.uint8))
    try:
        evidence = video_ground_evidence(video_path, info=info, frame_index=frame_index)
    except (OSError, ValueError, RuntimeError, cv2.error):
        evidence = None
    if evidence is None:
        return empty, "未得到可靠天空范围，使用有效整图扫描。可手绘地景。"
    ground = cv2.resize(evidence.ground, (width, height), interpolation=cv2.INTER_LINEAR)
    mask = (ground >= .91).astype(np.uint8) * 255
    if not mask.any():
        return empty, "没有足够明确的地景区域，使用有效整图扫描。可手绘地景。"
    return encode_mask(mask), "已根据多帧预填地景并留出天际线，可补画或擦除。"
