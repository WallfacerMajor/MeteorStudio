"""Read-only source measurements and ordering for video review lists."""
from __future__ import annotations

from collections.abc import Iterable

from video_metrics import trajectory_length_px, visual_impact
from video_workflow import finite_metric


SORT_OPTIONS = (
    ("score", "流星可信度"),
    ("visual", "视觉表现"),
    ("time", "拍摄时间"),
    ("duration", "飞行时长"),
    ("brightness", "峰值亮度"),
    ("bright_area", "爆亮面积"),
    ("length", "轨迹长度"),
)
_SORT_FIELDS = {
    "score": "score", "visual": "visual_impact", "brightness": "detected_brightness",
    "bright_area": "bright_area_px", "length": "length_px",
}
_SORT_KEYS = frozenset(key for key, _ in SORT_OPTIONS) | {"public_model"}


def normalize_sort_key(key, default: str = "score") -> str:
    if isinstance(key, str) and key in _SORT_KEYS:
        return key
    return default if default in _SORT_KEYS else "score"


def restore_sort_preference(key, descending, default: str = "score") -> tuple[str, bool]:
    sort = normalize_sort_key(key, default)
    if key == sort and isinstance(descending, bool):
        return sort, descending
    return sort, sort != "time"


def _info(info, field: str):
    return info.get(field) if isinstance(info, dict) else getattr(info, field, None)


def _frame(value) -> int | None:
    if isinstance(value, bool):
        return None
    number = finite_metric(value)
    return int(number) if number is not None and number.is_integer() else None


def _flight_span(candidate: dict, fps: float) -> tuple[int, int] | None:
    """Return an inclusive-start, exclusive-end interval in source frames."""
    track = candidate.get("track_lifecycle")
    if isinstance(track, dict) and track:
        start = _frame(track.get("flight_start_frame"))
        end = _frame(track.get("flight_end_frame"))
    else:
        start = _frame(candidate.get("frame"))
        end = _frame(candidate.get("last_frame"))
        if start is not None and "last_frame" not in candidate:
            duration = finite_metric(candidate.get("duration_s"))
            if duration is not None and duration > 0:
                end = start + max(1, round(duration * fps)) - 1
    if start is None or end is None or end < start:
        return None
    return start, end + 1


def candidate_sort_metric(candidate: dict, key: str, info) -> float | None:
    """Read one sort measurement without altering the candidate or project."""
    if key == "public_model":
        review = candidate.get("public_track_review")
        return finite_metric(review.get("score")) if isinstance(review, dict) else None
    if key in ("time", "duration"):
        fps = finite_metric(_info(info, "fps"))
        if not fps:
            return None
        if key == "time":
            start = _frame(candidate.get("frame"))
            return start / fps if start is not None else None
        span = _flight_span(candidate, fps)
        return (span[1] - span[0]) / fps if span is not None else None

    value = finite_metric(candidate.get(_SORT_FIELDS.get(key)))
    if value is not None:
        return value
    if key == "visual":
        return visual_impact(candidate, info)
    if key == "length":
        width = _frame(_info(info, "width"))
        height = _frame(_info(info, "height"))
        if width and height and width > 1 and height > 1:
            return trajectory_length_px(candidate.get("lines"), width, height)
    return None


def candidate_group_sort_metric(candidates: Iterable[dict], key: str, info) -> float | None:
    """Combine metrics without counting overlapping flying frames twice."""
    if key == "duration":
        fps = finite_metric(_info(info, "fps"))
        if not fps:
            return None
        spans = sorted(span for row in candidates if (span := _flight_span(row, fps)) is not None)
        if not spans:
            return None
        total = edge = 0
        for start, end in spans:
            total += max(0, end - max(edge, start))
            edge = max(edge, end)
        return total / fps
    measured = (value for row in candidates if (value := candidate_sort_metric(row, key, info)) is not None)
    return min(measured, default=None) if key == "time" else max(measured, default=None)


def sort_metric_key(metric: float | None, descending: bool) -> tuple[bool, float]:
    return (True, 0.) if metric is None else (False, -metric if descending else metric)
