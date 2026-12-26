"""Pure candidate feature extraction and ranking helpers.

This module has no Tk, filesystem, or project-state dependencies, allowing the
screening and composition workflows to share one scoring implementation.
"""

from __future__ import annotations

import cv2
import numpy as np


ML_FEATURE_NAMES = [
    "legacy_score", "length_ratio", "mid_x", "mid_y", "abs_horizontal", "abs_vertical",
    "center_mean", "center_median", "center_q90", "center_q99", "center_std",
    "background_mean", "background_q90", "contrast_mean", "contrast_q90",
    "source_contrast", "base_contrast", "inner_outer_ratio", "peak_mean_ratio",
    "smoothness", "gradient_std", "first_second_ratio", "middle_edge_ratio",
    "active95", "active99", "active997", "runs95", "runs99", "runs997",
    "positive_fraction", "negative_fraction", "signed_mean", "signed_q90", "signed_q10",
]


def fixed_position_repeat_ids(tracks: list[dict]) -> set[object]:
    """Return IDs belonging to three-or-more nearby, stationary line tracks.

    ``tracks`` is deliberately a small, UI-free normalized geometry protocol:
    ``id``, ``sequence``, ``start``, ``end`` and an optional normalized
    ``width``.  Points are in image fractions, so captures with different
    proxy sizes can be compared without importing either workspace.  A
    component must be a chronological chain whose consecutive sequence gaps
    are no greater than three.  This rules out a coincidental three-frame
    match assembled from distant captures.
    """
    if len(tracks) < 3:
        return set()

    normalized = []
    for track in tracks:
        try:
            start = np.asarray(track["start"], dtype=np.float64)
            end = np.asarray(track["end"], dtype=np.float64)
            vector = end - start
            length = float(np.linalg.norm(vector))
            sequence = int(track["sequence"])
        except (KeyError, TypeError, ValueError):
            continue
        if length <= 1e-6 or not np.isfinite(length):
            continue
        normalized.append({
            "id": track.get("id"),
            "sequence": sequence,
            "start": start,
            "end": end,
            "center": (start + end) * 0.5,
            "direction": vector / length,
            "length": length,
            "width": max(0.0, float(track.get("width", 0.0) or 0.0)),
        })
    if len(normalized) < 3:
        return set()

    def matches(first: dict, second: dict) -> bool:
        gap = abs(second["sequence"] - first["sequence"])
        if not 0 < gap <= 3:
            return False
        # A line has no intrinsic direction: start/end reversal is equivalent.
        direction = first["direction"]
        other_direction = second["direction"]
        if abs(float(direction @ other_direction)) < np.cos(np.deg2rad(8.0)):
            return False
        length = first["length"]
        other_length = second["length"]
        if not 0.55 <= other_length / max(length, 1e-6) <= 1.82:
            return False
        normal = np.asarray((-direction[1], direction[0]))
        delta = second["center"] - first["center"]
        width = first["width"] + second["width"]
        # Registration can move a narrow residual by a few proxy pixels.  The
        # normalized floors are about 3px on a 700px proxy, while the width and
        # length terms keep broad or slightly fragmented trails comparable.
        across_limit = max(0.0045, width * 0.55, min(length, other_length) * 0.08)
        along_limit = max(0.006, width * 0.75, min(length, other_length) * 0.18)
        if abs(float(delta @ normal)) > across_limit or abs(float(delta @ direction)) > along_limit:
            return False
        # Centre proximity is insufficient for crossing lines.  Require a
        # substantial common projected interval on the first line.
        second_projection = (second["start"] - first["center"]) @ direction
        second_projection_end = (second["end"] - first["center"]) @ direction
        first_start, first_end = -length * 0.5, length * 0.5
        overlap = min(first_end, max(second_projection, second_projection_end)) - max(
            first_start, min(second_projection, second_projection_end)
        )
        return overlap >= min(length, other_length) * 0.48

    # Only captures at most three positions apart can match.  Indexing by
    # sequence avoids comparing every candidate with every capture in a long
    # screening run, while retaining the existing geometry and clique rules.
    by_sequence: dict[int, list[int]] = {}
    for index, track in enumerate(normalized):
        by_sequence.setdefault(track["sequence"], []).append(index)

    neighbors = [set() for _ in normalized]
    for index, first in enumerate(normalized):
        sequence = first["sequence"]
        for gap in (-3, -2, -1, 1, 2, 3):
            for other_index in by_sequence.get(sequence + gap, ()):
                if other_index > index and matches(first, normalized[other_index]):
                    neighbors[index].add(other_index)
                    neighbors[other_index].add(index)

    rejected: set[object] = set()
    # Do not use connected components here. A->B and B->C can each be small
    # registration offsets while A->C has visibly drifted, which is a moving
    # track rather than a stationary residual.  Require a strict three-way
    # clique so every member directly agrees with every other member.
    for anchor, direct_neighbors in enumerate(neighbors):
        ordered = sorted(direct_neighbors)
        for first_offset, first in enumerate(ordered):
            for second in ordered[first_offset + 1:]:
                if second not in neighbors[first]:
                    continue
                trio = (anchor, first, second)
                positions = sorted(normalized[index]["sequence"] for index in trio)
                if len(set(positions)) != 3 or any(
                    later - earlier > 3 for earlier, later in zip(positions, positions[1:])
                ):
                    continue
                rejected.update(normalized[index]["id"] for index in trio)
    return rejected


def count_true_runs(values: np.ndarray) -> int:
    padded = np.pad(values.astype(np.int8), (1, 1))
    return int(np.count_nonzero(np.diff(padded) == 1))


def prepare_ml_maps(source: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, ...]:
    src = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dst = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s2, s98 = np.percentile(src, (2, 98))
    b2, b98 = np.percentile(dst, (2, 98))
    mapped = (src - s2) * float((b98 - b2) / max(5.0, s98 - s2)) + b2
    difference = mapped - dst
    sigma = max(12.0, min(src.shape) / 45.0)
    residual = difference - cv2.GaussianBlur(difference, (0, 0), sigmaX=sigma, sigmaY=sigma)
    magnitude = np.abs(residual)
    limits = np.percentile(magnitude, (95.0, 99.0, 99.7)).astype(np.float32)
    return src, dst, residual, magnitude, limits


def candidate_feature_vector(
    maps: tuple[np.ndarray, ...],
    start: tuple[int, int],
    end: tuple[int, int],
    legacy_score: float,
) -> np.ndarray:
    src, dst, residual, magnitude, limits = maps
    height, width = magnitude.shape
    dx, dy = float(end[0] - start[0]), float(end[1] - start[1])
    length = max(1.0, float(np.hypot(dx, dy)))
    direction = np.array((dx / length, dy / length), dtype=np.float32)
    normal = np.array((-direction[1], direction[0]), dtype=np.float32)
    samples = int(np.clip(round(length * 1.25), 48, 256))
    t = np.linspace(0.0, 1.0, samples, dtype=np.float32)
    center_points = (
        np.array(start, np.float32)[None, :]
        + t[:, None] * np.array((dx, dy), np.float32)[None, :]
    )

    def profile(image: np.ndarray, offset: float) -> np.ndarray:
        points = center_points + normal[None, :] * offset
        xs = points[:, 0].clip(0, width - 1).astype(np.int32)
        ys = points[:, 1].clip(0, height - 1).astype(np.int32)
        return image[ys, xs]

    inner = np.max(np.stack([profile(magnitude, offset) for offset in (-2, 0, 2)]), axis=0)
    outer = np.mean(
        np.stack([profile(magnitude, offset) for offset in (-20, -16, 16, 20)]), axis=0
    )
    source_inner = profile(src, 0)
    source_outer = np.mean(np.stack([profile(src, -16), profile(src, 16)]), axis=0)
    base_inner = profile(dst, 0)
    base_outer = np.mean(np.stack([profile(dst, -16), profile(dst, 16)]), axis=0)
    signed = profile(residual, 0)
    smoothness = float(np.mean(np.abs(np.diff(inner))) / max(1e-3, np.std(inner)))
    gradient_std = float(np.std(np.diff(inner)) / max(1e-3, np.mean(inner)))
    half = max(1, len(inner) // 2)
    first_second = float((np.mean(inner[:half]) + 1e-3) / (np.mean(inner[half:]) + 1e-3))
    edge_count = max(1, len(inner) // 5)
    edge_mean = float((np.mean(inner[:edge_count]) + np.mean(inner[-edge_count:])) * 0.5)
    middle_mean = (
        float(np.mean(inner[edge_count:-edge_count]))
        if len(inner) > edge_count * 2 else float(np.mean(inner))
    )
    active = [inner > float(limit) for limit in limits]
    features = [
        float(legacy_score) / 100.0,
        length / max(width, height),
        (start[0] + end[0]) * 0.5 / max(1, width - 1),
        (start[1] + end[1]) * 0.5 / max(1, height - 1),
        abs(direction[0]), abs(direction[1]),
        float(np.mean(inner)), float(np.median(inner)), float(np.percentile(inner, 90)),
        float(np.percentile(inner, 99)), float(np.std(inner)),
        float(np.mean(outer)), float(np.percentile(outer, 90)),
        float(np.mean(inner) - np.mean(outer)),
        float(np.percentile(inner, 90) - np.percentile(outer, 90)),
        float(np.mean(source_inner - source_outer)), float(np.mean(base_inner - base_outer)),
        float((np.mean(inner) + 1e-3) / (np.mean(outer) + 1e-3)),
        float((np.max(inner) + 1e-3) / (np.mean(inner) + 1e-3)),
        smoothness, gradient_std, first_second,
        float((middle_mean + 1e-3) / (edge_mean + 1e-3)),
        *(float(np.mean(values)) for values in active),
        *(float(count_true_runs(values)) / max(1, len(values)) for values in active),
        float(np.mean(signed > 0)), float(np.mean(signed < 0)), float(np.mean(signed)),
        float(np.percentile(signed, 90)), float(np.percentile(signed, 10)),
    ]
    return np.nan_to_num(
        np.asarray(features, dtype=np.float32), nan=0.0, posinf=1e6, neginf=-1e6
    )


def predict_gradient_boosting(features: np.ndarray, model: dict) -> float:
    raw = float(model["base_raw"])
    for tree in model["trees"]:
        node = 0
        while tree["left"][node] != -1:
            if float(features[tree["feature"][node]]) <= tree["threshold"][node]:
                node = tree["left"][node]
            else:
                node = tree["right"][node]
        raw += float(model["learning_rate"]) * tree["value"][node]
    return float(1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0))))


def calibrate_secondary_candidate_scores(
    candidates: list[tuple[int, tuple[int, int], tuple[int, int], float]],
) -> list[tuple[int, tuple[int, int], tuple[int, int], float]]:
    """Keep a weak short residual available without outranking an obvious meteor."""
    if len(candidates) < 2:
        return candidates

    def length(item) -> float:
        _score, start, end, _legacy = item
        return float(np.hypot(end[0] - start[0], end[1] - start[1]))

    anchor = max(candidates, key=lambda item: (float(item[3]), length(item)))
    anchor_length = length(anchor)
    anchor_legacy = float(anchor[3])
    if anchor_legacy < 85.0 or anchor_length < 1.0:
        return candidates

    calibrated = []
    anchor_midpoint = np.mean(np.asarray((anchor[1], anchor[2]), dtype=np.float32), axis=0)
    # The model often saturates at 94-99 for several unrelated structures.
    # A long, strong source trail with similarly high model confidence should
    # remain among the first four batch suggestions despite those small
    # probability differences.
    anchor_score = min(100, max(int(item[0]) for item in candidates) + 1) if int(anchor[0]) >= 80 else int(anchor[0])
    for item in candidates:
        score, start, end, legacy = item
        item_length = length(item)
        midpoint = np.mean(np.asarray((start, end), dtype=np.float32), axis=0)
        near_anchor = float(np.linalg.norm(midpoint - anchor_midpoint)) <= anchor_length * 0.8
        if item is anchor:
            score = anchor_score
        if (
            item is not anchor
            and float(legacy) < 55.0
            and item_length < anchor_length * 0.38
            and near_anchor
        ):
            score = min(int(score), 49)
        calibrated.append((int(score), start, end, float(legacy)))
    return calibrated
