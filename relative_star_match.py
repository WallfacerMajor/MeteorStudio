"""Match measured Siril star centres between cameras with different lenses.

Only relative angular separations are used. No catalogue coordinates, EXIF
timestamps, previous alignment solutions, or ground features enter the fit.
"""

from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from starpoint_bridge.star_geometry import refine, sane_transform


def _rays(points: np.ndarray, shape: tuple[int, int], focal_mm: float,
          sensor_diagonal_mm: float) -> np.ndarray:
    height, width = shape[:2]
    focal_px = focal_mm / sensor_diagonal_mm * np.hypot(width, height)
    rays = np.column_stack(((points[:, 0] - width / 2) / focal_px,
                            (points[:, 1] - height / 2) / focal_px,
                            np.ones(len(points))))
    return rays / np.linalg.norm(rays, axis=1)[:, None]


def _angular_triangles(points: np.ndarray, shape: tuple[int, int],
                       focal_mm: float, sensor_diagonal_mm: float):
    rays = _rays(points, shape, focal_mm, sensor_diagonal_mm)
    neighbors = cKDTree(rays).query(rays, k=min(15, len(rays)))[1]
    indices = np.array(sorted({tuple(sorted((i, int(j), int(k))))
                               for i, near in enumerate(neighbors)
                               for j, k in combinations(near[1:], 2)}))
    if not len(indices):
        raise ValueError("亮星三角形不足")
    tri = rays[indices]
    lengths = np.stack((np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1),
                        np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1),
                        np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1)), axis=1)
    order = np.argsort(lengths, axis=1)
    sides = np.take_along_axis(lengths, order, axis=1)
    indices = np.take_along_axis(indices, order, axis=1)
    valid = ((sides[:, 2] > .005) & (sides[:, 0] > .2 * sides[:, 2])
             & ((sides[:, 0] + sides[:, 1]) > 1.04 * sides[:, 2]))
    features = np.column_stack((sides[valid, :2] / sides[valid, 2:], sides[valid, 2]))
    return features, indices[valid]


def match_star_centers(
    source_stars: np.ndarray,
    target_stars: np.ndarray,
    source_shape: tuple[int, int],
    target_shape: tuple[int, int],
    source_focal_mm: float,
    target_focal_mm: float,
    *,
    source_sensor_diagonal_mm: float = 43.2666,
    target_sensor_diagonal_mm: float = 43.2666,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], dict]:
    """Return verified source→target Siril points in proxy pixel coordinates.

    Input stars should be in descending brightness order, as Siril's PSF
    list is. The seed uses at most 180 bright points; all remaining measured
    points independently verify the proposed transform before final fitting.
    """
    source = np.asarray(source_stars, dtype=np.float32).reshape(-1, 2)
    target = np.asarray(target_stars, dtype=np.float32).reshape(-1, 2)
    if min(len(source), len(target)) < 40:
        raise ValueError("两图均需至少 40 个实测星心")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("星心坐标无效")
    if min(source_focal_mm, target_focal_mm, source_sensor_diagonal_mm, target_sensor_diagonal_mm) <= 0:
        raise ValueError("焦距或传感器尺寸无效")
    count = min(180, len(source), len(target))
    src_features, src_triangles = _angular_triangles(
        source[:count], source_shape, source_focal_mm, source_sensor_diagonal_mm)
    dst_features, dst_triangles = _angular_triangles(
        target[:count], target_shape, target_focal_mm, target_sensor_diagonal_mm)
    distance, nearest = cKDTree(dst_features).query(src_features, k=min(3, len(dst_features)))
    distance = np.atleast_2d(distance)
    nearest = np.atleast_2d(nearest)
    votes = np.zeros((count, count), dtype=np.int32)
    for rank in range(distance.shape[1]):
        good = distance[:, rank] < .016
        if np.any(good):
            np.add.at(votes, (src_triangles[good].ravel(),
                              dst_triangles[nearest[good, rank]].ravel()), 1)
    index = votes.argmax(axis=1)
    strength = votes[np.arange(count), index]
    keep = strength >= 3
    if int(keep.sum()) < 12:
        raise ValueError("跨焦段亮星投票不足")
    proposal_source = source[:count][keep]
    proposal_target = target[:count][index[keep]]
    transform, inliers = cv2.findHomography(
        proposal_source, proposal_target, cv2.USAC_MAGSAC, 3,
        maxIters=200000, confidence=.999)
    if inliers is None or int(inliers.sum()) < 12 or not sane_transform(transform, source, target):
        raise ValueError("跨焦段亮星几何关系未通过验证")

    # The seed was fitted only to the bright subset. Verify on unseen source
    # stars against the target catalogue, without refining the transform.
    hold_source = source[count:]
    if len(hold_source) < 25:
        raise ValueError("独立留出星不足")
    prediction = cv2.perspectiveTransform(hold_source[:, None], transform)[:, 0]
    distance, match_index = cKDTree(target).query(prediction)
    reverse = cKDTree(prediction).query(target)[1]
    held = (distance < 2.) & (reverse[match_index] == np.arange(len(hold_source)))
    held_errors = distance[held]
    if len(held_errors) < 20 or np.median(held_errors) > 1.2 or np.percentile(held_errors, 90) > 2.:
        raise ValueError(f"独立留出星验证失败：{len(held_errors)} 对")
    fitted_source, fitted_target, median_error = refine(
        transform, source, target, {'pw': target_shape[1], 'ph': target_shape[0]})
    diagnostics = {
        "seed_inliers": int(inliers.sum()),
        "holdout_pairs": int(len(held_errors)),
        "holdout_median_error": float(np.median(held_errors)),
        "control_points": int(len(fitted_source)),
        "median_error": float(median_error),
        "source_bounds": [fitted_source.min(axis=0).tolist(), fitted_source.max(axis=0).tolist()],
        "target_bounds": [fitted_target.min(axis=0).tolist(), fitted_target.max(axis=0).tolist()],
    }
    return list(zip(fitted_source, fitted_target)), diagnostics
