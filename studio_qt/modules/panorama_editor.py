"""Point-pair alignment and local preview for the Qt panorama mode."""
from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import json
from pathlib import Path

import cv2
import numpy as np

from meteor_blending import blend_kind
from meteor_composer_core import image_info
from panorama_composite import (
    _blend_roi, _prepare_track, _tiff_info, _track_box, export_data, iter_base_strips,
    projected_track_box, read_base_roi, render_projected_track,
)
from studio_qt.modules.composite_cache import (
    MAX_SAMPLE_BYTES, MAX_SIGNAL_BYTES, NAMESPACE, PendingPatches, file_identity, patch_key, patch_store, unpack,
)


def panorama_info(path):
    path = Path(path)
    stat = path.stat()
    return list(_shape(path, stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns))


@lru_cache(maxsize=32)
def _shape(path, _mtime, _size, _ctime):
    return tuple(_tiff_info(path)["shape"])


def measure_anchors(pairs, source_size):
    if len(pairs) < 4:
        raise ValueError("请配对至少 4 颗分布在不同区域的亮星。")
    source, target = np.asarray(pairs, dtype=np.float64).transpose((1, 0, 2))
    for points in (source, target):
        if len(np.unique(points, axis=0)) != len(points):
            raise ValueError("同一颗星只能配对一次。")
        width, height = np.ptp(points, axis=0)
        area = cv2.contourArea(cv2.convexHull(points.astype(np.float32)))
        if min(width, height) < 6 or area < .1 * width * height:
            raise ValueError("锚星过于集中或接近直线，请在不同区域选星。")
    if np.any(np.ptp(source, axis=0) < np.asarray(source_size) * .08):
        raise ValueError("请在原片的不同区域选择锚星，扩大对应星点的范围。")
    matrix, _ = cv2.findHomography(source, target, method=0)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) < 1e-10:
        raise ValueError("锚星无法定位，请核对各组是否是同一颗星。")
    reprojection = cv2.perspectiveTransform(source[None], matrix)[0]
    residual = np.linalg.norm(reprojection - target, axis=1)
    w, h = source_size
    corners = np.array([[0., 0.], [w, 0.], [w, h], [0., h]])
    denominators = corners @ matrix[2, :2] + matrix[2, 2]
    if np.any(denominators < .03):
        raise ValueError("锚星给出的投影跨过画面边界，请核对配对顺序。")
    return matrix.tolist(), residual


def fit_anchors(pairs, source_size):
    matrix, residual = measure_anchors(pairs, source_size)
    if residual.max() > 8:
        raise ValueError(f"星点配对最大偏差 {residual.max():.1f} 像素，请核对配对或改选轨迹附近亮星。")
    return matrix


@lru_cache(maxsize=8)
def _solution(filename):
    return json.loads(Path(filename).read_text(encoding="utf-8"))


def project_eraser_points(track, points, *, inverse=False):
    matrix = track.get("original_homography") or track.get("alignment_homography")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if matrix is not None:
        matrix = np.asarray(matrix)
        return cv2.perspectiveTransform(points[None], np.linalg.inv(matrix) if inverse else matrix)[0]
    from panorama_alignment import (apply_local_affine, project_sky_mercator, radec_to_source_pixels,
                                    source_pixels_to_radec, target_pixels_to_radec)

    solution = _solution(track["alignment_solution"])
    record = next(item for item in solution["tracks"] if item["id"] == track["id"])
    raw_size = tuple(solution["raw_size"])
    camera = record.get("source_astap", solution["source_astap"])
    params, width, crop = (np.asarray(solution["target_params"]), solution["base_size"][0],
                           tuple(solution.get("crop_x", (0., 1.))))
    if inverse:
        if record.get("local_affine"):
            points = apply_local_affine(points, record["local_affine"], record["affine_origin_xy"], inverse=True)
        radec = target_pixels_to_radec(points, params, width, crop)
        return radec_to_source_pixels(radec, raw_size, camera)[0]
    radec = source_pixels_to_radec(points, raw_size, camera)
    target = project_sky_mercator(radec, params, width, crop)
    if record.get("local_affine"):
        return apply_local_affine(target, record["local_affine"], record["affine_origin_xy"])
    return target


def eraser_polygons(points, width):
    """Represent a round brush sweep by its pixel-space convex segments."""
    centers = np.asarray(points, dtype=np.float64)
    theta = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    circle = (width / 2) * np.stack([np.cos(theta), np.sin(theta)], axis=1)
    stamps = centers[:, None, :] + circle
    if len(stamps) == 1:
        return [stamps[0]]
    return [cv2.convexHull(np.concatenate((a, b)).astype(np.float32))[:, 0, :]
            for a, b in zip(stamps, stamps[1:])]


def panorama_tracks(layers, anchors, originals, use_value, *, replacements=None, verified_visible=(),
                    global_ev=0., automatic=None):
    """Translate saved Qt layers without substituting browsing pixels for originals."""
    tracks = {}
    for layer in layers:
        auto = (automatic or {}).get(layer.id)
        if auto and auto.get("geometry_status") != "verified":
            auto = None
        placement = auto if auto is not None else anchors.get(layer.source)
        source = originals.get(layer.source, layer.source)
        if not placement or source != placement["source"]:
            continue
        sw, sh = placement["source_size"]
        if auto is not None and auto.get("geometry_status") != "verified":
            continue
        if auto is None:
            points = layer.original_points or layer.primary.points
            original = np.asarray(points, dtype=np.float64) * [sw-1, sh-1]
            projected = cv2.perspectiveTransform(original[None], np.asarray(placement["matrix"]))[0]
        else:
            projected = np.asarray(auto.get("target_polyline_xy") or auto["target_endpoints_xy"])
        if projected.ndim != 2 or len(projected) < 2 or not np.isfinite(projected).all():
            continue
        stroke = layer.primary
        kind = blend_kind(stroke.blend_mode_override or "screen")
        sample_matrix = placement.get("matrix")
        sample_size = [sw, sh]
        replacement = (replacements or {}).get(layer.source)
        if sample_matrix is not None and replacement and source == replacement["original"]:
            original_to_external = np.vstack((replacement["raw_to_replacement_affine"], [0, 0, 1]))
            sample_matrix = (np.asarray(sample_matrix) @ np.linalg.inv(original_to_external)).tolist()
            sample_size = replacement["replacement_size"]
        reviewed = layer.id in verified_visible or bool(auto and auto.get("visibility_status") == "sky_verified")
        track = {
            "id": layer.id, "source_raw": source, "source_size": [sw, sh],
            "enabled": layer.visible and (auto is None or reviewed),
            "preview_enabled": layer.visible,
            "status": "verified" if auto is None or reviewed else "review_visibility",
            "anchor_homography": sample_matrix,
            "target_endpoints_xy": projected[[0, -1]].tolist(), "target_polyline_xy": projected.tolist(),
            "mask_width_px": max(1, stroke.width), "feather_px": use_value(stroke, "feather", stroke.feather),
            "exposure_ev": layer.panorama_exposure_ev, "star_removal": stroke.star_removal,
            "blend_mode": kind if kind in ("screen", "add") else "screen",
            "source_origin": "automatic" if auto is not None else "anchor_pairs",
            "geometry_status": "verified",
            "preview_global_exposure_ev": global_ev,
            "visibility_status": "explicit_review" if layer.id in verified_visible else
            auto.get("visibility_status", "unknown") if auto is not None else "unreviewed",
        }
        if auto is not None:
            for field in ("aligned_rgb16", "aligned_offset_xy", "aligned_size", "alignment_solution",
                          "relative_alignment_solution", "alignment_homography", "residual_px", "reason"):
                if field in auto:
                    track[field] = auto[field]
        else:
            track["original_homography"] = placement["matrix"]
            if replacement and source == replacement["original"]:
                track.update(source_raw=replacement["replacement"], source_size=sample_size, original_source=source)
        if layer.panorama_erasures:
            projected_erasures = [project_eraser_points(track, np.asarray(polygon) * [sw-1, sh-1])
                                  for polygon in layer.panorama_erasures]
            track["target_erasures"] = [points.tolist() for points in projected_erasures
                                        if np.isfinite(points).all()]
        tracks[layer.id] = track
    return tracks


def track_in_canvas(track, shape):
    h, w = shape[:2]
    points = [tuple(round(coordinate) for coordinate in point) for point in track["target_polyline_xy"]]
    return any(cv2.clipLine((0, 0, w, h), a, b)[0] for a, b in zip(points, points[1:]))


def export_panorama(snapshot, directory, options, progress, cancel_event=None):
    from background_tasks import CancellationToken

    token = (CancellationToken("qt-panorama-export", 1, cancel_event) if cancel_event is not None else
             CancellationToken("qt-panorama-export", 1))
    placed = snapshot["panorama_tracks"]
    pending = [{"id": layer["id"], "source_raw": snapshot["originals"].get(layer["source"], layer["source"]),
                "enabled": False, "status": "review",
                "reason": snapshot.get("panorama_automatic", {}).get(layer["id"], {}).get("reason")
                or "等待锚星定位或移回画面"}
               for layer in snapshot["layers"] if layer["id"] not in placed]
    data = {
        "base_path": snapshot["base_paths"][0], "base_shape": snapshot["panorama_shape"],
        "tracks": [*placed.values(), *pending], "global_exposure_ev": snapshot.get("panorama_global_ev", 0.),
        "reference_pts": snapshot.get("panorama_pts", ""),
    }
    progress = progress or (lambda *_: None)
    has_ps = options.get("photoshop_layers", False)
    def image_progress(done, total, message):
        if has_ps and total:
            progress(round(done / total * 70), 100, message)
        else:
            progress(done, total, message)

    report = export_data(data, directory, options.get("meteor_layer", False), progress=image_progress,
                         exact_directory=options.get("exact_directory", False),
                         check_cancelled=token.raise_if_cancelled)
    folder = Path(report["output_tiff"]).parent
    result = {"directory": folder, "tiff": [report["output_tiff"]], "jpg": [report["preview_jpg"]]}
    if report.get("meteor_layer_tiff"):
        result["meteor_layer"] = [report["meteor_layer_tiff"]]
    if has_ps:
        from panorama_ps_layers import export_ps_layers_data

        ps = export_ps_layers_data(
            data, folder, check_cancelled=token.raise_if_cancelled,
            progress=lambda done, total, message: progress(70 + round(done / max(1, total) * 30), 100, message))
        result["psb"] = [ps["psb_path"]]
    return result


class PanoramaPreview:
    """Bounded overview with original-depth extraction only around each trail."""

    def __init__(self, path, tracks, frame_cache, *, cancelled=None):
        self.path = path
        self.shape = panorama_info(path)
        self.height, self.width = self.shape[:2]
        self.native_size = self.width, self.height
        self.frame_cache = frame_cache
        self.tracks = tracks
        self.store = patch_store([path, *(track["source_raw"] for track in tracks.values())])
        self.pending_patches = PendingPatches()
        self.pending_signals = {}
        self.prepared = OrderedDict()
        self.prepared_bytes = 0
        scale = min(1., 3000 / max(self.native_size))
        proxy_width, proxy_height = (max(1, round(scale * extent)) for extent in self.native_size)
        self.proxy_size = proxy_width, proxy_height
        self.base_rgb = np.zeros((proxy_height, proxy_width, 3), np.uint16)
        for row, block in iter_base_strips(path):
            if cancelled is not None and cancelled.is_set():
                return
            y0 = round(row * proxy_height / self.height)
            y1 = round((row + len(block)) * proxy_height / self.height)
            if y1 > y0:
                rgb = block[..., :3]
                if block.shape[-1] == 4:
                    rgb = rgb.copy()
                    rgb[block[..., 3] == 0] = 0
                self.base_rgb[y0:y1] = cv2.resize(rgb, (proxy_width, y1-y0), interpolation=cv2.INTER_AREA)

    def bounds(self):
        return {key: _track_box(track, self.shape) for key, track in self.tracks.items()
                if track.get("preview_enabled", track["enabled"])}

    def flush_patches(self):
        self.pending_patches.flush(self.store)
        self.pending_signals.clear()

    def _sample(self, track, box):
        filename = track["source_raw"]
        source_id = file_identity(filename)
        key = patch_key("panorama-sample", source_id, track["anchor_homography"], box)
        cached = (self.pending_patches.get(key, "pixels") or
                  (unpack(self.store.get(NAMESPACE, key), "pixels") if self.store else None))
        if cached:
            return cached[0]
        source = self.frame_cache.frame(filename)
        if list(source.shape[1::-1]) != track["source_size"]:
            raise ValueError("配对后原片尺寸已变化：" + filename)
        pixels = render_projected_track(track, box, source)
        if self.store and pixels.nbytes <= MAX_SAMPLE_BYTES:
            self.pending_patches.remember(key, pixels=pixels)
        return pixels

    def _signal(self, track):
        key = patch_key("panorama-signal", file_identity(track["source_raw"]), track, self.shape)
        if key in self.prepared:
            self.prepared.move_to_end(key)
            return self.prepared[key]
        cached = unpack(self.store.get(NAMESPACE, key), "box", "signal") if self.store else None
        if cached is None:
            prepared = _prepare_track({**track, "enabled": True, "status": "verified"}, self.shape,
                                      track.get("preview_global_exposure_ev", 0.),
                                      projected_reader=self._sample)
            if prepared is None:
                return None
            box, signal, _ = prepared
            cached = box, signal
            if self.store and signal.nbytes <= MAX_SIGNAL_BYTES:
                prior = self.pending_signals.get(track["id"])
                if prior and prior != key:
                    self.pending_patches.discard(prior)
                self.pending_signals[track["id"]] = key
                self.pending_patches.remember(key, box=box, signal=signal)
        self.prepared[key] = cached
        self.prepared_bytes += cached[1].nbytes
        while len(self.prepared) > 1 and self.prepared_bytes > 64 << 20:
            _, value = self.prepared.popitem(last=False)
            self.prepared_bytes -= value[1].nbytes
        return cached

    def compose(self, box):
        from studio_qt.modules.composite_engine import intersection
        x0, y0, x1, y1 = box
        base = read_base_roi(self.path, box)
        result = base[..., :3].copy()
        for key, bounds in self.bounds().items():
            region = intersection(box, bounds)
            if region is None:
                continue
            track = self.tracks[key]
            prepared = self._signal(track)
            if prepared is None:
                continue
            (bx, by, _, _), signal = prepared
            a, b, c, d = region
            part = signal[b-by:d-by, a-bx:c-bx]
            if base.shape[-1] == 4:
                part = part.copy()
                part[base[b-y0:d-y0, a-x0:c-x0, 3] == 0] = 0
            _blend_roi(result[b-y0:d-y0, a-x0:c-x0], part, track["blend_mode"])
        if base.shape[-1] == 4:
            result[base[:, :, 3] == 0] = 0
        pw, ph = self.proxy_size
        proxy_box = (round(x0 * pw / self.width), round(y0 * ph / self.height),
                     round(x1 * pw / self.width), round(y1 * ph / self.height))
        a, b, c, d = proxy_box
        if c <= a or d <= b:
            return None
        return proxy_box, cv2.resize(result, (c-a, d-b), interpolation=cv2.INTER_AREA)


def source_dimensions(path):
    return list(image_info(Path(path))[:2])


def auto_align_panorama(base, pts, tasks, directory, cancel_event, progress):
    from panorama_alignment import solve_panorama_alignment
    from panorama_relative_alignment import solve_relative_alignment

    def check():
        if cancel_event.is_set():
            raise InterruptedError("已取消自动星点对齐")

    placements = {}
    for index, (source, layers) in enumerate(tasks.items()):
        check()
        progress(index, len(tasks), f"正在对齐 {Path(source).name}")
        size = []
        try:
            size = source_dimensions(source)
            scale = np.asarray(size) - 1
            payload = [{"id": layer.id, "raw_endpoints_xy":
                        (np.asarray(layer.original_points or layer.primary.points)[[0, -1]] * scale).tolist()}
                       for layer in layers]
            if pts:
                solved = solve_panorama_alignment(base, pts, source, payload, directory, cancel_event=cancel_event,
                                                  check_cancelled=check)
            else:
                solved = solve_relative_alignment(base, source, payload, directory, check_cancelled=check)
            records = {record["id"]: record for record in solved["tracks"]}
            if solved.get("solution_path"):
                records = {key: {**record, "alignment_solution": solved["solution_path"]}
                           for key, record in records.items()}
        except InterruptedError:
            raise
        except Exception as exc:
            records = {layer.id: {"geometry_status": "review", "reason": str(exc)} for layer in layers}
        check()
        for layer in layers:
            record = records.get(layer.id, {"geometry_status": "review", "reason": "星点解算未返回这条轨迹。"})
            if record.get("geometry_status") == "verified" and not (
                    record.get("aligned_rgb16") and record.get("aligned_offset_xy") is not None
                    and (record.get("target_polyline_xy") or record.get("target_endpoints_xy"))):
                record = {**record, "geometry_status": "review", "reason": "缺少已对齐流星像素或位置。"}
            placements[layer.id] = {**record, "source": source, "source_size": size}
        progress(index + 1, len(tasks), f"已处理 {Path(source).name}")
    return placements


def anchor_detail(path, box):
    pixels = read_base_roi(path, box)
    rgb = pixels[..., :3].copy()
    if pixels.shape[-1] == 4:
        rgb[pixels[..., 3] == 0] = 0
    return rgb


def snap_star(rgb, point, radius):
    """Refine a nearby bright local maximum without forcing an ambiguous click."""
    x, y = point
    h, w = rgb.shape[:2]
    x0, y0 = max(0, round(x) - radius - 3), max(0, round(y) - radius - 3)
    x1, y1 = min(w, round(x) + radius + 4), min(h, round(y) + radius + 4)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return point
    gray = rgb[y0:y1, x0:x1].astype(np.float32).max(axis=2)
    contrast = np.maximum(gray - cv2.GaussianBlur(gray, (0, 0), 2.4), 0.)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    distance = np.hypot(xx - x, yy - y)
    score = np.where(distance <= radius, contrast / (1 + distance / 4), 0.)
    cy, cx = np.unravel_index(np.argmax(score), score.shape)
    if contrast[cy, cx] < max(120, float(np.median(contrast)) * 6):
        return point
    local = (slice(max(0, cy-2), cy+3), slice(max(0, cx-2), cx+3))
    weights = contrast[local]
    grid_y, grid_x = np.indices(contrast.shape)
    return (float((grid_x[local] * weights).sum() / weights.sum() + x0),
            float((grid_y[local] * weights).sum() / weights.sum() + y0))
