"""Sparse, full precision meteor compositing on a PTGui panorama.

Alignment owns geometry and materializes small, unblended 16-bit RAW ROIs.
This module owns per-track masks, signal extraction, and strip-wise export.
The original TIFF and RAW files are always read-only.
"""
from __future__ import annotations

from collections import OrderedDict
from datetime import datetime
from functools import lru_cache
import csv
import json
import math
import os
import zlib
from pathlib import Path
from typing import Any

import cv2
import imagecodecs
import numpy as np
import tifffile
from PIL import Image

from panorama_overview_cache import PanoramaOverview


FORMAT = "meteor-panorama-composite-v1"


def _tiff_info(path: Path) -> dict[str, Any]:
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if (len(page.shape) != 3 or page.shape[2] not in (3, 4)
                or page.dtype != np.uint16 or page.photometric != 2
                or page.planarconfig != 1):
            raise ValueError("银拱底图需要 16 位 RGB/RGBA TIFF")
        tag = page.tags.get(34675)
        orientation = page.tags.get(274)
        return {"shape": list(page.shape), "icc": bytes(tag.value) if tag else None,
                "extrasamples": [int(item) for item in page.extrasamples],
                "orientation": int(orientation.value) if orientation else 1,
                "rowsperstrip": int(page.rowsperstrip or 64),
                "resolution": tuple(float(v) for v in page.resolution),
                "resolutionunit": int(page.resolutionunit)}


def read_base_roi(path: str | Path, box: tuple[int, int, int, int]) -> np.ndarray:
    """Decode only compressed strips intersecting a 1:1 display viewport."""
    x0, y0, x1, y1 = map(int, box)
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        height, width, channels = page.shape
        if (page.planarconfig != 1 or
                not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height)):
            raise ValueError("无法读取所选银拱像素区域")
        if page.is_tiled:
            from panorama_alignment import read_tiff_region
            return read_tiff_region(Path(path), (x0, y0, x1, y1))
        result = np.empty((y1-y0, x1-x0, channels), np.uint16)
        rows = int(page.rowsperstrip)
        for index in range(y0 // rows, (y1-1) // rows + 1):
            block = _decode_strip(tif, page, index)
            sy0, sy1 = max(y0, index*rows), min(y1, (index+1)*rows)
            result[sy0-y0:sy1-y0] = block[sy0-index*rows:sy1-index*rows, x0:x1]
    return result


def _decode_strip(tif, page, index: int, encoded: bytes | None = None) -> np.ndarray:
    """Handle PTGui's full padded last strip, which tifffile sizes as short."""
    if encoded is None:
        tif.filehandle.seek(page.dataoffsets[index])
        encoded = tif.filehandle.read(page.databytecounts[index])
    try:
        decoded, _position, _shape = page.decode(encoded, index)
    except imagecodecs.DeflateError:
        if (index != len(page.dataoffsets)-1 or index == 0
                or int(page.compression) not in (8, 32946)):
            raise
        full_bytes = (int(page.rowsperstrip) * page.shape[1] * page.shape[2]
                      * np.dtype(page.dtype).itemsize)
        if len(zlib.decompress(encoded)) != full_bytes:
            raise
        # PTGui pads the last Deflate strip to rowsperstrip. Decode with a
        # full-sized segment shape, then keep only real image rows.
        decoded, _position, _shape = page.decode(encoded, index-1)
    return np.asarray(decoded).reshape(-1, page.shape[1], page.shape[2])


def _encoded_strip(tif, page, index):
    size = page.databytecounts[index]
    tif.filehandle.seek(page.dataoffsets[index])
    encoded = tif.filehandle.read(size)
    if len(encoded) != size:
        raise IOError("底图压缩条带读取不完整")
    return encoded


def iter_base_strips(path: str | Path, include_encoded: bool = False):
    """Yield (row, true pixel rows) without allocating a full panorama."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.is_tiled:
            from panorama_alignment import read_tiff_region
            h, w = page.shape[:2]
            for row in range(0, h, page.tilelength):
                block = read_tiff_region(Path(path), (0, row, w, min(row + page.tilelength, h)))
                yield (row, block, None) if include_encoded else (row, block)
            return
        rows = int(page.rowsperstrip)
        for index in range(len(page.dataoffsets)):
            row = index * rows
            count = min(rows, page.shape[0]-row)
            encoded = _encoded_strip(tif, page, index)
            block = _decode_strip(tif, page, index, encoded)[:count]
            yield (row, block, encoded) if include_encoded else (row, block)


def selection_rows(csv_path: str | Path, night: str, ids: list[str] | None = None,
                   groups: list[str] | None = None, check_duplicates: bool = True) -> list[dict]:
    """Import only explicit, confirmed tracks from the frozen RAW coordinate CSV."""
    wanted = set(ids or [])
    selected = []
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row.get("夜晚") != night or row.get("判断") != "meteor":
                continue
            if wanted and row["id"] not in wanted:
                continue
            if groups and row["组别"] not in groups:
                continue
            source = Path(row["原片路径"])
            if not source.is_file():
                raise FileNotFoundError(source)
            endpoints = [[float(row[key]) for key in ("x1", "y1")],
                         [float(row[key]) for key in ("x2", "y2")]]
            selected.append({"id": row["id"], "night": night,
                             "group": row["组别"], "source_raw": str(source),
                             "source_endpoints_xy": endpoints,
                             "source_shape": [int(row["RAW高"]), int(row["RAW宽"])]})
    if wanted - {row["id"] for row in selected}:
        raise ValueError("所选轨迹未在该夜已确认记录中：" + ", ".join(sorted(wanted - {r['id'] for r in selected})))
    if len({row["id"] for row in selected}) != len(selected):
        raise ValueError("记录含重复轨迹 ID")
    choice_path = Path(csv_path).parent / "跨相机择优表.json"
    if choice_path.is_file():
        choices = json.loads(choice_path.read_text(encoding="utf-8"))
        present = {row["id"] for row in selected}
        by_id = {row["id"]: row for row in selected}
        for group in choices.get("same_event_groups", []):
            for member in group.get("candidate_ids", []):
                if member in by_id:
                    by_id[member]["event_group_id"] = group["group_id"]
                    by_id[member]["preferred_source_id"] = group.get("preferred_id")
        conflicts = [(group["group_id"], group.get("preferred_id"))
                     for group in choices.get("same_event_groups", [])
                     if len(present.intersection(group.get("candidate_ids", []))) > 1]
        if conflicts and check_duplicates:
            group_id, preferred = conflicts[0]
            raise ValueError(f"同一底图不能重复使用同颗跨机流星 {group_id}；建议保留 {preferred} 并重新选行")
    return selected


def _new_track(row: dict) -> dict:
    return {**row, "enabled": False, "status": "awaiting_alignment",
            "reason": "等待星点投影", "target_endpoints_xy": None,
            "aligned_rgb16": None, "aligned_offset_xy": None,
            "alignment_solution": None, "residual_px": None,
            "mask_width_px": 16.0, "feather_px": 5.0,
            "exposure_ev": 0.0, "blend_mode": "screen"}


def create_project(base_path: str | Path, rows: list[dict], output_path: str | Path,
                   night: str) -> Path:
    base = Path(base_path).resolve()
    info = _tiff_info(base)
    if not rows or any(row["night"] != night for row in rows):
        raise ValueError("至少选择一条同夜已确认流星")
    event_groups = [row.get("event_group_id") for row in rows if row.get("event_group_id")]
    if len(event_groups) != len(set(event_groups)):
        raise ValueError("同一张底图重复选择了同颗跨机流星，请只保留一个清晰且可靠对齐的来源")
    output_parent = Path(output_path).resolve().parent
    input_dirs = {base.parent, *(Path(row["source_raw"]).resolve().parent for row in rows)}
    if any(output_parent == folder or folder in output_parent.parents for folder in input_dirs):
        raise ValueError("项目目录必须与输入底图及流星原片目录分开")
    tracks = [_new_track(row) for row in rows]
    project = {"format": FORMAT, "night": night, "base_path": str(base),
               "base_shape": info["shape"], "output_mode": "combined",
               "output_dir": str(output_parent), "anchors": [],
               "global_exposure_ev": 0.0, "tracks": tracks}
    return save_project(project, output_path)


def load_project(path: str | Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != FORMAT or data.get("output_mode") != "combined":
        raise ValueError("无效的银拱合成项目")
    if any(item.get("night") != data["night"] for item in data["tracks"]):
        raise ValueError("项目包含跨夜流星")
    data.setdefault("global_exposure_ev", 0.0)
    if _tiff_info(Path(data["base_path"]))["shape"] != data["base_shape"]:
        raise ValueError("底图尺寸已经变化")
    return data


def save_project(data: dict, path: str | Path) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".writing")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)
    return path


def attach_alignment(data: dict, manifest: dict) -> int:
    """Merge a verified projection result without changing user edits."""
    if Path(manifest["base_path"]).resolve() != Path(data["base_path"]).resolve():
        raise ValueError("对齐底图与合成项目不同")
    records = manifest.get("tracks", [])
    by_id = {item["id"]: item for item in records}
    count = 0
    for track in data["tracks"]:
        found = by_id.get(track["id"])
        if found is None:
            continue
        if Path(found["source_raw"]).resolve() != Path(track["source_raw"]).resolve():
            raise ValueError("对齐轨迹原片不匹配：" + track["id"])
        old_points = track.get("target_endpoints_xy")
        new_points = found.get("target_endpoints_xy")
        same_position = (old_points is not None and new_points is not None
                         and np.asarray(old_points).shape == np.asarray(new_points).shape
                         and np.allclose(old_points,new_points,atol=1.0,rtol=0))
        prior_enabled = bool(track.get("enabled"))
        prior_visibility_status = track.get("visibility_status")
        prior_confirmed = (track.get("status") == "verified"
                           and track.get("visibility_status") in {"explicit_review", "sky_verified"}
                           and track.get("visibility_source") in {"user_confirmed", "explicit_review"}
                           and same_position)
        for key in ("status", "reason", "target_endpoints_xy", "target_polyline_xy",
                    "aligned_rgb16", "aligned_offset_xy", "alignment_solution",
                    "relative_alignment_solution", "residual_px",
                    "geometry_status", "visibility_status", "target_sky_fraction"):
            if key in found:
                track[key] = found[key]
        if not prior_confirmed:
            track.pop("visibility_source", None)
        if found.get("relative_alignment_solution"):
            track["alignment_solution"] = None
        elif found.get("alignment_solution"):
            track["relative_alignment_solution"] = None
        visibility = track.get("visibility_status", "unknown")
        geometry = track.get("geometry_status", found.get("status"))
        if geometry == "verified" and visibility == "sky_verified":
            track["status"] = "verified"
            track["enabled"] = True
        elif geometry == "verified" and prior_confirmed:
            track["status"] = "verified"
            track["visibility_status"] = prior_visibility_status
            track["enabled"] = prior_enabled
        elif geometry == "verified":
            track["status"] = "review_visibility"
            track["enabled"] = False
            track["reason"] = track.get("reason") or "目标天空/地景可见性未确认"
        else:
            track["enabled"] = False
        count += 1
    return count


def projected_track_box(track, canvas_shape):
    """Keep a local source neighborhood for background estimation and feathering."""
    points = np.asarray(track.get("target_polyline_xy") or track["target_endpoints_xy"], dtype=np.float64)
    margin = max(64, math.ceil(track.get("mask_width_px", 16) / 2 + 3 * track.get("feather_px", 5) + 48))
    left, top = np.floor(points.min(axis=0) - margin).astype(int)
    right, bottom = np.ceil(points.max(axis=0) + margin + 1).astype(int)
    box = max(0, left), max(0, top), min(canvas_shape[1], right), min(canvas_shape[0], bottom)
    if box[0] >= box[2] or box[1] >= box[3]:
        return None
    if (box[2] - box[0]) * (box[3] - box[1]) > 24_000_000:
        raise ValueError("锚星投影的局部范围过大，请重新核对星点")
    return tuple(map(int, box))


def render_projected_track(track, box, source):
    x0, y0, x1, y1 = box
    translation = np.array([[1., 0., -x0], [0., 1., -y0], [0., 0., 1.]])
    matrix = np.asarray(track["anchor_homography"], dtype=np.float64)
    return cv2.warpPerspective(source, translation @ matrix, (x1-x0, y1-y0), flags=cv2.INTER_LINEAR)


def projected_track_reader():
    """Read one full-resolution source at a time and project just the track ROI."""
    @lru_cache(maxsize=1)
    def read_source(filename):
        from meteor_composer_core import read_image, to_uint16

        return to_uint16(read_image(Path(filename)))

    def project(track, box):
        source = read_source(track["source_raw"])
        if list(source.shape[1::-1]) != track["source_size"]:
            raise ValueError("配对后原片尺寸已变化：" + track["source_raw"])
        return render_projected_track(track, box, source)

    return project


def panorama_track_weight(track, box):
    x0, y0, x1, y1 = box
    width_px = float(track.get("mask_width_px", 16))
    feather = float(track.get("feather_px", 5))
    if not 0.5 <= width_px <= 1000 or not 0 <= feather <= 1000:
        raise ValueError("蒙版宽度或羽化超出范围：" + track["id"])
    points = np.asarray(track.get("target_polyline_xy") or track["target_endpoints_xy"])
    mask = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
    cv2.polylines(mask, [np.rint(points - (x0, y0)).astype(np.int32)], False,
                  255, max(1, round(width_px)), cv2.LINE_AA)
    if feather:
        mask = cv2.GaussianBlur(mask, (0, 0), max(0.5, feather / 2))
    for polygon in track.get("target_erasures", ()):
        vertices = np.rint((np.asarray(polygon) - (x0, y0)) * 16).astype(np.int32)
        cv2.fillConvexPoly(mask, vertices, 0, cv2.LINE_AA, shift=4)
    return mask.astype(np.float32) / 255.


def _prepare_track(track: dict, canvas_shape: list[int], global_exposure_ev: float = 0.0,
                   *, projected_reader=None) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    if not track.get("enabled") or track.get("status") != "verified":
        return None
    if track.get("anchor_homography") is not None:
        box = projected_track_box(track, canvas_shape)
        if box is None:
            return None
        source = projected_reader(track, box)
        off_x, off_y = box[:2]
    else:
        patch_path = Path(track["aligned_rgb16"])
        if not patch_path.is_file():
            raise FileNotFoundError(patch_path)
        source = tifffile.imread(patch_path)
        off_x, off_y = map(int, track["aligned_offset_xy"])
    if source.dtype != np.uint16 or source.ndim != 3 or source.shape[2] < 3:
        raise ValueError("对齐 ROI 需要 uint16 RGB：" + str(track["id"]))
    source = source[:, :, :3]
    height, width = source.shape[:2]
    x0, y0 = max(0, off_x), max(0, off_y)
    x1, y1 = min(canvas_shape[1], off_x + width), min(canvas_shape[0], off_y + height)
    if x0 >= x1 or y0 >= y1:
        return None
    source = source[y0-off_y:y1-off_y, x0-off_x:x1-off_x]
    points = np.array(track.get("target_polyline_xy") or track["target_endpoints_xy"], dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("无效的目标轨迹端点：" + track["id"])
    weight = panorama_track_weight(track, (x0, y0, x1, y1))
    valid_source = np.any(source != 0, axis=2)
    weight *= valid_source
    if not valid_source.all():
        # A projected RAW can end at the sensor edge inside its rectangular
        # ROI. Fade only the source-supported side of that edge; no pixel is
        # invented in the black, unsupported wedge.
        edge_distance = cv2.distanceTransform(valid_source.astype(np.uint8), cv2.DIST_L2, 3)
        weight *= np.minimum(edge_distance / 14.0, 1.0)
    # Estimate low frequency source sky locally. The line mask gates all
    # positive detail, so no rectangular source background reaches the base.
    source_float = source.astype(np.float32)
    neighbor_path = track.get("aligned_neighbor_rgb16")
    if neighbor_path:
        neighbor = tifffile.imread(neighbor_path)
        if neighbor.shape[:2] != source.shape[:2]:
            raise ValueError("邻帧投影 ROI 尺寸不匹配：" + track["id"])
        background = neighbor[:, :, :3].astype(np.float32)
    else:
        background = cv2.GaussianBlur(source_float, (0, 0), 14.0)
        if not valid_source.all():
            support = cv2.GaussianBlur(valid_source.astype(np.float32), (0, 0), 14.0)
            background /= np.maximum(support[:, :, None], 1e-4)
    signal = np.maximum(source_float - background, 0)
    star_removal = float(track.get("star_removal", 0.0))
    if not 0 <= star_removal <= 100:
        raise ValueError("去星强度超出范围：" + track["id"])
    if star_removal and not neighbor_path:
        # Suppress compact peaks using a line-aligned response. Continuous
        # trails retain more support than isolated stellar PSFs.
        direction = points[-1] - points[0]
        length = float(np.linalg.norm(direction))
        if length > 1:
            angle = math.degrees(math.atan2(direction[1], direction[0]))
            matrix = cv2.getRotationMatrix2D((source.shape[1]/2, source.shape[0]/2), angle, 1)
            rotated = cv2.warpAffine(signal, matrix, (source.shape[1], source.shape[0]),
                                     flags=cv2.INTER_LINEAR)
            continuous = cv2.blur(rotated, (17, 1))
            back = cv2.warpAffine(continuous, cv2.invertAffineTransform(matrix),
                                  (source.shape[1], source.shape[0]), flags=cv2.INTER_LINEAR)
            signal = np.minimum(signal, signal*(1-star_removal/100) + back*star_removal/100)
    signal *= float(2.0 ** (float(global_exposure_ev) + float(track.get("exposure_ev", 0))))
    signal *= weight[:, :, None]
    return (x0, y0, x1, y1), signal, weight


def _track_box(track: dict, canvas_shape: list[int]) -> tuple[int, int, int, int] | None:
    if track.get("anchor_homography") is not None:
        return projected_track_box(track, canvas_shape)
    size = track.get("aligned_size")
    if size is None:
        path = Path(track["aligned_rgb16"])
        with tifffile.TiffFile(path) as tif:
            shape = tif.pages[0].shape
        if len(shape) != 3 or shape[2] < 3:
            raise ValueError("对齐 ROI 需要 RGB TIFF：" + str(path))
        size = shape[1], shape[0]
    x, y = map(int, track["aligned_offset_xy"])
    box = max(0, x), max(0, y), min(canvas_shape[1], x + size[0]), min(canvas_shape[0], y + size[1])
    return box if box[0] < box[2] and box[1] < box[3] else None


def _fresh_track(track: dict, run_dir: Path) -> dict:
    track = dict(track)
    if track.get("relative_alignment_solution"):
        from panorama_relative_alignment import render_relative_track_roi
        rendered = render_relative_track_roi(track["relative_alignment_solution"],
                                             track["source_raw"],track["id"],
                                             str(run_dir / "原片相对星点投影ROI"),
                                             replacement_path=track.get("external_source_path"),
                                             declared_color_space=track.get(
                                                 "external_source_geometry",{}).get("color_space",""))
        track["aligned_rgb16"] = rendered["aligned_rgb16"]
        track["aligned_offset_xy"] = rendered["aligned_offset_xy"]
        track.pop("aligned_size", None)
    elif track.get("alignment_solution"):
        from panorama_alignment import render_aligned_track_roi
        args = (track["alignment_solution"], track["source_raw"], track["id"],
                str(run_dir / "原片投影ROI"))
        rendered = (render_aligned_track_roi(
                        *args, replacement_path=track["external_source_path"],
                        declared_color_space=track.get("external_source_geometry", {}).get("color_space", ""))
                    if track.get("external_source_path") else render_aligned_track_roi(*args))
        track["aligned_rgb16"] = rendered["aligned_rgb16"]
        track["aligned_offset_xy"] = rendered["aligned_offset_xy"]
        track["aligned_size"] = rendered["aligned_size"]
    return track


def _blend_roi(target: np.ndarray, signal: np.ndarray, mode: str) -> None:
    if mode == "screen":
        contribution = signal * (1.0 - target.astype(np.float32) / 65535.0)
    elif mode == "add":
        contribution = signal
    else:
        raise ValueError("无效混合模式")
    target[:] = np.clip(target.astype(np.float32) + contribution, 0, 65535).astype(np.uint16)


_CLASSIC_TIFF_SAFE_BYTES = (1 << 32) - (16 << 20)


def rewrite_classic_tiff(source_path: str | Path, destination_path: str | Path) -> Path:
    """Losslessly rewrap a strip TIFF as classic TIFF without changing pixels.

    The final PTGui strip can contain padded rows; always encode its true rows.
    Existing full strips are passed through when their Deflate predictor matches.
    """
    source = Path(source_path).resolve()
    destination = Path(destination_path).resolve()
    if source == destination or destination.exists():
        raise ValueError("经典 TIFF 输出必须是新的文件，不能覆盖已有图片")
    info = _tiff_info(source)
    with tifffile.TiffFile(source) as tif:
        page = tif.pages[0]
        if page.is_tiled or page.rowsperstrip is None:
            raise ValueError("只支持条带式 16 位 RGB/RGBA TIFF 转存")
        rows = int(page.rowsperstrip)
        predictor = int(page.predictor)
        passthrough = int(page.compression) in (8, 32946) and predictor in (1, 2) and tif.byteorder == "<"
        if sum(page.databytecounts) >= _CLASSIC_TIFF_SAFE_BYTES:
            raise ValueError("压缩数据已接近经典 TIFF 的 4GB 上限；请改用 BigTIFF 或分幅输出")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".writing")
    if temporary.exists():
        raise FileExistsError(temporary)
    total = 0
    try:
        def strips():
            nonlocal total
            for _row, block, encoded in iter_base_strips(source, True):
                if not passthrough or len(block) != rows:
                    encoded_pixels = (imagecodecs.delta_encode(block, axis=-2)
                                      if predictor == 2 else block)
                    encoded = zlib.compress(encoded_pixels.tobytes(order="C"), level=1)
                total += len(encoded)
                if total >= _CLASSIC_TIFF_SAFE_BYTES:
                    raise ValueError("输出超过经典 TIFF 的安全容量；请改用 BigTIFF 或分幅输出")
                yield encoded
        with tifffile.TiffWriter(temporary, bigtiff=False) as writer:
            writer.write(strips(), shape=tuple(info["shape"]), dtype=np.uint16,
                         photometric="rgb", planarconfig="contig",
                         extrasamples=info["extrasamples"] if info["shape"][2] == 4 else None,
                         rowsperstrip=rows, compression=8, predictor=predictor,
                         iccprofile=info["icc"], resolution=info["resolution"],
                         resolutionunit=info["resolutionunit"], metadata=None)
        with tifffile.TiffFile(temporary) as result:
            page = result.pages[0]
            tag = page.tags.get(34675)
            if (result.is_bigtiff or page.shape != tuple(info["shape"]) or page.dtype != np.uint16
                    or (info["icc"] and (tag is None or bytes(tag.value) != info["icc"]))):
                raise IOError("经典 TIFF 文件头、尺寸、位深或 ICC 校验失败")
        if temporary.stat().st_size >= 1 << 32:
            raise ValueError("输出超过经典 TIFF 的 4GB 上限")
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def export_project(project_path: str | Path, output_dir: str | Path,
                   export_meteor_layer: bool = False) -> dict:
    """Stream original 16-bit strips to Photoshop-compatible classic TIFF."""
    return export_data(load_project(project_path), output_dir, export_meteor_layer,
                       project_path=project_path)


def export_data(data: dict, output_dir: str | Path, export_meteor_layer=False, *,
                project_path=None, progress=None, exact_directory=False, check_cancelled=None) -> dict:
    """Export a validated desktop snapshot through the same strip compositor."""
    check = check_cancelled or (lambda: None)
    check()
    base_path = Path(data["base_path"])
    info = _tiff_info(base_path)
    if info["shape"] != data["base_shape"]:
        raise ValueError("底图尺寸已经变化")
    out_root = Path(output_dir).resolve()
    input_dirs = {base_path.parent, *(Path(item["source_raw"]).resolve().parent for item in data["tracks"])}
    if data.get("reference_pts"):
        input_dirs.add(Path(data["reference_pts"]).resolve().parent)
    if any(out_root == folder or folder in out_root.parents for folder in input_dirs):
        raise ValueError("输出目录必须与输入底图及流星原片目录分开")
    run_dir = out_root if exact_directory else out_root / ("银拱合成_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True, exist_ok=exact_directory)
    destination = run_dir / "流星合成_16位.tif"
    ready = [dict(item) for item in data["tracks"] if item.get("enabled") and item.get("status") == "verified"]
    if not ready:
        raise ValueError("没有已验证且启用的流星")
    modes = {track.get("blend_mode", "screen") for track in ready}
    if export_meteor_layer and len(modes) != 1:
        raise ValueError("单张黑底流星层无法精确表示混用滤色与线性减淡；请统一启用轨迹的混合模式后导出")
    layer_mode = next(iter(modes)) if export_meteor_layer else None
    # The saved ROI is for browsing. A formal export asks alignment to project
    # fresh pixels from the original RAW using its recorded solution.
    for index, track in enumerate(ready):
        check()
        ready[index] = _fresh_track(track, run_dir)

    project = projected_track_reader()

    height, width, channels = info["shape"]
    overview_scale = min(1600 / width, 1200 / height, 1.0)
    overview_w = max(1, round(width * overview_scale))
    overview_h = max(1, round(height * overview_scale))
    tracks = []
    for track in ready:
        box = _track_box(track, info["shape"])
        if box is not None:
            tracks.append((track, box))
    if not tracks:
        raise ValueError("已启用流星均在画外或无有效信号")
    layer_path = run_dir / "流星层_黑底_RGB16.tif" if export_meteor_layer else None
    layer_temp_path = run_dir / "流星层_临时条带.bin" if export_meteor_layer else None
    layer_lengths = []
    layer_temp = layer_temp_path.open("wb") if layer_temp_path else None
    try:
      with tifffile.TiffFile(base_path) as source_tif:
        page = source_tif.pages[0]
        strip_rows = int(page.tilelength if page.is_tiled else page.rowsperstrip)
        strip_count = math.ceil(height / strip_rows)
        source_predictor = int(page.predictor)
        predictor = source_predictor if source_predictor in (1, 2) else 2
        passthrough = (not page.is_tiled and int(page.compression) in (8, 32946)
                       and source_predictor == predictor and source_tif.byteorder == "<"
                       and len(page.dataoffsets) == strip_count
                       and all(offset and size for offset, size in zip(page.dataoffsets, page.databytecounts))
                       and sum(page.databytecounts) < _CLASSIC_TIFF_SAFE_BYTES)
        overview = PanoramaOverview(base_path, info, shape=(overview_h, overview_w),
                                    scale=overview_scale, rows=strip_rows)
        check()
        strip_tracks = [[] for _ in range(strip_count)]
        for track, box in tracks:
            for index in range(box[1] // strip_rows, (box[3] - 1) // strip_rows + 1):
                strip_tracks[index].append(track)

        @lru_cache(maxsize=2)
        def blank_layer_strip(count):
            return zlib.compress(bytes(count * width * 3 * 2), level=1)

        def strips():
            encoded_total = 0
            cached: OrderedDict[str, tuple[tuple[int, int, int, int], np.ndarray, np.ndarray]] = OrderedDict()
            cache_limit = 512 * 1024 * 1024
            tiles = iter_base_strips(base_path) if page.is_tiled else None
            for index, candidates in enumerate(strip_tracks):
                check()
                row = index * strip_rows
                count = min(strip_rows, height - row)
                original_encoded = None if tiles is not None else _encoded_strip(source_tif, page, index)

                def read_pixels():
                    if tiles is None:
                        raw = _decode_strip(source_tif, page, index, original_encoded)[:count]
                    else:
                        source_row, raw = next(tiles)
                        if source_row != row:
                            raise IOError("底图条带次序错误")
                    if raw.shape != (count, width, channels):
                        raise IOError("底图条带尺寸错误")
                    return raw

                raw_block = block = layer_rgb = None
                for track in candidates:
                    prepared = cached.get(track["id"])
                    if prepared is None:
                        prepared = _prepare_track(track, info["shape"], data["global_exposure_ev"],
                                                  projected_reader=project)
                        if prepared is None:
                            continue
                        cached[track["id"]] = prepared
                        while len(cached) > 1 and sum(
                                value[1].nbytes + value[2].nbytes for value in cached.values()) > cache_limit:
                            cached.popitem(last=False)
                    else:
                        cached.move_to_end(track["id"])
                    (x0, y0, x1, y1), signal, weight = prepared
                    sy0, sy1 = max(row, y0), min(row+count, y1)
                    if sy0 >= sy1 or not weight[sy0-y0:sy1-y0].any():
                        continue
                    if block is None:
                        raw_block = read_pixels()
                        block = raw_block.copy()
                        if layer_temp is not None:
                            layer_rgb = np.zeros((count, width, 3), np.uint16)
                    target = block[sy0-row:sy1-row, x0:x1, :3]
                    delta = signal[sy0-y0:sy1-y0]
                    if channels == 4:
                        transparent = raw_block[sy0-row:sy1-row, x0:x1, 3] == 0
                        if transparent.any():
                            delta = delta.copy()
                            delta[transparent] = 0
                    _blend_roi(target, delta, track.get("blend_mode", "screen"))
                    if layer_rgb is not None:
                        layer_target = layer_rgb[sy0-row:sy1-row, x0:x1]
                        _blend_roi(layer_target, delta, layer_mode)
                if layer_temp is not None:
                    # Transparent pixels were already excluded for every contribution.
                    encoded_layer = (blank_layer_strip(count) if layer_rgb is None else
                                     zlib.compress(imagecodecs.delta_encode(layer_rgb, axis=-2)
                                                   .astype("<u2", copy=False).tobytes(order="C"), level=1))
                    layer_lengths.append(len(encoded_layer))
                    layer_temp.write(encoded_layer)
                for track_id, (box, _signal, _weight) in list(cached.items()):
                    if box[3] <= row + count:
                        del cached[track_id]
                changed = block is not None
                direct = not changed and passthrough and count == strip_rows
                if not changed and (not direct or not overview.hit):
                    raw_block = block = read_pixels()
                if changed or not overview.hit:
                    overview.put_band(row, raw_block, block)
                if direct:
                    encoded = original_encoded
                else:
                    encoded_pixels = (imagecodecs.delta_encode(block, axis=-2)
                                      if predictor == 2 else block)
                    encoded = zlib.compress(encoded_pixels.astype("<u2", copy=False).tobytes(order="C"), level=1)
                encoded_total += len(encoded)
                if encoded_total >= _CLASSIC_TIFF_SAFE_BYTES:
                    raise ValueError("合成图超过经典 TIFF 的 4GB 安全容量；请分幅或减少条带数据量")
                if progress:
                    progress(row + count, height, "正在写入银拱合成 TIFF…")
                yield encoded

        orientation = [(274, "H", 1, info["orientation"], False)] if info["orientation"] != 1 else ()
        with tifffile.TiffWriter(destination, bigtiff=False, byteorder="<") as writer:
            writer.write(strips(), shape=tuple(info["shape"]), dtype=np.uint16,
                         photometric="rgb", planarconfig="contig",
                         extrasamples=info["extrasamples"] if channels == 4 else None,
                         rowsperstrip=strip_rows, compression=8,
                         predictor=predictor,
                         iccprofile=info["icc"], resolution=info["resolution"],
                         resolutionunit=info["resolutionunit"], metadata=None, extratags=orientation)
      if layer_temp is not None:
          check()
          layer_temp.close()
          layer_temp = None
          if sum(layer_lengths) >= _CLASSIC_TIFF_SAFE_BYTES:
              raise ValueError("黑底流星层超过经典 TIFF 的 4GB 安全容量；请分幅输出")
          def layer_strips():
              with layer_temp_path.open("rb") as stream:
                  for length in layer_lengths:
                      check()
                      encoded = stream.read(length)
                      if len(encoded) != length:
                          raise IOError("流星层临时条带不完整")
                      yield encoded
          with tifffile.TiffWriter(layer_path, bigtiff=False, byteorder="<") as writer:
              writer.write(layer_strips(), shape=(height, width, 3), dtype=np.uint16,
                           photometric="rgb", planarconfig="contig", rowsperstrip=strip_rows,
                           compression=8, predictor=2, iccprofile=info["icc"],
                           resolution=info["resolution"], resolutionunit=info["resolutionunit"],
                           metadata=None, extratags=orientation)
          with tifffile.TiffFile(layer_path) as layer_tif:
              layer_page = layer_tif.pages[0]
              if (layer_tif.is_bigtiff or layer_page.shape != (height, width, 3)
                      or layer_page.dtype != np.uint16 or int(layer_page.compression) != 8):
                  raise IOError("黑底流星层尺寸或位深校验失败")
              tag = layer_page.tags.get(34675)
              if info["icc"] and (tag is None or bytes(tag.value) != info["icc"]):
                  raise IOError("黑底流星层 ICC 校验失败")
      check()
      overview.finish(base_path)
    except Exception:
        destination.unlink(missing_ok=True)
        if layer_path is not None:
            layer_path.unlink(missing_ok=True)
        raise
    finally:
        if layer_temp is not None:
            layer_temp.close()
        if layer_temp_path is not None:
            layer_temp_path.unlink(missing_ok=True)
    with tifffile.TiffFile(destination) as result:
        result_page = result.pages[0]
        if (result.is_bigtiff or result_page.shape != tuple(info["shape"])
                or result_page.dtype != np.uint16 or int(result_page.compression) != 8):
            raise IOError("合成 TIFF 尺寸或位深校验失败")
        tag = result_page.tags.get(34675)
        if info["icc"] and (tag is None or bytes(tag.value) != info["icc"]):
            raise IOError("合成 TIFF ICC 校验失败")
    preview_path = run_dir / "融合预览.jpg"
    Image.fromarray(overview.pixels, "RGB").save(preview_path, quality=94, subsampling=0)
    labeled = overview.pixels.copy()
    for track, _box in tracks:
        points = track.get("target_endpoints_xy")
        if not points:
            continue
        p0, p1 = [tuple(round(v*overview_scale) for v in point) for point in points]
        cv2.line(labeled, p0, p1, (110, 220, 120), 2, cv2.LINE_AA)
        origin_tag = "EXT" if track.get("external_source_path") else "RAW"
        cv2.putText(labeled, origin_tag + ":" + track["id"][-18:], p0, cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (110, 220, 120), 1, cv2.LINE_AA)
    labeled_path = run_dir / "来源标注.jpg"
    Image.fromarray(labeled, "RGB").save(labeled_path, quality=94, subsampling=0)
    report = {"project_path": str(Path(project_path).resolve()) if project_path else None,
              "reference_pts": data.get("reference_pts"),
              "base_path": str(base_path), "output_tiff": str(destination),
              "meteor_layer_tiff": str(layer_path) if layer_path else None,
              "meteor_layer_blend_mode": layer_mode,
              "preview_jpg": str(preview_path), "labeled_jpg": str(labeled_path),
              "shape": info["shape"], "composed_ids": [item[0]["id"] for item in tracks],
              "sources": [{"id": track["id"], "source_raw": track["source_raw"],
                           "external_source_path": track.get("external_source_path"),
                           "source_origin": track.get("source_origin", "original_raw"),
                           "global_exposure_ev": data["global_exposure_ev"],
                           "track_exposure_ev": track.get("exposure_ev", 0),
                           "effective_exposure_ev": data["global_exposure_ev"] + track.get("exposure_ev", 0),
                           "blend_mode": track.get("blend_mode", "screen"),
                           "mask_width_px": track.get("mask_width_px"),
                           "feather_px": track.get("feather_px"),
                           "target_endpoints_xy": track.get("target_endpoints_xy")}
                          for track, _box in tracks],
              "pending": [{"id": item["id"], "reason": item.get("reason", item["status"])}
                          for item in data["tracks"]
                          if item["id"] not in {track["id"] for track, _box in tracks}]}
    (run_dir / "来源记录.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def cli_create(payload: dict) -> dict:
    if not payload.get("ids") and not payload.get("groups"):
        raise ValueError("请明确选择轨迹 ID 或组，避免把整晚照片自动当作已确认合成")
    rows = selection_rows(payload["selection_csv"], payload["night"],
                          payload.get("ids"), payload.get("groups"))
    out = Path(payload["output_dir"]).resolve()
    path = out / ("银拱项目_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    project_path = create_project(payload["base"], rows, path, payload["night"])
    return {"project_path": str(project_path), "tracks": len(rows),
            "base_shape": load_project(project_path)["base_shape"]}


def cli_append(payload: dict) -> dict:
    """Append confirmed same-night tracks without changing existing edits or geometry."""
    if not payload.get("ids") and not payload.get("groups"):
        raise ValueError("请明确选择追加的轨迹 ID 或组")
    data = load_project(payload["project_path"])
    rows = selection_rows(payload["selection_csv"], data["night"],
                          payload.get("ids"), payload.get("groups"), check_duplicates=False)
    existing_ids = {track["id"] for track in data["tracks"]}
    overlap = existing_ids.intersection(row["id"] for row in rows)
    if overlap:
        raise ValueError("项目已包含轨迹：" + ", ".join(sorted(overlap)))
    all_groups = [track.get("event_group_id") for track in data["tracks"]]
    all_groups.extend(row.get("event_group_id") for row in rows)
    chosen_groups = [group for group in all_groups if group]
    if len(chosen_groups) != len(set(chosen_groups)):
        raise ValueError("同一底图不能重复使用同颗跨机流星")
    target = Path(payload["output_dir"]).resolve() / (
        "银拱项目_追加_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    protected = {Path(data["base_path"]).resolve().parent,
                 *(Path(track["source_raw"]).resolve().parent for track in data["tracks"]),
                 *(Path(row["source_raw"]).resolve().parent for row in rows)}
    if any(target.parent == folder or folder in target.parent.parents for folder in protected):
        raise ValueError("项目目录必须与输入底图及流星原片目录分开")
    data["tracks"].extend(_new_track(row) for row in rows)
    save_project(data, target)
    return {"project_path": str(target), "added_ids": [row["id"] for row in rows],
            "tracks": len(data["tracks"])}


def cli_inspect(payload: dict) -> dict:
    data = load_project(payload["project_path"])
    return {"project_path": str(Path(payload["project_path"]).resolve()),
            "base_path": data["base_path"], "base_shape": data["base_shape"],
            "night": data["night"], "anchors": data.get("anchors", []),
            "global_exposure_ev": data.get("global_exposure_ev", 0.0),
            "tracks": [{**{key: track.get(key) for key in
                        ("id", "group", "source_raw", "external_source_path", "source_origin",
                         "enabled", "status", "reason",
                         "residual_px", "target_endpoints_xy", "mask_width_px", "feather_px",
                         "exposure_ev")},
                        "effective_exposure_ev": float(data.get("global_exposure_ev", 0))
                         + float(track.get("exposure_ev", 0))}
                       for track in data["tracks"]]}


def cli_attach(payload: dict) -> dict:
    data = load_project(payload["project_path"])
    manifest = json.loads(Path(payload["alignment_manifest"]).read_text(encoding="utf-8"))
    count = attach_alignment(data, manifest)
    if not count:
        raise ValueError("对齐文件未匹配任何项目轨迹")
    target = Path(payload["output_dir"]).resolve() / (
        "银拱项目_对齐_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    save_project(data, target)
    return {"project_path": str(target), "matched_tracks": count}


def cli_export(payload: dict) -> dict:
    return export_project(payload["project_path"], payload["output_dir"],
                          payload.get("export_meteor_layer", False))


def preview_roi(project_path: str | Path, box: tuple[int, int, int, int],
                output_dir: str | Path) -> dict:
    """Render a target 1:1 crop through the same RAW and blend path as export."""
    data = load_project(project_path)
    info = _tiff_info(Path(data["base_path"]))
    x0, y0, x1, y1 = map(int, box)
    h, w = info["shape"][:2]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h) or (x1-x0)*(y1-y0) > 16_000_000:
        raise ValueError("1:1 预览区域无效或超过 1600 万像素")
    output = Path(output_dir).resolve()
    input_dirs = {Path(data["base_path"]).parent,
                  *(Path(item["source_raw"]).parent for item in data["tracks"])}
    if any(output == folder or folder in output.parents for folder in input_dirs):
        raise ValueError("预览输出目录须与输入素材分开")
    run_dir = output / ("银拱局部预览_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True)
    original = read_base_roi(data["base_path"], (x0, y0, x1, y1))
    result = original.copy()
    composed = []
    for item in data["tracks"]:
        if not item.get("enabled") or item.get("status") != "verified":
            continue
        old_box = _track_box(item, info["shape"])
        if old_box is None or old_box[2] <= x0 or old_box[0] >= x1 or old_box[3] <= y0 or old_box[1] >= y1:
            continue
        track = _fresh_track(item, run_dir)
        prepared = _prepare_track(track, info["shape"], data["global_exposure_ev"])
        if prepared is None:
            continue
        (tx0, ty0, tx1, ty1), signal, _weight = prepared
        ax, ay, bx, by = max(x0, tx0), max(y0, ty0), min(x1, tx1), min(y1, ty1)
        if bx <= ax or by <= ay:
            continue
        target = result[ay-y0:by-y0, ax-x0:bx-x0, :3]
        delta = signal[ay-ty0:by-ty0, ax-tx0:bx-tx0]
        if result.shape[2] == 4:
            transparent = original[ay-y0:by-y0, ax-x0:bx-x0, 3] == 0
            if transparent.any():
                delta = delta.copy()
                delta[transparent] = 0
        _blend_roi(target, delta, track.get("blend_mode", "screen"))
        composed.append(track["id"])
    original_path = run_dir / "原底_1比1.png"
    preview_path = run_dir / "融合_1比1.png"
    Image.fromarray(np.right_shift(original[:, :, :3], 8).astype(np.uint8), "RGB").save(original_path)
    Image.fromarray(np.right_shift(result[:, :, :3], 8).astype(np.uint8), "RGB").save(preview_path)
    tiff_path = run_dir / "融合局部_16位.tif"
    tifffile.imwrite(tiff_path, result, photometric="rgb",
                     extrasamples=info["extrasamples"] if result.shape[2] == 4 else None,
                     iccprofile=info["icc"], compression="deflate")
    return {"project_path": str(Path(project_path).resolve()), "box": [x0, y0, x1, y1],
            "base_png": str(original_path), "preview_png": str(preview_path),
            "roi_tiff": str(tiff_path), "composed_ids": composed}


def cli_preview_roi(payload: dict) -> dict:
    return preview_roi(payload["project_path"], payload["box"], payload["output_dir"])


def cli_edit(payload: dict) -> dict:
    data = load_project(payload["project_path"])
    action = payload["action"]
    track_id = payload.get("track_id")
    track_ids = payload.get("track_ids") or ([track_id] if track_id else [])
    if track_id and payload.get("track_ids"):
        raise ValueError("track_id 与 track_ids 只能选一种")
    if len(track_ids) != len(set(track_ids)):
        raise ValueError("重复的流星 ID")
    selected = [item for item in data["tracks"] if item["id"] in track_ids]
    track = selected[0] if selected else None
    if action == "set_anchors":
        anchors = payload.get("anchors", [])
        if len(anchors) < 4 or len({item["name"] for item in anchors}) != len(anchors):
            raise ValueError("至少选择四颗不同亮星锚点")
        h, w = data["base_shape"][:2]
        for item in anchors:
            if (not 0 <= float(item["x"]) < w or not 0 <= float(item["y"]) < h
                    or not 0 <= float(item["ra_deg"]) < 360
                    or not -90 <= float(item["dec_deg"]) <= 90):
                raise ValueError("亮星坐标超出范围")
        data["anchors"] = anchors
    elif action == "global_exposure":
        value = payload.get("global_exposure_ev")
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not -8 <= value <= 8):
            raise ValueError("全部流星曝光必须在 -8 到 +8 EV")
        data["global_exposure_ev"] = float(value)
    elif track is None or len(selected) != len(track_ids):
        raise ValueError("项目中没有所选轨迹：" + ", ".join(track_ids))
    elif action == "confirm_visible":
        if len(selected) != 1:
            raise ValueError("可见性必须逐条核对确认")
        if track.get("geometry_status", track.get("status")) != "verified" or not track.get("aligned_rgb16"):
            raise ValueError("该流星没有可用的实星对齐结果")
        track["visibility_status"] = "explicit_review"
        track["visibility_source"] = "explicit_review"
        track["status"] = "verified"
        track["enabled"] = True
        track["reason"] = "已在目标底图核对可见"
    elif action == "set":
        changes = payload.get("changes", {})
        if len(selected) > 1 and set(changes) != {"exposure_ev"}:
            raise ValueError("多选只允许单独调整这一组流星的曝光 EV")
        allowed = {"enabled", "mask_width_px", "feather_px", "exposure_ev",
                   "blend_mode", "star_removal", "target_endpoints_xy"}
        if not changes or set(changes) - allowed:
            raise ValueError("不支持的流星调整字段")
        for key, value in changes.items():
            if key == "enabled":
                if not isinstance(value, bool) or (value and any(item.get("status") != "verified" for item in selected)):
                    raise ValueError("只有确认可见且星点对齐的流星才能启用")
            elif key in {"mask_width_px", "feather_px", "exposure_ev", "star_removal"}:
                bounds = {"mask_width_px": (.5, 1000), "feather_px": (0, 1000),
                          "exposure_ev": (-8, 8), "star_removal": (0, 100)}[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not bounds[0] <= value <= bounds[1]:
                    raise ValueError(key + " 超出范围")
            elif key == "blend_mode" and value not in {"screen", "add"}:
                raise ValueError("混合模式只能为 screen/add")
            elif key == "target_endpoints_xy":
                points = np.asarray(value, dtype=float)
                if points.shape != (2, 2) or not np.isfinite(points).all():
                    raise ValueError("目标轨迹端点需要两个 [x,y] 坐标")
        for item in selected:
            item.update(changes)
    else:
        raise ValueError("未知编辑操作")
    target = Path(payload["output_dir"]).resolve() / (
        "银拱项目_编辑_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".json")
    save_project(data, target)
    return {"project_path": str(target), "track_ids": track_ids,
            "status": track.get("status") if track else None,
            "enabled": track.get("enabled") if track else None,
            "global_exposure_ev": data["global_exposure_ev"]}
