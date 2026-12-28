"""Local RGB16 resampling from a verified, rectilinear PTGui project."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import tifffile


FORMAT = "meteor-ptgui-local-rgb16-v1"
_LOCAL_SUFFIX = ".aligned-local.tif"
_MAX_PATCH_PIXELS = 8_000_000


def _camera(project, index):
    group = project["imagegroups"][index]
    lens = project["globallenses"][group["globallens"]]
    params = lens["lens"]["params"]
    if (params["projection"] != "rectilinear" or params.get("mirrored") or params.get("croprectanglesize")
            or any(abs(float(params.get(k, 0))) > 1e-9 for k in ("a", "b", "c"))
            or any(params.get("cropcenteroffset", {}).values())
            or any(lens.get(field, {}).get("params", {}).get(key, 0)
                   for field, keys in (("shift", ("longside", "shortside")),
                                       ("shear", ("hshear", "vshear"))) for key in keys)
            or any(group.get(key) for key in ("individuallens", "individualshift", "individualshear",
                                               "individualcropcenter", "maskbitmap"))):
        raise ValueError("局部对齐暂不支持移轴、裁切或镜头畸变")
    width, height = map(int, group["size"])
    focal = float(params["focallength"]) * math.hypot(width, height) / float(params["sensordiagonal"])
    if min(width, height) < 2 or not math.isfinite(focal) or focal <= 0:
        raise ValueError("PTGui 镜头或图像尺寸无效")
    intrinsics = np.array([[focal, 0., (width - 1) / 2], [0., focal, (height - 1) / 2], [0., 0., 1.]])
    pose = group["position"]["params"]
    if any(pose.get(key, 0) for key in ("vpx", "vpy", "vpd", "vppan", "vptilt")):
        raise ValueError("局部对齐暂不支持视点修正")
    yaw, pitch, roll = np.deg2rad([pose[key] for key in ("yaw", "pitch", "roll")])
    cy, cx, cz = np.cos([yaw, pitch, roll])
    sy, sx, sz = np.sin([yaw, pitch, roll])
    rotate_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rotate_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    rotate_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return (width, height), intrinsics, rotate_y @ rotate_x @ rotate_z


def projective_mapping(project):
    """Compose the solved PTGui cameras in the reference image's pixel grid."""
    if not project.get("hasbeenoptimized") or project["panoramaparams"]["projection"] != "rectilinear":
        raise ValueError("需要已求解的 PTGui 透视工程")
    base_size, base_k, base_rotation = _camera(project, 0)
    source_size, source_k, source_rotation = _camera(project, 1)
    source_to_base = base_k @ base_rotation.T @ source_rotation @ np.linalg.inv(source_k)
    return base_size, source_size, source_to_base


def _points(points, matrix):
    xy = np.asarray(points, dtype=np.float64)
    projected = xy @ matrix[:, :2].T + matrix[:, 2]
    if np.any(projected[..., 2] <= 1e-9) or not np.isfinite(projected).all():
        raise ValueError("流星或验证星点投影超出镜头可见范围")
    return projected[..., :2] / projected[..., 2:]


def _coverage_box(endpoints, width, height, margin):
    lower = np.maximum(0, np.floor(endpoints.min(axis=0) - margin).astype(int))
    upper = np.minimum((width, height), np.ceil(endpoints.max(axis=0) + margin + 1).astype(int))
    x0, y0 = lower
    x1, y1 = upper
    if x1 <= x0 or y1 <= y0 or (x1 - x0) * (y1 - y0) > _MAX_PATCH_PIXELS:
        raise ValueError("流星局部投影超出画幅或范围过大")
    return tuple(map(int, (*lower, *upper)))


def read_projected_roi(source, box, source_size, base_to_source):
    """Sample only a requested destination rectangle at original 16-bit precision."""
    from meteor_composer_core import TIFF_SUFFIXES, read_image, to_uint16
    from panorama_alignment import read_tiff_region

    x0, y0, x1, y1 = box
    width, height = source_size
    result = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.uint16)
    # Limit double-precision coordinate grids even for a full-frame material view.
    pixels = None
    if Path(source).suffix.lower() in TIFF_SUFFIXES:
        try:
            mapped = tifffile.memmap(source, mode="r")
            if mapped.dtype == np.uint16 and mapped.ndim == 3 and mapped.shape[-1] in (3, 4):
                pixels = mapped[..., :3]
        except (OSError, ValueError, TypeError):
            pass
    rows = max(1, min(256, 2_000_000 // (x1 - x0)))
    for top in range(y0, y1, rows):
        bottom = min(top + rows, y1)
        xx = np.arange(x0, x1, dtype=np.float64)[None, :]
        yy = np.arange(top, bottom, dtype=np.float64)[:, None]
        den = base_to_source[2, 0] * xx + base_to_source[2, 1] * yy + base_to_source[2, 2]
        valid = den > 1e-9
        safe_den = np.where(valid, den, 1.)
        sx = (base_to_source[0, 0] * xx + base_to_source[0, 1] * yy + base_to_source[0, 2]) / safe_den
        sy = (base_to_source[1, 0] * xx + base_to_source[1, 1] * yy + base_to_source[1, 2]) / safe_den
        valid &= (sx >= 0) & (sy >= 0) & (sx <= width - 1) & (sy <= height - 1)
        if not valid.any():
            continue
        left = max(0, int(sx[valid].min()) - 2)
        upper = max(0, int(sy[valid].min()) - 2)
        right = min(width, math.ceil(sx[valid].max()) + 3)
        lower = min(height, math.ceil(sy[valid].max()) + 3)
        if pixels is None and Path(source).suffix.lower() in TIFF_SUFFIXES:
            try:
                region = to_uint16(read_tiff_region(Path(source), (left, upper, right, lower)))[..., :3]
            except (ValueError, OSError, TypeError):
                pixels = to_uint16(read_image(Path(source)))
        elif pixels is None:
            pixels = to_uint16(read_image(Path(source)))
        if pixels is not None:
            if pixels.shape[:2] != (height, width):
                raise ValueError("局部投影的原图尺寸已经改变")
            region = pixels[upper:lower, left:right]
        # Keep OpenCV's subpixel quantization identical for a patch and a
        # larger request, including at the edge of a source read rectangle.
        wx = np.where(valid, np.rint(sx * 32) / 32 - left, -2.).astype(np.float32)
        wy = np.where(valid, np.rint(sy * 32) / 32 - upper, -2.).astype(np.float32)
        result[top - y0:bottom - y0] = cv2.remap(region, wx, wy, cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_CONSTANT)
    return result


def _sidecar(path):
    return Path(path).with_suffix(".local-projection.json")


def render_confirmed_rois(project_file, source, tracks, held_out, destination, *, check=None):
    """Validate unseen stars before writing any local 16-bit alignment patch."""
    project = json.loads(Path(project_file).read_text(encoding="utf-8-sig"))["project"]
    size, source_size, matrix = projective_mapping(project)
    inverse = np.linalg.inv(matrix)
    if len(held_out) < 8 or not np.isfinite(held_out).all():
        raise ValueError("可留出的验证星点不足 8 组")
    source_stars, target_stars = np.asarray(held_out, np.float64).transpose(1, 0, 2)
    errors = np.linalg.norm(_points(source_stars, matrix) - target_stars, axis=1)
    median, p90 = float(np.median(errors)), float(np.percentile(errors, 90))
    if median > 1.5 or p90 > 3.0:
        raise ValueError(f"留出星点误差过大（中位 {median:.2f}、P90 {p90:.2f} px）")
    width, height = size
    out_tracks, patches = [], []
    for index, track in enumerate(tracks):
        endpoints = np.asarray([track["start_normalized"], track["end_normalized"]], np.float64)
        projected = _points(endpoints * (np.asarray(source_size) - 1), matrix)
        position = projected / (np.asarray(size) - 1)
        if np.any(position < 0) or np.any(position > 1):
            raise ValueError("已确认流星投影有部分落在参考画幅外")
        vector = projected[1] - projected[0]
        fraction = np.clip(((target_stars - projected[0]) @ vector) / max(1., float(vector @ vector)), 0., 1.)
        distance = np.linalg.norm(target_stars - (projected[0] + fraction[:, None] * vector), axis=1)
        nearby = errors[distance <= max(160, min(size) * .2)]
        if len(nearby) < 2 or np.max(nearby) > 3:
            raise ValueError("流星附近没有足够的留出星点通过复核")
        box = _coverage_box(projected, width, height, 256)
        path = Path(destination).with_name(f"{Path(destination).stem}_track_{index + 1:03}{_LOCAL_SUFFIX}")
        patches.append((path, box))
        out_tracks.append({**track, "aligned_start_normalized": position[0].tolist(),
                           "aligned_end_normalized": position[1].tolist(), "mapping": "ptgui_rectilinear_local"})
    if not patches:
        raise ValueError("没有已确认流星")
    anchor = patches[0][0]
    for path, box in patches:
        if check:
            check()
        tifffile.imwrite(path, read_projected_roi(source, box, source_size, inverse),
                         photometric="rgb", rowsperstrip=64)
    records = [{"file": path.name, "box": box, "aligned_offset_xy": box[:2]} for path, box in patches]
    metadata = {"format": FORMAT, "canvas_size": size, "source_size": source_size,
                "source": str(Path(source).resolve()), "base_to_source": inverse.tolist(),
                "patches": records, "held_out": len(held_out), "median_px": median, "p90_px": p90}
    _sidecar(anchor).write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return anchor, out_tracks, metadata


class LocalProjectedSource:
    """Virtual aligned canvas backed by small files and an on-demand sampler."""

    dtype = np.dtype(np.uint16)

    def __init__(self, anchor, metadata):
        self.anchor = Path(anchor)
        width, height = metadata["canvas_size"]
        self.shape = (height, width, 3)
        self.source = Path(metadata["source"])
        self.source_size = tuple(metadata["source_size"])
        self.inverse = np.asarray(metadata["base_to_source"], dtype=np.float64)
        self.patches = tuple((self.anchor.parent / record["file"], tuple(record["box"]))
                             for record in metadata["patches"])

    @classmethod
    def open(cls, path):
        sidecar = _sidecar(path)
        if not sidecar.is_file():
            if str(path).endswith(_LOCAL_SUFFIX):
                raise ValueError(f"找不到流星局部对齐记录：{sidecar.name}")
            return None
        try:
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if (data["format"] == FORMAT and data["patches"][0]["file"] == Path(path).name
                    and all(Path(record["file"]).name == record["file"] for record in data["patches"])):
                return cls(path, data)
        except (OSError, ValueError, TypeError, KeyError, IndexError):
            pass
        raise ValueError(f"局部对齐记录无法读取：{sidecar.name}")

    def __getitem__(self, index):
        ys, xs = index
        return self.read((xs.start, ys.start, xs.stop, ys.stop))

    def patch_canvas(self):
        """An overview that shows rendered regions without reprojecting the frame."""
        height, width = self.shape[:2]
        scale = min(1., 2048 / max(width, height))
        result = np.zeros((round(height * scale), round(width * scale), 3), dtype=np.uint8)
        for _path, box in self.patches:
            x0, y0, x1, y1 = (round(value * scale) for value in box)
            if x0 < x1 and y0 < y1:
                pixels = self.read(box)
                result[y0:y1, x0:x1] = cv2.resize(pixels, (x1 - x0, y1 - y0),
                                                    interpolation=cv2.INTER_AREA) >> 8
        return result

    def read(self, box):
        x0, y0, x1, y1 = box
        for path, (px, py, ex, ey) in self.patches:
            if px <= x0 < x1 <= ex and py <= y0 < y1 <= ey and path.is_file():
                try:
                    patch = tifffile.memmap(path, mode="r")
                    if patch.dtype == np.uint16 and patch.shape == (ey - py, ex - px, 3):
                        return np.array(patch[y0 - py:y1 - py, x0 - px:x1 - px], copy=True)
                except (OSError, ValueError):
                    pass
        return read_projected_roi(self.source, box, self.source_size, self.inverse)
