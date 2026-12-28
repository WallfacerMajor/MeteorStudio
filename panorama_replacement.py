"""Read-only geometric and colour checks for externally adjusted RAW exports."""
from __future__ import annotations

import io
import json
import math
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import tifffile
from PIL import ImageCms

from meteor_composer_core import RAW_SUFFIXES, image_info, read_image, to_uint16
from meteor_raw_io import read_rgb


def _tiff_info(path: Path, declared_color_space: str) -> tuple[int, int]:
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        if len(page.shape) != 3 or page.shape[2] != 3 or page.dtype != np.uint16 or page.planarconfig != 1:
            raise ValueError("外调素材必须是 16 位 RGB 连续像素 TIFF")
        orientation = page.tags.get("Orientation")
        if orientation is not None and int(orientation.value) != 1:
            raise ValueError("外调 TIFF 含旋转方向标签；请导出为已定向像素")
        icc_tag = page.tags.get("InterColorProfile") or page.tags.get(34675)
        if icc_tag:
            try:
                name = ImageCms.getProfileName(ImageCms.ImageCmsProfile(io.BytesIO(bytes(icc_tag.value))))
            except Exception as exc:
                raise ValueError("外调 TIFF 的 ICC 配置无法读取") from exc
            if "srgb" not in name.casefold():
                raise ValueError(f"外调 TIFF ICC 为 {name.strip()}；当前 RAW 解码采用 sRGB，请先导出 sRGB 16 位 TIFF")
        elif declared_color_space.casefold() != "srgb":
            raise ValueError("外调 TIFF 未嵌入 ICC；请显式确认它以 sRGB 导出")
        return int(page.imagewidth), int(page.imagelength)


def _enhance(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.normalize(cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 9)),
                         None, 0, 255, cv2.NORM_MINMAX)


@lru_cache(maxsize=8)
def _verify_cached(raw_path: str, replacement_path: str, raw_mtime: int,
                   replacement_mtime: int, declared_color_space: str) -> dict:
    raw = Path(raw_path)
    replacement = Path(replacement_path)
    raw_width, raw_height, _, _ = image_info(raw)
    target_width, target_height = _tiff_info(replacement, declared_color_space)
    if (abs(raw_width-target_width) > 64 or abs(raw_height-target_height) > 64
            or (raw_width > raw_height) != (target_width > target_height)):
        raise ValueError(f"外调 TIFF 尺寸/方向不匹配：RAW {raw_width}×{raw_height}，TIFF {target_width}×{target_height}")
    raw_rgb = (read_rgb(raw, output_bps=8) if raw.suffix.lower() in RAW_SUFFIXES else
               np.right_shift(to_uint16(read_image(raw)), 8).astype(np.uint8))
    adjusted16 = tifffile.imread(replacement)
    if adjusted16.shape != (target_height, target_width, 3):
        raise ValueError("外调 TIFF 像素形状与文件头不一致")
    proxy_width = min(1400, raw_width, target_width)
    raw_proxy = cv2.resize(raw_rgb, (proxy_width, round(raw_height*proxy_width/raw_width)),
                           interpolation=cv2.INTER_AREA)
    adjusted8 = np.right_shift(adjusted16, 8).astype(np.uint8)
    target_proxy = cv2.resize(adjusted8, (proxy_width, round(target_height*proxy_width/target_width)),
                              interpolation=cv2.INTER_AREA)
    del raw_rgb, adjusted16, adjusted8
    sift = cv2.SIFT_create(nfeatures=10000, contrastThreshold=.006)
    a, da = sift.detectAndCompute(_enhance(raw_proxy), None)
    b, db = sift.detectAndCompute(_enhance(target_proxy), None)
    if da is None or db is None:
        raise ValueError("外调 TIFF 与 RAW 未检测到足够相同星点")
    groups = cv2.BFMatcher().knnMatch(da, db, k=2)
    good = [pair[0] for pair in groups if len(pair) == 2 and pair[0].distance < .8*pair[1].distance]
    if len(good) < 40:
        raise ValueError(f"外调 TIFF 与 RAW 只有 {len(good)} 对星点候选")
    source = np.float32([a[match.queryIdx].pt for match in good])
    target = np.float32([b[match.trainIdx].pt for match in good])
    model, mask = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC,
                                               ransacReprojThreshold=2.5, maxIters=50000,
                                               refineIters=20)
    if model is None or mask is None:
        raise ValueError("外调 TIFF 与 RAW 星点几何不相符")
    inliers = np.flatnonzero(mask.ravel())
    spread = np.ptp(source[inliers], axis=0)
    if len(inliers) < 30 or spread[0] < raw_proxy.shape[1]*.35 or spread[1] < raw_proxy.shape[0]*.25:
        raise ValueError(f"外调 TIFF 与 RAW 的星点内点/覆盖不足：{len(inliers)} 对")
    ordered = inliers[np.argsort(source[inliers, 0]+source[inliers, 1]*.37)]
    train = ordered[np.arange(len(ordered)) % 4 != 0]
    held = ordered[np.arange(len(ordered)) % 4 == 0]
    fitted, _ = cv2.estimateAffinePartial2D(source[train], target[train], method=cv2.RANSAC,
                                            ransacReprojThreshold=2, maxIters=50000,
                                            refineIters=20)
    if fitted is None:
        raise ValueError("外调 TIFF 的留出星点拟合失败")
    predicted = cv2.transform(source[held, None, :], fitted)[:, 0, :]
    errors = np.linalg.norm(predicted-target[held], axis=1)
    median, p90 = float(np.median(errors)), float(np.percentile(errors, 90))
    # Convert proxy-pixel transform to true RAW -> TIFF pixel coordinates.
    s = np.diag([proxy_width/raw_width, raw_proxy.shape[0]/raw_height, 1.])
    t = np.diag([target_width/proxy_width, target_height/target_proxy.shape[0], 1.])
    full = t @ np.vstack((fitted, [0., 0., 1.])) @ s
    affine = full[:2]
    scale = math.hypot(affine[0, 0], affine[1, 0])
    angle = math.degrees(math.atan2(affine[1, 0], affine[0, 0]))
    if (median > 1.5 or p90 > 3 or abs(scale-1) > .005 or abs(angle) > .25
            or max(abs(affine[0, 2]), abs(affine[1, 2])) > 64):
        raise ValueError(f"外调 TIFF 有裁切/旋转/镜头校正差异：星差 {median:.2f}px，比例 {scale:.4f}，转角 {angle:.2f}°，偏移 {affine[:, 2].round(1).tolist()}")
    return {"raw_size": [raw_width, raw_height], "replacement_size": [target_width, target_height],
            "raw_to_replacement_affine": affine.tolist(), "star_inliers": len(inliers),
            "holdout_count": len(held), "holdout_median_proxy_px": median,
            "holdout_p90_proxy_px": p90, "scale": scale, "rotation_deg": angle,
            "color_space": "sRGB", "icc": "embedded_srgb" if _icc_present(replacement) else "user_declared_srgb"}


def _icc_present(path: Path) -> bool:
    with tifffile.TiffFile(path) as tiff:
        return bool(tiff.pages[0].tags.get("InterColorProfile") or tiff.pages[0].tags.get(34675))


def validate_replacement(raw_path: str | Path, replacement_path: str | Path,
                         declared_color_space: str = "") -> dict:
    raw, replacement = Path(raw_path).resolve(), Path(replacement_path).resolve()
    if not raw.is_file() or not replacement.is_file():
        raise FileNotFoundError(raw if not raw.is_file() else replacement)
    return _verify_cached(str(raw), str(replacement), raw.stat().st_mtime_ns,
                          replacement.stat().st_mtime_ns, declared_color_space)


def _snapshot_dir(output_dir: str | Path, project_path: str | Path) -> Path:
    output = Path(output_dir).resolve()
    if output == Path(project_path).resolve().parent:
        raise ValueError("项目副本输出目录必须与原项目分开")
    directory = output / ("source_replacement_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    directory.mkdir(parents=True)
    return directory


def _clipping_fraction(path: str | Path) -> float:
    """Fraction of ROI pixels with at least one nearly saturated channel."""
    pixels = tifffile.imread(path)
    if pixels.ndim != 3 or pixels.shape[2] != 3 or pixels.dtype != np.uint16:
        raise ValueError("对齐 ROI 不是 16 位 RGB 图像")
    return float(np.count_nonzero(np.any(pixels >= 65530, axis=2)) / (pixels.shape[0] * pixels.shape[1]))


def _render_replacement_track(track: dict, output_dir: Path,
                              replacement_path: str | Path | None = None,
                              declared_color_space: str = "") -> dict:
    if track.get("relative_alignment_solution"):
        from panorama_relative_alignment import render_relative_track_roi
        return render_relative_track_roi(track["relative_alignment_solution"],
            track["source_raw"], track["id"], output_dir,
            replacement_path=replacement_path,
            declared_color_space=declared_color_space)
    from panorama_alignment import render_aligned_track_roi
    return render_aligned_track_roi(track["alignment_solution"], track["source_raw"],
        track["id"], output_dir, replacement_path=replacement_path,
        declared_color_space=declared_color_space)


def replace_sources(project_path: str | Path, replacement_dir: str | Path,
                    output_dir: str | Path, *, track_ids: list[str] | None = None,
                    declared_color_space: str = "") -> dict:
    """Atomically switch selected project tracks to same-stem adjusted TIFFs."""
    from panorama_composite import load_project, save_project
    project = load_project(project_path)
    chosen = set(track_ids or [track["id"] for track in project["tracks"]])
    if chosen - {track["id"] for track in project["tracks"]}:
        raise ValueError("项目没有指定的流星轨迹")
    directory = Path(replacement_dir).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    paths = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.casefold() in (".tif", ".tiff"):
            paths.setdefault(path.stem.casefold(), []).append(path)
    selected = [track for track in project["tracks"] if track["id"] in chosen]
    source_stems = {}
    for track in selected:
        source_stems.setdefault(Path(track["source_raw"]).stem.casefold(), set()).add(str(Path(track["source_raw"]).resolve()))
    if any(len(value) > 1 for value in source_stems.values()):
        raise ValueError("不同原 RAW 有相同文件主名；请按机位分别替换")
    checks = {}
    items = []
    for stem, raws in source_stems.items():
        raw = next(iter(raws))
        matches = paths.get(stem, [])
        if len(matches) != 1:
            items.append({"source_raw": raw, "status": "missing" if not matches else "duplicate",
                          "reason": "同名 TIFF 不存在" if not matches else "同名 TIFF 不唯一"})
            continue
        try:
            check = validate_replacement(raw, matches[0], declared_color_space)
            checks[stem] = (matches[0], check)
            items.append({"source_raw": raw, "replacement_path": str(matches[0]),
                          "status": "compatible", "geometry": check})
        except Exception as exc:
            items.append({"source_raw": raw, "replacement_path": str(matches[0]),
                          "status": "rejected", "reason": str(exc)})
    run_dir = _snapshot_dir(output_dir, project_path)
    report_path = run_dir / "replacement_report.json"
    if any(item["status"] != "compatible" for item in items):
        report = {"status": "blocked", "project_path": None, "items": items}
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return {**report, "report_path": str(report_path)}
    for track in selected:
        stem = Path(track["source_raw"]).stem.casefold()
        path, check = checks[stem]
        if not (track.get("alignment_solution") or track.get("relative_alignment_solution")) or track.get("geometry_status") != "verified":
            raise ValueError(f"轨迹尚无已验证几何，不能替换预览：{track['id']}")
        track.setdefault("original_aligned_rgb16", track.get("aligned_rgb16"))
        track.setdefault("original_aligned_offset_xy", track.get("aligned_offset_xy"))
        track["external_source_path"] = str(path)
        track["source_origin"] = "external_adjusted"
        track["external_source_geometry"] = check
        original = _render_replacement_track(track,run_dir / "original_rois")
        preview = _render_replacement_track(track,run_dir / "aligned_rois",
                                            replacement_path=path,
                                            declared_color_space=declared_color_space)
        original_clipped = _clipping_fraction(original["aligned_rgb16"])
        replacement_clipped = _clipping_fraction(preview["aligned_rgb16"])
        warning = replacement_clipped > max(.01, original_clipped * 2)
        item = next(item for item in items if item["source_raw"] == str(Path(track["source_raw"]).resolve()))
        item.setdefault("tracks", []).append({
            "id": track["id"], "original_saturated_percent": round(100 * original_clipped, 4),
            "replacement_saturated_percent": round(100 * replacement_clipped, 4),
            "highlight_clipping_warning": warning,
            "warning": "外调素材局部高光裁切显著增加，请在 1:1 检查亮核与弱尾迹" if warning else "",
        })
        item["highlight_clipping_warning"] = any(
            row["highlight_clipping_warning"] for row in item["tracks"])
        track["highlight_clipping_warning"] = warning
        track.update(preview)
    saved = save_project(project, run_dir / "MeteorStudio_project.json")
    report = {"status": "complete", "project_path": str(saved), "items": items}
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**report, "report_path": str(report_path)}


def restore_sources(project_path: str | Path, output_dir: str | Path,
                    *, track_ids: list[str] | None = None) -> dict:
    """Create a new project snapshot with original RAW rendering restored."""
    from panorama_composite import load_project, save_project
    project = load_project(project_path)
    chosen = set(track_ids or [track["id"] for track in project["tracks"]])
    if chosen - {track["id"] for track in project["tracks"]}:
        raise ValueError("项目没有指定的流星轨迹")
    run_dir = _snapshot_dir(output_dir, project_path)
    items = []
    for track in project["tracks"]:
        if track["id"] not in chosen or not track.get("external_source_path"):
            continue
        preview = _render_replacement_track(track,run_dir / "aligned_rois")
        track.update(preview)
        for field in ("external_source_path", "source_origin", "external_source_geometry",
                      "original_aligned_rgb16", "original_aligned_offset_xy"):
            track.pop(field, None)
        items.append({"id": track["id"], "status": "restored_raw"})
    saved = save_project(project, run_dir / "MeteorStudio_project.json")
    report = {"status": "complete", "project_path": str(saved), "items": items}
    report_path = run_dir / "replacement_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return {**report, "report_path": str(report_path)}
