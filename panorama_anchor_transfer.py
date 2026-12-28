"""Transfer a PTGui Mercator star orientation between two original panoramas.

This is an initial pointing aid. A meteor remains disabled until the normal
source/target local-star holdout and visibility review both pass.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from panorama_alignment import (fit_mercator_from_anchors, make_panorama_proxy,
                                panorama_size, project_sky_mercator, read_tiff_region,
                                target_pixels_to_radec)


def _pts_geometry(path: Path) -> tuple[tuple[float, float], str]:
    content = path.read_bytes()
    params = json.loads(content.decode("utf-8-sig"))["project"]["panoramaparams"]
    if params.get("projection") != "mercator" or abs(float(params.get("hfov", 0)) - 360) > 1:
        raise ValueError("两张原 PTS 均须为 360° Mercator")
    crop = params.get("outputcrop", [])
    if len(crop) != 4 or not 0 <= float(crop[0]) < float(crop[2]) <= 1:
        raise ValueError("原 PTS 横向裁切无效")
    return (float(crop[0]), float(crop[2])), hashlib.sha256(content).hexdigest()


def _enhance_stars(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.normalize(cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 9)),
                         None, 0, 255, cv2.NORM_MINMAX)


def _match_original_proxies(reference_path: Path, target_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    from pretrained_detection import alignment_sky_mask

    def read(path):
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"原底星点代理无法读取：{path}")
        return image

    reference, target = read(reference_path), read(target_path)
    reference_sky = alignment_sky_mask(cv2.cvtColor(reference, cv2.COLOR_BGR2RGB))
    target_sky = alignment_sky_mask(cv2.cvtColor(target, cv2.COLOR_BGR2RGB))
    sift = cv2.SIFT_create(nfeatures=30000, contrastThreshold=.003)
    ref_keys, ref_desc = sift.detectAndCompute(_enhance_stars(reference), reference_sky)
    target_keys, target_desc = sift.detectAndCompute(_enhance_stars(target), target_sky)
    if ref_desc is None or target_desc is None:
        raise ValueError("两张原底没有可匹配的天空星点")
    pairs = cv2.BFMatcher().knnMatch(ref_desc, target_desc, k=2)
    good = [group[0] for group in pairs if len(group) == 2
            and group[0].distance < .75 * group[1].distance]
    if len(good) < 80:
        raise ValueError(f"两张原底共有星点候选不足：{len(good)} 对")
    source = np.float32([ref_keys[item.queryIdx].pt for item in good])
    destination = np.float32([target_keys[item.trainIdx].pt for item in good])
    return source, destination, {"candidate_pairs": len(good),
        "reference_keypoints": len(ref_keys), "target_keypoints": len(target_keys),
        "reference_proxy_size": [reference.shape[1], reference.shape[0]],
        "target_proxy_size": [target.shape[1], target.shape[0]]}


def _fit_transfer(reference_xy: np.ndarray, target_xy: np.ndarray,
                  reference_params: np.ndarray, reference_size: tuple[int, int],
                  reference_crop: tuple[float, float], target_size: tuple[int, int],
                  target_crop: tuple[float, float], proxy_sizes: dict) -> dict:
    ref_proxy_size = np.asarray(proxy_sizes["reference_proxy_size"], float)
    dst_proxy_size = np.asarray(proxy_sizes["target_proxy_size"], float)
    reference_full = reference_xy * np.asarray(reference_size) / ref_proxy_size
    target_full = target_xy * np.asarray(target_size) / dst_proxy_size
    world = target_pixels_to_radec(reference_full, reference_params,
                                   reference_size[0], reference_crop)
    training = np.arange(len(reference_xy)) % 5 != 0
    held_out = ~training
    homography, inliers = cv2.findHomography(reference_xy[training], target_xy[training],
                                             cv2.USAC_MAGSAC, 4, maxIters=50000)
    if homography is None or inliers is None or int(inliers.sum()) < 24:
        raise ValueError("原底共有真星几何种子不足")
    seed_ids = np.flatnonzero(training)[inliers.ravel() > 0]
    seed = fit_mercator_from_anchors(world[seed_ids], target_full[seed_ids],
                                    *target_size, target_crop)
    initial = np.asarray(seed["params"], float)
    seed_error = np.linalg.norm(project_sky_mercator(world, initial, target_size[0],
                                                     target_crop) - target_full, axis=1)
    selected = training & (seed_error < 12)
    reserved = held_out & (seed_error < 12)
    if selected.sum() < 50 or reserved.sum() < 12:
        raise ValueError(f"原底转移真星不足：训练 {selected.sum()}、留出 {reserved.sum()}")
    spread = np.ptp(target_full[selected], axis=0)
    if spread[0] < target_size[0] * .2 or spread[1] < target_size[1] * .15:
        raise ValueError(f"原底真星覆盖不足：{spread.round(1).tolist()} px")
    fitted = least_squares(
        lambda params: (project_sky_mercator(world[selected], params,
                                             target_size[0], target_crop) - target_full[selected]).ravel(),
        initial, loss="soft_l1", f_scale=5, max_nfev=200).x
    errors = np.linalg.norm(project_sky_mercator(world, fitted, target_size[0],
                                                 target_crop) - target_full, axis=1)
    median, p90 = float(np.median(errors[reserved])), float(np.percentile(errors[reserved], 90))
    if median > 8 or p90 > 15:
        raise ValueError(f"原底独立真星留出误差过大：中位 {median:.2f}px，P90 {p90:.2f}px")
    selected_ids = np.flatnonzero(selected)
    holdout_ids = np.flatnonzero(reserved)
    return {"params": fitted.tolist(), "seed_pairs": len(seed_ids),
            "training_pairs": len(selected_ids), "holdout_pairs": len(holdout_ids),
            "training_spread_px": spread.tolist(), "holdout_median_px": median,
            "holdout_p90_px": p90,
            "anchors": [{"name": f"Transferred star {index+1}",
                         "ra_deg": float(world[item, 0]), "dec_deg": float(world[item, 1]),
                         "x": float(target_full[item, 0]), "y": float(target_full[item, 1])}
                        for index, item in enumerate(selected_ids)],
            "holdout": [{"ra_deg": float(world[item, 0]), "dec_deg": float(world[item, 1]),
                         "x": float(target_full[item, 0]), "y": float(target_full[item, 1]),
                         "residual_px": float(errors[item])} for item in holdout_ids]}


def _file_state(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _verify_named_star_patches(reference_base: Path, target_base: Path,
                               named: list[dict], reference_params: np.ndarray,
                               target_params: np.ndarray,
                               reference_size: tuple[int, int], target_size: tuple[int, int],
                               reference_crop: tuple[float, float],
                               target_crop: tuple[float, float]) -> list[dict]:
    """Measure independent local star-pattern shifts near known Siril names.

    The old hand-clicked star centres can be several pixels from the actual
    stellar core, so correlate the surrounding original star fields instead
    of silently calling the brightest neighbour the named star.
    """
    checks = []
    radius = 120
    hann = cv2.createHanningWindow((radius * 2, radius * 2), cv2.CV_32F)
    for item in named:
        name = str(item["name"])
        sky = np.array([[float(item["ra_deg"]), float(item["dec_deg"])]])
        predicted = project_sky_mercator(sky, target_params,
                                         target_size[0], target_crop)[0]
        cx, cy = np.rint(predicted).astype(int)
        if not (radius <= cx < target_size[0] - radius
                and radius <= cy < target_size[1] - radius):
            checks.append({"name": name, "accepted": False, "reason": "目标原底局部超出画幅"})
            continue
        yy, xx = np.mgrid[cy-radius:cy+radius, cx-radius:cx+radius]
        target_points = np.stack((xx.ravel(), yy.ravel()), axis=1)
        world = target_pixels_to_radec(target_points, target_params,
                                       target_size[0], target_crop)
        reference_points = project_sky_mercator(world, reference_params,
                                                reference_size[0], reference_crop)
        x0, y0 = np.floor(reference_points.min(axis=0) - 4).astype(int)
        x1, y1 = np.ceil(reference_points.max(axis=0) + 4).astype(int)
        if not (0 <= x0 < x1 <= reference_size[0]
                and 0 <= y0 < y1 <= reference_size[1]):
            checks.append({"name": name, "accepted": False, "reason": "参考原底局部超出画幅"})
            continue
        reference = read_tiff_region(reference_base, (x0, y0, x1, y1))[..., :3]
        target = read_tiff_region(target_base,
                                  (cx-radius, cy-radius, cx+radius, cy+radius))[..., :3]
        source_gray = reference.astype(np.float32).mean(axis=2)
        target_gray = target.astype(np.float32).mean(axis=2)
        warped = cv2.remap(source_gray,
                           (reference_points[:, 0].reshape(radius*2, radius*2)-x0).astype(np.float32),
                           (reference_points[:, 1].reshape(radius*2, radius*2)-y0).astype(np.float32),
                           cv2.INTER_LINEAR)

        def highpass(image):
            return np.clip(cv2.GaussianBlur(image, (0, 0), 1.2)
                           - cv2.GaussianBlur(image, (0, 0), 5), 0, None)

        shift, response = cv2.phaseCorrelate(highpass(warped), highpass(target_gray), hann)
        accepted = bool(response >= .45 and max(abs(shift[0]), abs(shift[1])) <= 30)
        checks.append({"name": name, "predicted_target_xy": predicted.tolist(),
                       "local_star_pattern_shift_xy": list(shift),
                       "phase_response": float(response), "accepted": accepted,
                       "reason": "两张原 TIFF 局部实星图案吻合" if accepted else "局部图案或位移不可靠"})
    return checks


def _validated_paths(base: str | Path, pts: str | Path) -> tuple[Path, Path]:
    base_path, pts_path = Path(base).resolve(), Path(pts).resolve()
    if not base_path.is_file() or not pts_path.is_file():
        raise FileNotFoundError("原始 PTGui 底图或 PTS 不存在")
    return base_path, pts_path


def transfer_anchors(reference_base: str | Path, reference_pts: str | Path,
                     reference_project: str | Path, target_base: str | Path,
                     target_pts: str | Path, output_dir: str | Path) -> dict:
    """Create audited target star anchors from the two *original* TIFF bases."""
    ref_base, ref_pts = _validated_paths(reference_base, reference_pts)
    dst_base, dst_pts = _validated_paths(target_base, target_pts)
    project_path = Path(reference_project).resolve()
    project = json.loads(project_path.read_text(encoding="utf-8-sig"))
    if Path(project["base_path"]).resolve() != ref_base:
        raise ValueError("已验证参考项目与原参考底图不一致")
    anchors = project.get("anchors", [])
    if len(anchors) < 4:
        raise ValueError("参考项目缺少至少四颗已辨认亮星")
    ref_size, dst_size = panorama_size(ref_base), panorama_size(dst_base)
    ref_crop, ref_pts_hash = _pts_geometry(ref_pts)
    dst_crop, dst_pts_hash = _pts_geometry(dst_pts)
    ref_world = np.array([[row["ra_deg"], row["dec_deg"]] for row in anchors], float)
    ref_xy = np.array([[row["x"], row["y"]] for row in anchors], float)
    ref_fit = fit_mercator_from_anchors(ref_world, ref_xy, *ref_size, ref_crop)
    if ref_fit["median_residual_px"] > 120:
        raise ValueError("参考项目亮星锚点自身不一致")
    root = Path(output_dir).resolve()
    if root in {ref_base.parent, dst_base.parent, ref_pts.parent, dst_pts.parent}:
        raise ValueError("转移结果目录必须与原底图、原 PTS 分开")
    run_dir = root / ("panorama_transfer_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True)
    ref_proxy, dst_proxy = run_dir / "reference_original_proxy.jpg", run_dir / "target_original_proxy.jpg"
    make_panorama_proxy(ref_base, ref_proxy, width=3400)
    make_panorama_proxy(dst_base, dst_proxy, width=3400)
    source, destination, proxy_report = _match_original_proxies(ref_proxy, dst_proxy)
    fitted = _fit_transfer(source, destination, np.asarray(ref_fit["params"]),
                           ref_size, ref_crop, dst_size, dst_crop, proxy_report)
    named_checks = _verify_named_star_patches(ref_base, dst_base, anchors,
                                               np.asarray(ref_fit["params"]),
                                               np.asarray(fitted["params"]),
                                               ref_size, dst_size, ref_crop, dst_crop)
    if sum(item["accepted"] for item in named_checks) < 4:
        raise ValueError("两张原底不足四颗命名亮星的局部真星图案可独立对应")
    manifest = {"format": "MeteorStudioPanoramaAnchorTransfer", "version": 1,
                "reference_base": _file_state(ref_base), "reference_pts": str(ref_pts),
                "reference_pts_sha256": ref_pts_hash, "reference_project": str(project_path),
                "target_base": _file_state(dst_base), "target_pts": str(dst_pts),
                "target_pts_sha256": dst_pts_hash, "target_size": list(dst_size),
                "target_crop_x": list(dst_crop), "reference_anchor_fit": ref_fit,
                "proxy_report": proxy_report, "reference_proxy": str(ref_proxy),
                "target_proxy": str(dst_proxy), "named_star_checks": named_checks, **fitted}
    manifest_path = run_dir / "anchor_transfer_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"manifest_path": str(manifest_path), "training_pairs": fitted["training_pairs"],
            "holdout_pairs": fitted["holdout_pairs"],
            "named_star_checks": sum(item["accepted"] for item in named_checks),
            "holdout_median_px": fitted["holdout_median_px"],
            "holdout_p90_px": fitted["holdout_p90_px"]}


def load_transfer(path: str | Path, base: Path, pts: Path) -> dict:
    """Reject stale/wrong-base transfers before the ordinary local-star gate."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if data.get("format") != "MeteorStudioPanoramaAnchorTransfer" or data.get("version") != 1:
        raise ValueError("目标星锚传递清单格式无效")
    if _file_state(base) != data.get("target_base") or str(pts) != data.get("target_pts"):
        raise ValueError("目标星锚传递清单与当前原底图/PTS 不一致")
    if hashlib.sha256(pts.read_bytes()).hexdigest() != data.get("target_pts_sha256"):
        raise ValueError("原 PTS 已变化，请重建真星锚点")
    if len(data.get("anchors", [])) < 50 or len(data.get("holdout", [])) < 12:
        raise ValueError("目标星锚传递训练或留出星点不足")
    if sum(bool(item.get("accepted")) for item in data.get("named_star_checks", [])) < 4:
        raise ValueError("目标星锚传递缺少四颗局部确认命名星")
    if float(data.get("holdout_median_px", 1e9)) > 8 or float(data.get("holdout_p90_px", 1e9)) > 15:
        raise ValueError("目标星锚传递留出误差不达标")
    return data
