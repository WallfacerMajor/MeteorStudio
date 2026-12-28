"""Relative real-star alignment of a RAW meteor to an existing panorama TIFF.

No catalogue, prior solution, or PTGui project is needed. All input pixels are
read only. A failed geometric check leaves the track unplaced.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import tifffile

from panorama_alignment import make_panorama_proxy, panorama_size, read_panorama_source as read_rgb


def _gray(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"无法读取星点代理：{path}")
    return image


def _features(image: np.ndarray, limit: int):
    # High-pass removes the Milky Way's broad glow. Sparse stellar peaks are
    # preferred to foreground edges; final matches still need a holdout check.
    smooth = cv2.GaussianBlur(image, (0, 0), 9)
    enhanced = cv2.normalize(cv2.subtract(image, smooth), None, 0, 255,
                             cv2.NORM_MINMAX)
    return cv2.SIFT_create(nfeatures=limit, contrastThreshold=.008,
                           edgeThreshold=10).detectAndCompute(enhanced, None)


def _match(source: np.ndarray, target: np.ndarray) -> dict:
    sk, sd = _features(source, 9000)
    tk, td = _features(target, 18000)
    if sd is None or td is None:
        raise ValueError("星点不足")
    forward = cv2.BFMatcher(cv2.NORM_L2).knnMatch(sd, td, k=2)
    backward = cv2.BFMatcher(cv2.NORM_L2).knnMatch(td, sd, k=2)
    reverse = {p[0].queryIdx: p[0].trainIdx for p in backward
               if len(p) == 2 and p[0].distance < .72*p[1].distance}
    good = [p[0] for p in forward if len(p) == 2
            and p[0].distance < .72*p[1].distance
            and reverse.get(p[0].trainIdx) == p[0].queryIdx]
    if len(good) < 24:
        raise ValueError(f"双向特征仅有 {len(good)} 对；不能可靠定位")
    src = np.float32([sk[m.queryIdx].pt for m in good])
    dst = np.float32([tk[m.trainIdx].pt for m in good])
    # Use a spatially deterministic train/holdout split. No held-out pair is
    # used for fitting the candidate transform.
    order = np.lexsort((src[:, 1], src[:, 0]))
    test = order[::5]
    train = order[np.arange(len(order)) % 5 != 0]
    matrix, mask = cv2.findHomography(src[train], dst[train], cv2.USAC_MAGSAC,
                                      4.0, maxIters=20000)
    if matrix is None or mask is None or int(mask.sum()) < 18:
        raise ValueError("训练星点不足，未生成投影")
    repro = cv2.perspectiveTransform(src[test, None], matrix)[:, 0]
    errors = np.linalg.norm(repro-dst[test], axis=1)
    accepted = errors < 7.0
    if (len(test) < 5 or int(accepted.sum()) < 5 or
            float(np.median(errors[accepted])) > 3.5 or
            float(accepted.mean()) < .55):
        raise ValueError(f"留出真星未通过：{int(accepted.sum())}/{len(test)}")
    inlier_src = src[train][mask.ravel().astype(bool)]
    spread = np.ptp(inlier_src, axis=0)
    if spread[0] < source.shape[1]*.18 or spread[1] < source.shape[0]*.18:
        raise ValueError("匹配星点聚在局部，无法支持整张原片")
    return {"matrix": matrix, "train_inliers": int(mask.sum()),
            "holdout_count": len(test), "holdout_inliers": int(accepted.sum()),
            "holdout_median_px": float(np.median(errors[accepted])),
            "source_spread": spread.tolist(),
            "source_star_xy": src[test][accepted].tolist(),
            "base_star_xy": dst[test][accepted].tolist()}


def match_panorama_stars(source_gray, base_gray, check_cancelled=lambda: None):
    candidates = []
    width = base_gray.shape[1]
    for x0 in (0, max(0, width // 3), max(0, width * 2 // 3)):
        check_cancelled()
        x1 = min(width, x0 + max(2400, width // 2))
        if x1 - x0 < 1000:
            continue
        try:
            match = _match(source_gray, base_gray[:, x0:x1])
        except ValueError:
            continue
        match["matrix"][0, 2] += x0
        match["base_star_xy"] = [[x + x0, y] for x, y in match["base_star_xy"]]
        candidates.append(match)
    if not candidates:
        raise ValueError("底图各星区均无可靠实星留出匹配；轨迹保持待处理")
    return max(candidates, key=lambda row: (row["holdout_inliers"], -row["holdout_median_px"]))


def _match_from_user_star_pairs(source_proxy: Path, base_proxy: Path,
                                pairs: list[dict], raw_size: tuple[int, int],
                                base_size: tuple[int, int],
                                tracks: list[dict] | None = None) -> dict:
    """User clicks locate the field; local real stars verify each track later."""
    if len(pairs) < 2:
        raise ValueError("手工引导至少需要 2 对同名实星坐标")
    sh, sw = _gray(source_proxy).shape
    bh, bw = _gray(base_proxy).shape
    src = np.asarray([p["source_xy"] for p in pairs], np.float32)
    dst = np.asarray([p["base_xy"] for p in pairs], np.float32)
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError("手工星点坐标无效")
    src *= [sw/raw_size[0], sh/raw_size[1]]
    dst *= [bw/base_size[0], bh/base_size[1]]
    affine, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                               ransacReprojThreshold=3)
    if affine is None or mask is None or int(mask.sum()) < 2:
        raise ValueError("手工星点不能组成一致的天空定位")
    manual_error = np.linalg.norm(cv2.transform(src[None], affine)[0]-dst, axis=1)
    if float(np.max(manual_error)) > 4:
        raise ValueError("手工星点之间有明显冲突")
    projected = cv2.transform(np.float32([[[0,0],[sw,0],[sw,sh],[0,sh]]]),affine)[0]
    within = ((projected[:,0] >= -bw*.25) & (projected[:,0] <= bw*1.25)
              & (projected[:,1] >= -bh*.25) & (projected[:,1] <= bh*1.25))
    if not within.any():
        raise ValueError("引导星点指向底图画面外")
    return {"matrix": np.vstack([affine,[0.,0.,1.]]),
            "method": "user_star_pairs_local_refinement",
            "manual_pairs": len(pairs)}


def solve_relative_alignment(base_tiff: str | Path, source_raw: str | Path,
                             tracks: list[dict], output_dir: str | Path,
                             *, star_pairs: list[dict] | None = None,
                             check_cancelled=lambda: None) -> dict:
    """Return a panorama.attach-compatible manifest with local RGB16 patches."""
    base, source, out = (Path(base_tiff).resolve(), Path(source_raw).resolve(),
                         Path(output_dir).resolve())
    for path in (base, source):
        if not path.is_file():
            raise FileNotFoundError(path)
    if any(out == path.parent or path.parent in out.parents for path in (base, source)):
        raise ValueError("输出目录必须与底图和原 RAW 目录分开")
    if not tracks:
        raise ValueError("没有待对齐的真实流星轨迹")
    run = out / ("relative_stars_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    bw, bh = panorama_size(base)
    check_cancelled()
    pw, ph = make_panorama_proxy(base, run / "base_proxy.jpg", width=8000)
    rgb8 = read_rgb(source, output_bps=8)
    rh, rw = rgb8.shape[:2]
    sw = min(rw, 2200)
    sh = round(rh*sw/rw)
    source_proxy = cv2.resize(rgb8, (sw, sh), interpolation=cv2.INTER_AREA)
    del rgb8
    source_gray = cv2.cvtColor(source_proxy, cv2.COLOR_RGB2GRAY)
    source_proxy_path = run / "source_proxy.png"
    cv2.imencode(".png", source_proxy)[1].tofile(str(source_proxy_path))
    from pretrained_detection import write_alignment_sky_sidecar
    write_alignment_sky_sidecar(source_proxy, source_proxy_path)
    del source_proxy
    base_gray = _gray(run / "base_proxy.jpg")
    if star_pairs:
        best = _match_from_user_star_pairs(
            source_proxy_path, run / "base_proxy.jpg", star_pairs,
            (rw, rh), (bw, bh), tracks)
    else:
        best = match_panorama_stars(source_gray, base_gray, check_cancelled)
    check_cancelled()
    scale = np.diag([bw/pw, bh/ph, 1.]) @ best["matrix"] @ np.diag([sw/rw, sh/rh, 1.])
    rgb16 = read_rgb(source, output_bps=16)
    results = []
    solutions = []
    solution_path = run / "relative_alignment_solution.json"
    for track in tracks:
        check_cancelled()
        track_scale = scale
        endpoints = np.asarray(track.get("raw_endpoints_xy") or track.get("endpoints_xy"),
                               np.float32).reshape(2, 2)
        target = cv2.perspectiveTransform(endpoints[None], scale)[0]
        status = "review_visibility" if not star_pairs else "review"
        reason = ("几何留出通过；目标天空及地景遮挡待审核" if not star_pairs
                  else "手工星点只用于初始定位；正在核验轨迹附近原像素真星")
        result = {"id": track["id"], "source_raw": str(source),
                  "target_endpoints_xy": target.tolist(),
                  "geometry_status": "verified" if not star_pairs else "review",
                  "visibility_status": "unknown",
                  "status": status, "reason": reason,
                  "residual_px": best.get("holdout_median_px")}
        margin = 500 if star_pairs else 256
        x0, y0 = np.floor(target.min(axis=0)-margin).astype(int)
        x1, y1 = np.ceil(target.max(axis=0)+margin).astype(int)
        x0, y0, x1, y1 = max(0,x0), max(0,y0), min(bw,x1), min(bh,y1)
        if x1 <= x0 or y1 <= y0 or (x1-x0)*(y1-y0) > 24_000_000:
            result.update(status="out_of_frame", geometry_status="out_of_frame",
                          reason="轨迹超出画布或投影范围过大，保留待处理")
        else:
            shift = np.array([[1.,0.,-x0],[0.,1.,-y0],[0.,0.,1.]])
            patch = cv2.warpPerspective(rgb16, shift @ scale, (x1-x0,y1-y0),
                                        flags=cv2.INTER_LINEAR)
            safe = re.sub(r"[^A-Za-z0-9_-]", "_", str(track["id"]))[:64]
            digest = hashlib.sha256(str(track["id"]).encode("utf-8")).hexdigest()[:8]
            patch_path = run / f"{safe}_{digest}_aligned_rgb16.tif"
            tifffile.imwrite(patch_path, patch, photometric="rgb", compression="zlib")
            if star_pairs:
                try:
                    from panorama_alignment import refine_local_star_alignment, apply_local_affine
                    refined = refine_local_star_alignment(base, patch_path,
                                                          (x0,y0), target)
                    refined = json.loads(json.dumps(
                        refined, default=lambda value: (value.item() if isinstance(value, np.generic)
                                                        else value.tolist())))
                    affine = np.asarray(refined["affine"],float)
                    origin = np.asarray(refined["origin_xy"],float)
                    correction = np.eye(3)
                    correction[:2,:2] = affine[:,:2]
                    correction[:2,2] = affine[:,2]+origin-affine[:,:2]@origin
                    local_scale = correction @ scale
                    track_scale = local_scale
                    target = cv2.perspectiveTransform(endpoints[None],local_scale)[0]
                    nx0,ny0 = np.floor(target.min(axis=0)-256).astype(int)
                    nx1,ny1 = np.ceil(target.max(axis=0)+256).astype(int)
                    nx0,ny0,nx1,ny1=max(0,nx0),max(0,ny0),min(bw,nx1),min(bh,ny1)
                    if nx1<=nx0 or ny1<=ny0 or (nx1-nx0)*(ny1-ny0)>24_000_000:
                        raise ValueError("局部精修后的轨迹超出画布")
                    shift = np.array([[1.,0.,-nx0],[0.,1.,-ny0],[0.,0.,1.]])
                    final = cv2.warpPerspective(rgb16,shift@local_scale,
                                                (nx1-nx0,ny1-ny0),flags=cv2.INTER_LINEAR)
                    tifffile.imwrite(patch_path,final,photometric="rgb",compression="zlib")
                    x0,y0=nx0,ny0
                    result.update(target_endpoints_xy=target.tolist(),
                                  geometry_status="verified",status="review_visibility",
                                  reason="轨迹附近原像素真星留出通过；地景可见性待核对",
                                  residual_px=refined["median_residual_px"],
                                  star_evidence=refined)
                except Exception as exc:
                    result.update(status="review",geometry_status="review",
                                  reason=f"轨迹附近真星复核未通过：{exc}")
                    patch_path.unlink(missing_ok=True)
                    results.append(result)
                    continue
            result.update(aligned_rgb16=str(patch_path), aligned_offset_xy=[int(x0),int(y0)])
            result["alignment_homography"] = track_scale.tolist()
            result["aligned_size"] = [int(x1-x0), int(y1-y0)]
            result["relative_alignment_solution"] = str(solution_path)
            solutions.append({"id": track["id"], "raw_to_base_homography": track_scale.tolist(),
                              "target_endpoints_xy": target.tolist(),
                              "geometry_status": result["geometry_status"]})
        results.append(result)
    solution_path.write_text(json.dumps({"format": "MeteorStudioRelativePanoramaSolution",
        "version": 1, "base_path": str(base), "base_size": [bw,bh],
        "source_raw": str(source), "raw_size": [rw,rh], "tracks": solutions},
        ensure_ascii=False, indent=2), encoding="utf-8")
    evidence = {"base_path": str(base), "source_raw": str(source),
                "base_proxy_size": [pw,ph], "source_proxy_size": [sw,sh],
                "homography_raw_to_base": scale.tolist(),
                **{k:v for k,v in best.items() if k != "matrix"}}
    (run / "star_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False,
                                                        indent=2), encoding="utf-8")
    manifest = {"format": "MeteorStudioPanoramaAlignmentManifest", "version": 1,
                "base_path": str(base), "base_size": [bw,bh], "tracks": results,
                "star_evidence": str(run / "star_evidence.json")}
    manifest_path = run / "alignment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2,
        default=lambda value: (value.item() if isinstance(value,np.generic)
                               else value.tolist())),
                             encoding="utf-8")
    return {**manifest, "manifest_path": str(manifest_path)}


def render_relative_track_roi(solution_path: str | Path, source_raw: str | Path,
                              track_id: str, output_dir: str | Path,
                              *, replacement_path: str | Path | None = None,
                              declared_color_space: str = "") -> dict:
    """Reproject a verified local ROI afresh from untouched RAW16 for export."""
    solution = json.loads(Path(solution_path).read_text(encoding="utf-8"))
    if solution.get("format") != "MeteorStudioRelativePanoramaSolution":
        raise ValueError("相对星点解算文件格式无效")
    raw_path = Path(source_raw).resolve()
    if raw_path != Path(solution["source_raw"]).resolve():
        raise ValueError("相对解算与原 RAW 不匹配")
    track = next((item for item in solution["tracks"] if item["id"] == track_id),None)
    if track is None or track["geometry_status"] != "verified":
        raise ValueError("轨迹没有通过局部真星几何复核")
    matrix=np.asarray(track["raw_to_base_homography"],float)
    if replacement_path:
        from panorama_replacement import validate_replacement
        geometry=validate_replacement(raw_path,replacement_path,declared_color_space)
        if geometry["raw_size"] != solution["raw_size"]:
            raise ValueError("外调素材的原 RAW 几何与解算记录不一致")
        rgb16=tifffile.imread(replacement_path)
        replacement_affine=np.vstack([np.asarray(geometry["raw_to_replacement_affine"],float),
                                      [0.,0.,1.]])
        matrix=matrix@np.linalg.inv(replacement_affine)
    else:
        rgb16 = read_rgb(raw_path, output_bps=16)
        rh,rw = rgb16.shape[:2]
        if [rw,rh] != solution["raw_size"]:
            raise ValueError("原 RAW 尺寸与解算记录不符")
    bw,bh = solution["base_size"]
    target = np.asarray(track["target_endpoints_xy"],float)
    x0,y0 = np.floor(target.min(axis=0)-256).astype(int)
    x1,y1 = np.ceil(target.max(axis=0)+256).astype(int)
    x0,y0,x1,y1=max(0,x0),max(0,y0),min(bw,x1),min(bh,y1)
    if x1<=x0 or y1<=y0 or (x1-x0)*(y1-y0)>24_000_000:
        raise ValueError("局部投影范围超出画布")
    shift=np.array([[1.,0.,-x0],[0.,1.,-y0],[0.,0.,1.]])
    patch=cv2.warpPerspective(rgb16,shift@matrix,(x1-x0,y1-y0),
                              flags=cv2.INTER_LINEAR)
    out=Path(output_dir).resolve()
    protected={raw_path.parent}
    if replacement_path:
        protected.add(Path(replacement_path).resolve().parent)
    if any(out==folder or folder in out.parents for folder in protected):
        raise ValueError("重新投影输出不能位于输入素材目录")
    out.mkdir(parents=True,exist_ok=True)
    safe=re.sub(r"[^A-Za-z0-9_-]","_",str(track_id))[:64]
    digest=hashlib.sha256(str(track_id).encode("utf-8")).hexdigest()[:8]
    destination=out/f"{safe}_{digest}_fresh_raw16.tif"
    tifffile.imwrite(destination,patch,photometric="rgb",compression="zlib")
    return {"aligned_rgb16":str(destination),"aligned_offset_xy":[int(x0),int(y0)]}
