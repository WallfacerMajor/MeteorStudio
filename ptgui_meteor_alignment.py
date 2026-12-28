"""End-to-end relative-star registration into an existing PTGui panorama.

This entry starts with the user's original PTS and meteor RAW files. It finds
Siril stars in the current inputs, selects a genuinely overlapping PTS source
image, solves one independent PTGui project per meteor, and checks rendered
layer dimensions against a PTGui-native panorama canvas.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import tifffile

from ptgui_meteor_project import _project_images, solve_meteor_pose_from_pts
from ptgui_pipeline import make_sky_proxy, read_lens_info, siril_find_stars
from relative_star_match import match_star_centers
from software_registry import software_program_path
from starpoint_bridge.star_geometry import seed_catalogue


def _proxy_stars(image: Path, cache: Path, name: str, siril: Path):
    cache.mkdir(parents=True, exist_ok=True)
    proxy = cache / f"{name}_sky.png"
    star_dir = cache / "siril" / name
    star_file = star_dir / f"{name}_stars.lst"
    if not proxy.is_file():
        width, height = make_sky_proxy(image, proxy, .25)
    else:
        from ptgui_meteor_project import _image_size
        width, height = _image_size(image)
    if not star_file.is_file():
        siril_find_stars(siril, proxy, star_dir, name)
    proxy_image = cv2.imdecode(np.fromfile(proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if proxy_image is None:
        raise ValueError(f"无法读取星点代理：{proxy}")
    stars = seed_catalogue(str(star_file), star_file.stat().st_mtime_ns)
    if len(stars) < 40:
        raise ValueError(f"Siril 有效亮星不足：{image.name} 仅 {len(stars)} 颗")
    return stars, proxy_image.shape[:2], (width, height), str(star_file)


def _full_resolution_pairs(pairs, source_shape, target_shape,
                           source_size, target_size):
    sx = source_size[0] / source_shape[1]
    sy = source_size[1] / source_shape[0]
    tx = target_size[0] / target_shape[1]
    ty = target_size[1] / target_shape[0]
    return [(np.asarray(src) * [sx, sy], np.asarray(dst) * [tx, ty])
            for src, dst in pairs]


def run_pts_meteor_alignment(
    project_file: str | Path,
    meteor_files: list[str | Path],
    output_dir: str | Path,
    *,
    siril: str | Path,
    ptgui: str | Path,
    reference_canvas: str | Path | None = None,
    render_layers: bool = True,
    reference_candidates: list[str | Path] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict:
    """Run a local, read-only-input PTS alignment batch.

    The reference candidate list is an optional speed hint, never evidence of
    alignment. Every accepted pair must pass current Siril geometry and held
    out-star checks. A failed frame remains explicit in the manifest.
    """
    source_pts = Path(project_file).resolve(strict=True)
    sources = [Path(path).resolve(strict=True) for path in meteor_files]
    if not sources:
        raise ValueError("至少需要一张流星原图")
    siril = software_program_path("siril", siril).absolute()
    ptgui = software_program_path("ptgui", ptgui).absolute()
    for executable in (siril, ptgui):
        if not executable.is_file():
            raise FileNotFoundError(executable)
    root = Path(output_dir).resolve()
    original = json.loads(source_pts.read_text(encoding="utf-8"))["project"]
    originals = _project_images(original, source_pts.parent)
    input_folders = {source_pts.parent, *(path.parent for path in originals),
                     *(path.parent for path in sources)}
    if any(root == folder or folder in root.parents for folder in input_folders):
        raise ValueError("输出目录必须与 PTS、原照片和流星原片目录分开")
    if len({path.stem.casefold() for path in sources}) != len(sources):
        raise ValueError("同名流星原图需分别处理，以免覆盖独立工程")
    if reference_candidates is None:
        candidate_indices = list(range(len(originals)))
    else:
        chosen = {Path(path).resolve(strict=True) for path in reference_candidates}
        if not chosen.issubset(set(originals)):
            raise ValueError("候选参考图必须来自所选 PTS")
        candidate_indices = [i for i, path in enumerate(originals) if path in chosen]
    run = root / ("pts_meteor_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    cache = run / "siril_cache"
    report = progress or (lambda _message: None)
    items = []
    pending = {}
    for sequence, source in enumerate(sources):
        item = {"source_raw": str(source), "status": "需处理",
                "message": "", "reference": None, "match": None,
                "solved_pts": None, "layer_tiff": None,
                "final_panorama_stars_verified": False}
        items.append(item)
        try:
            lens = read_lens_info(source, 0)
            if lens.focal_length <= 0 or lens.source.startswith("兜底值"):
                raise ValueError("流星原图缺少可用焦距，请补充当前图片镜头信息")
            stars, shape, size, star_file = _proxy_stars(source, cache,
                f"meteor_{sequence:03d}_{source.stem}", siril)
            pending[sequence] = (stars, shape, size, star_file, lens)
            report(f"Siril 已检测 {source.name}：{len(stars)} 颗亮星")
        except Exception as exc:
            item["message"] = str(exc)

    for index in candidate_indices:
        if not pending:
            break
        reference = originals[index]
        group = original["imagegroups"][index]
        lens = original["globallenses"][group["globallens"]]["lens"]["params"]
        try:
            ref_stars, ref_shape, ref_size, ref_star_file = _proxy_stars(
                reference, cache, f"reference_{index:03d}_{reference.stem}", siril)
        except Exception as exc:
            report(f"跳过无法找星的 PTS 原图 {reference.name}：{exc}")
            continue
        for sequence in list(pending):
            stars, shape, size, star_file, source_lens = pending[sequence]
            try:
                matches, quality = match_star_centers(
                    stars, ref_stars, shape, ref_shape,
                    source_lens.focal_length, float(lens["focallength"]),
                    source_sensor_diagonal_mm=source_lens.sensor_diagonal,
                    target_sensor_diagonal_mm=float(lens["sensordiagonal"]))
            except (ValueError, cv2.error):
                continue
            item = items[sequence]
            item["reference"] = str(reference)
            item["match"] = {**quality, "source_star_file": star_file,
                             "reference_star_file": ref_star_file,
                             "full_resolution_median_error":
                                 quality["median_error"] * ref_size[0] / ref_shape[1]}
            item["status"] = "星点已验证"
            pending.pop(sequence)
            item["_pairs"] = _full_resolution_pairs(matches, shape, ref_shape, size, ref_size)
            item["_lens"] = source_lens
            report(f"实星配对 {sources[sequence].name} → {reference.name}："
                   f"{quality['control_points']} 对，留出 {quality['holdout_pairs']} 对")
    for sequence in pending:
        items[sequence]["message"] = "所检 PTS 原始照片中没有通过独立留出星验证的重叠天空"

    canvas = Path(reference_canvas).resolve(strict=True) if reference_canvas else None
    if canvas is not None:
        canvas_manifest = canvas.parent / "canvas_manifest.json"
        if not canvas_manifest.is_file():
            raise ValueError("参考画布须由当前原 PTS 的 PTGui 原生画布入口生成")
        provenance = json.loads(canvas_manifest.read_text(encoding="utf-8"))
        if Path(provenance.get("source_pts", "")).resolve() != source_pts or \
                Path(provenance.get("base_path", "")).resolve() != canvas:
            raise ValueError("参考画布与当前 PTS 不对应")
    if render_layers and canvas is None and any("_pairs" in item for item in items):
        from panorama_pts_canvas import generate_base_from_pts
        report("PTGui 从原 PTS 生成独立原生画布")
        canvas_result = generate_base_from_pts(source_pts, run / "native_canvas", ptgui_exe=ptgui)
        canvas = Path(canvas_result["base_path"])
    if canvas is not None:
        with tifffile.TiffFile(canvas) as file:
            base_size = [int(file.pages[0].imagewidth), int(file.pages[0].imagelength)]
    else:
        base_size = None
    for sequence, item in enumerate(items):
        if "_pairs" not in item:
            continue
        pairs, lens = item.pop("_pairs"), item.pop("_lens")
        source = sources[sequence]
        try:
            solved = solve_meteor_pose_from_pts(
                source_pts, source, Path(item["reference"]), pairs,
                run / "projects" / f"{source.stem}_aligned.pts",
                meteor_lens_info=lens,
                verified_median_error=float(item["match"]["full_resolution_median_error"]),
                ptgui=ptgui, work_dir=run / "ptgui_work")
            item["solved_pts"] = str(solved)
            item["status"] = "工程已生成（待画布验收）"
            if render_layers:
                from panorama_pts_canvas import render_exact_meteor_layer_from_pts
                layer = render_exact_meteor_layer_from_pts(solved, canvas,
                    run / "aligned_layers", ptgui_exe=ptgui)
                item["layer_tiff"] = layer["layer_tiff"]
                item["layer_evidence"] = layer
                item["status"] = "对齐图层已生成（待实际星空复核）"
        except Exception as exc:
            item["message"] = str(exc)
            item["status"] = "需处理"
    result = {"format": "meteor-pts-relative-alignment-v1",
              "original_project": str(source_pts),
              "native_canvas": str(canvas) if canvas else None,
              "base_size": base_size, "items": items,
              "status": "complete_with_errors" if any(i["status"] == "需处理" for i in items)
                        else "needs_visual_review"}
    manifest = run / "alignment_manifest.json"
    manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    result["manifest_path"] = str(manifest)
    result["output_dir"] = str(run)
    return result
