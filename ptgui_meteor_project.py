"""Add one meteor exposure to a copy of an existing PTGui panorama project.

This module only accepts already verified, relative Siril star correspondences.
It never modifies the supplied project or any source image.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from meteor_raw_io import RAW_SUFFIXES, image_info
from ptgui_pipeline import (ImageLensInfo, _ptgui_input, _run,
                            configure_single_star_project)


def _project_images(project: dict, original_dir: Path) -> list[Path]:
    result = []
    for group in project["imagegroups"]:
        images = group.get("images", [])
        if len(images) != 1:
            raise ValueError("PTS 含多曝光图片组，暂无法安全追加单张流星")
        name = images[0].get("filename")
        if not name:
            raise ValueError("PTS 有图片缺少路径")
        path = Path(name)
        path = path if path.is_absolute() else original_dir / path
        result.append(path.resolve(strict=True))
    return result


def _validate_pairs(pairs, reference_size: tuple[int, int], meteor_size: tuple[int, int]) -> None:
    if len(pairs) < 8:
        raise ValueError(f"实星控制点不足：至少 8 对，当前 {len(pairs)} 对")
    source = np.asarray([point[0] for point in pairs], dtype=np.float64)
    target = np.asarray([point[1] for point in pairs], dtype=np.float64)
    if source.shape != (len(pairs), 2) or target.shape != source.shape:
        raise ValueError("星点坐标必须是二维像素位置")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("星点坐标含非有限值")
    for points, (width, height) in ((source, meteor_size), (target, reference_size)):
        if (points[:, 0] < 0).any() or (points[:, 0] >= width).any() or (points[:, 1] < 0).any() or (points[:, 1] >= height).any():
            raise ValueError("星点坐标超出原图")
        if len(np.unique(np.rint(points).astype(int), axis=0)) < 8:
            raise ValueError("星点有重复，独立控制点不足")
        span = np.ptp(points, axis=0)
        if span[0] < width * 0.03 or span[1] < height * 0.03:
            raise ValueError("星点覆盖范围不足，无法约束新图位姿")


def _image_size(path: Path) -> tuple[int, int]:
    if path.suffix.lower() in RAW_SUFFIXES:
        width, height, *_ = image_info(path)
        return width, height
    with Image.open(path) as image:
        return image.size


def create_meteor_project_from_pts(
    project_file: Path,
    meteor_file: Path,
    reference_file: Path,
    pairs: list[tuple[np.ndarray, np.ndarray]],
    output_file: Path,
    *,
    meteor_lens_info: ImageLensInfo,
    verified_median_error: float,
) -> Path:
    """Create a one-meteor PTS with original image geometry locked.

    ``pairs`` are full resolution meteor → reference coordinates, derived from
    the current two images' measured stars. The caller must verify held-out
    stars separately. This prepares a PTGui optimizer input; it does not claim
    that optimization or panorama canvas validation has already succeeded.
    """
    project_file = Path(project_file).resolve(strict=True)
    meteor_file = Path(meteor_file).resolve(strict=True)
    reference_file = Path(reference_file).resolve(strict=True)
    output_file = Path(output_file)
    if output_file.exists():
        raise FileExistsError(output_file)
    if output_file.resolve() == project_file:
        raise ValueError("输出工程不可覆盖原工程")
    if not math.isfinite(verified_median_error) or verified_median_error > 8:
        raise ValueError("实星匹配误差未通过验证")
    if not 1 <= meteor_lens_info.focal_length <= 300 or not 1 <= meteor_lens_info.sensor_diagonal <= 100:
        raise ValueError("流星原图镜头参数无效")
    data = json.loads(project_file.read_text(encoding="utf-8"))
    project = data["project"]
    paths = _project_images(project, project_file.parent)
    output_parent = output_file.resolve().parent
    if output_parent == project_file.parent or any(output_parent == path.parent for path in paths):
        raise ValueError("输出工程目录必须与原 PTS 和所有输入图片目录分开")
    try:
        reference_index = paths.index(reference_file)
    except ValueError as exc:
        raise ValueError("所选参考原图不在 PTS 内") from exc
    if meteor_file in paths:
        raise ValueError("流星原图已在 PTS 中，请选择单独的新素材")
    rw, rh = _image_size(reference_file)
    mw, mh = _image_size(meteor_file)
    _validate_pairs(pairs, (rw, rh), (mw, mh))

    # The copied PTS lives elsewhere, so all original relative input paths
    # must be made absolute. Their pixels and the original PTS stay untouched.
    for group, path in zip(project["imagegroups"], paths):
        group["images"][0]["filename"] = str(path)
        for position in (group["position"], group["linkable"]["position"]):
            position["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
    project["pathseparator"] = "\\" if __import__("os").name == "nt" else "/"
    new_index = len(paths)
    reference_group = project["imagegroups"][reference_index]
    new_group = copy.deepcopy(reference_group)
    new_group["size"] = [mw, mh]
    new_group["maskbitmap"] = None
    new_group["linkable"]["maskbitmap"] = None
    new_group["images"][0]["filename"] = str(meteor_file)
    new_group["images"][0]["metadata"] = {}
    new_group["images"][0]["photometric"] = copy.deepcopy(reference_group["images"][0].get("photometric", {}))
    for position in (new_group["position"], new_group["linkable"]["position"]):
        position["optimizerflags"].update({"yaw": True, "pitch": True, "roll": True})
    new_lens = copy.deepcopy(project["globallenses"][reference_group["globallens"]])
    params = new_lens["lens"]["params"]
    params.update({"projection": "rectilinear", "focallength": float(meteor_lens_info.focal_length),
                   "sensordiagonal": float(meteor_lens_info.sensor_diagonal),
                   "a": 0, "b": 0, "c": 0, "cropcenteroffset": {"longside": 0, "shortside": 0}})
    new_lens["lens"]["optimizerflags"].update({"fov": False, "a": False, "b": False, "c": False, "fisheyefactor": False})
    new_lens["shift"]["params"].update({"longside": 0, "shortside": 0})
    new_lens["shift"]["optimizerflags"].update({"longside": False, "shortside": False})
    new_lens["shear"]["params"].update({"hshear": 0, "vshear": 0})
    new_lens["shear"]["optimizerflags"].update({"hshear": False, "vshear": False})
    new_group["globallens"] = len(project["globallenses"])
    project["globallenses"].append(new_lens)
    project["imagegroups"].append(new_group)
    project["controlpoints"].extend({
        "t": 0,
        "0": [reference_index, 0, round(float(dst[0])), round(float(dst[1]))],
        "1": [new_index, 0, round(float(src[0])), round(float(src[1]))],
    } for src, dst in pairs)
    project["optimizer"]["simplemode"] = False
    project["optimizer"]["simplemodesettings"].update({"anchorimagegroup": reference_index, "optimizefov": False, "optimizelens": "none"})
    project["projectsettings"]["alignsettings"].update({"generatecp": False, "optimize": True,
        "straighten": False, "fit": False, "chooseprojection": False, "optimizeexposure": False})
    project["projectsettings"]["batchstitchersettings"].update({"align": True, "stitch": False})
    # A copied PTS may still name the user's original finished panorama.
    # Redirect it even though this stage requests optimization only.
    project["panoramaparams"]["outputfile"] = str(output_parent / f"{output_file.stem}_isolated_output.tif")
    project["outputcomponents"].update({"ldrpanorama": False, "ldrlayers": False,
                                         "ldrblendplanes": False})
    project["autocpdone"] = True
    project["hasbeenoptimized"] = False
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
    return output_file


def solve_meteor_pose_from_pts(
    project_file: Path,
    meteor_file: Path,
    reference_file: Path,
    pairs: list[tuple[np.ndarray, np.ndarray]],
    output_file: Path,
    *,
    meteor_lens_info: ImageLensInfo,
    verified_median_error: float,
    ptgui: Path,
    work_dir: Path,
) -> Path:
    """Solve one new pose in PTGui, then transfer only that pose to original PTS.

    The returned project retains the original panorama/crop/output-size
    settings. A separate actual layer export and canvas-size check are still
    required before it may be used as an aligned composite source.
    """
    project_file = Path(project_file).resolve(strict=True)
    reference_file = Path(reference_file).resolve(strict=True)
    meteor_file = Path(meteor_file).resolve(strict=True)
    output_file = Path(output_file)
    work_dir = Path(work_dir)
    if work_dir.resolve() == project_file.parent or work_dir.resolve() == meteor_file.parent:
        raise ValueError("PTGui 临时目录必须与原工程及原片目录分开")
    work_dir.mkdir(parents=True, exist_ok=True)
    original = json.loads(project_file.read_text(encoding="utf-8"))["project"]
    paths = _project_images(original, project_file.parent)
    try:
        reference_index = paths.index(reference_file)
    except ValueError as exc:
        raise ValueError("参考原图不在 PTS 内") from exc
    reference_group = original["imagegroups"][reference_index]
    reference_lens = original["globallenses"][reference_group["globallens"]]
    lens_params = reference_lens["lens"]["params"]
    reference_info = ImageLensInfo(float(lens_params["focallength"]),
                                   float(lens_params["sensordiagonal"]), None, "PTS")
    rw, rh = _image_size(reference_file)
    input_meteor = _ptgui_input(meteor_file, work_dir / "raw16_inputs")
    mini = work_dir / f"{output_file.stem}_two_image.pts"
    if mini.exists():
        raise FileExistsError(mini)
    log_file = work_dir / f"{output_file.stem}_ptgui.log"
    _run([str(ptgui), "-createproject", str(reference_file), str(input_meteor),
          "-output", str(mini)], work_dir, log_file)
    configure_single_star_project(mini, pairs, reference_info,
                                  meteor_lens_info, rw, rh)
    data = json.loads(mini.read_text(encoding="utf-8"))
    model = data["project"]
    model["globallenses"][0] = copy.deepcopy(reference_lens)
    for part in ("lens", "shift", "shear"):
        flags = model["globallenses"][0][part]["optimizerflags"]
        for key in flags:
            if key != "vp":
                flags[key] = False
    base_pose = {axis: float(reference_group["position"]["params"][axis])
                 for axis in ("yaw", "pitch", "roll")}
    for group in model["imagegroups"]:
        for position in (group["position"], group["linkable"]["position"]):
            position["params"].update(base_pose)
    model["projectsettings"]["alignsettings"].update({
        "generatecp": True, "roughlyalign": False, "isprealigned": True,
        "straighten": False, "fit": False, "chooseprojection": False,
        "optimizeexposure": False,
    })
    model["projectsettings"]["batchstitchersettings"].update({"align": True, "stitch": False})
    model["panoramaparams"]["outputfile"] = str(work_dir / f"{output_file.stem}_two_image_isolated.tif")
    model["outputcomponents"].update({"ldrpanorama": False, "ldrlayers": False,
                                       "ldrblendplanes": False})
    verified_points = copy.deepcopy(model["controlpoints"])
    mini.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
    _run([str(ptgui), "-stitchnogui", str(mini)], work_dir, log_file)
    solved = json.loads(mini.read_text(encoding="utf-8"))["project"]
    if not solved.get("hasbeenoptimized") or solved["controlpoints"] != verified_points:
        raise RuntimeError("PTGui 未完成仅用验证星点的优化")
    for axis, value in base_pose.items():
        if abs(float(solved["imagegroups"][0]["position"]["params"][axis]) - value) > 1e-6:
            raise RuntimeError("PTGui 改变了原参考图位姿，拒绝转移结果")
    if solved["globallenses"][0]["lens"]["params"] != reference_lens["lens"]["params"]:
        raise RuntimeError("PTGui 改变了原参考镜头，拒绝转移结果")
    new_pose = {axis: float(solved["imagegroups"][1]["position"]["params"][axis])
                for axis in ("yaw", "pitch", "roll")}
    if not all(math.isfinite(value) for value in new_pose.values()):
        raise RuntimeError("PTGui 流星位姿无效")
    create_meteor_project_from_pts(project_file, input_meteor, reference_file,
                                   pairs, output_file,
                                   meteor_lens_info=meteor_lens_info,
                                   verified_median_error=verified_median_error)
    final = json.loads(output_file.read_text(encoding="utf-8"))
    project = final["project"]
    for position in (project["imagegroups"][-1]["position"],
                     project["imagegroups"][-1]["linkable"]["position"]):
        position["params"].update(new_pose)
    project["hasbeenoptimized"] = True
    project["projectsettings"]["alignsettings"].update({
        "generatecp": False, "optimize": False, "roughlyalign": False,
        "isprealigned": True,
    })
    project["projectsettings"]["batchstitchersettings"].update({"align": False, "stitch": False})
    output_file.write_text(json.dumps(final, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
    evidence = {
        "source_raw": str(meteor_file), "source_ptgui_input": str(input_meteor),
        "reference": str(reference_file), "original_project": str(project_file),
        "two_image_project": str(mini), "control_points": len(pairs),
        "verified_median_error": float(verified_median_error),
        "reference_index": reference_index, "meteor_index": len(paths),
        "new_position": new_pose,
        "canvas_size_verified": False,
    }
    output_file.with_suffix(".json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_file
