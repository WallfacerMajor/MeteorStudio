"""Create a new panorama canvas from the user's original PTGui project."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path

import tifffile
from software_registry import software_program_path


def generate_base_from_pts(project_file: str | Path, output_dir: str | Path,
                           *, ptgui_exe: str | Path | None = None,
                           fraction_of_optimum: float = 1.0,
                           check_cancelled=None) -> dict:
    """Stitch a read-only PTS through a writable copy into an isolated folder.

    ``fraction_of_optimum`` may be reduced for a geometry preview; formal
    full-resolution compositing uses 1.0. The returned dimensions come from
    PTGui's actual rendered TIFF, never a guess from another panorama.
    """
    source = Path(project_file).resolve()
    out = Path(output_dir).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if out == source.parent or source.parent in out.parents:
        raise ValueError("输出目录必须与原 PTS 及其素材分开")
    if not 0 < fraction_of_optimum <= 1:
        raise ValueError("输出比例须在 0 到 1 之间")
    from ptgui_pipeline import _run_cancellable_process, default_ptgui_path
    exe = software_program_path("ptgui", ptgui_exe or default_ptgui_path() or "").absolute()
    if not exe.is_file():
        raise FileNotFoundError("未找到 PTGui；请配置 PTGui 程序路径")
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    project = data["project"]
    images = [image for group in project["imagegroups"]
              for image in group.get("images", [])]
    if not images:
        raise ValueError("PTS 中没有原始拼接照片")
    input_folders = {source.parent}
    for image in images:
        path = Path(image["filename"])
        if not path.is_absolute():
            path = source.parent / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"PTS 原片不可访问：{path}")
        input_folders.add(path.parent)
        image["filename"] = str(path)
    if any(out == folder or folder in out.parents for folder in input_folders):
        raise ValueError("输出目录必须与 PTS 和所有原片目录分开")
    run = out / ("pts_canvas_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    canvas = run / "PTGui_原生底图.tif"
    copy = run / "PTGui_原生底图副本.pts"
    project["outputcomponents"].update({"ldrpanorama": True, "ldrlayers": False,
                                         "ldrblendplanes": False,
                                         "hdrlayers": False, "hdrblended": False,
                                         "hdrblendplanes": False})
    project["outputsize"] = {"mode": "relative",
                             "fractionofoptimumsize": fraction_of_optimum}
    project["panoramaparams"]["outputfile"] = str(canvas)
    project["panoramaparams"]["fileformat"] = "tiff"
    project["panoramaparams"]["tiffparams"].update({"datatype": "u16"})
    settings = project["projectsettings"]
    settings["alignsettings"].update({"generatecp": False, "optimize": False,
                                      "optimizeexposure": False})
    settings["batchstitchersettings"].update({"align": False, "stitch": True})
    copy.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n",
                    encoding="utf-8")
    code, message = _run_cancellable_process([str(exe), "-stitchnogui", str(copy)], run, check_cancelled)
    (run / "ptgui.log").write_text(message, encoding="utf-8")
    if code or not canvas.is_file():
        raise RuntimeError(f"PTGui 未生成原生底图；退出码 {code}，详见 {run / 'ptgui.log'}")
    with tifffile.TiffFile(canvas) as tif:
        height, width = tif.pages[0].shape[:2]
        if tif.pages[0].dtype.name != "uint16":
            raise ValueError("PTGui 输出不是 16 位 TIFF")
    manifest = {"base_path": str(canvas), "base_size": [width, height],
                "source_pts": str(source), "project_copy": str(copy),
                "ptgui_log": str(run / "ptgui.log"),
                "fraction_of_optimum": fraction_of_optimum}
    (run / "canvas_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False,
                                                         indent=2), encoding="utf-8")
    return {**manifest, "manifest_path": str(run / "canvas_manifest.json")}


def render_meteor_layer_from_pts(project_file: str | Path, output_dir: str | Path,
                                 *, fraction_of_optimum: float = 1.0,
                                 ptgui_exe: str | Path | None = None) -> dict:
    """Render only the last, newly solved meteor image on the PTS canvas."""
    source, out = Path(project_file).resolve(), Path(output_dir).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if out == source.parent or source.parent in out.parents:
        raise ValueError("流星层输出必须与求解 PTS 分开")
    if not 0 < fraction_of_optimum <= 1:
        raise ValueError("输出比例须在 0 到 1 之间")
    from ptgui_pipeline import _run_cancellable_process, default_ptgui_path
    exe = software_program_path("ptgui", ptgui_exe or default_ptgui_path() or "").absolute()
    if not exe.is_file():
        raise FileNotFoundError("未找到 PTGui")
    data = json.loads(source.read_text(encoding="utf-8-sig"))
    project = data["project"]
    groups = project["imagegroups"]
    if len(groups) < 2 or not project.get("hasbeenoptimized"):
        raise ValueError("流星 PTS 尚未优化，禁止导出为对齐图层")
    new = groups[-1]
    for index, group in enumerate(groups):
        for image in group.get("images", []):
            path = Path(image["filename"])
            if not path.is_absolute():
                path = source.parent / path
            if not path.is_file():
                raise FileNotFoundError(path)
            image["filename"] = str(path.resolve())
            image["include"] = index == len(groups)-1
            image["includeinpreview"] = index == len(groups)-1
    run = out / ("pts_meteor_layer_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    output = run / "流星源层.tif"
    copy = run / "流星源层副本.pts"
    project["outputcomponents"].update({"ldrpanorama": False, "ldrlayers": True,
                                         "ldrblendplanes": False, "hdrlayers": False,
                                         "hdrblended": False, "hdrblendplanes": False})
    project["outputsize"] = {"mode": "relative",
                             "fractionofoptimumsize": fraction_of_optimum}
    project["panoramaparams"]["outputfile"] = str(output)
    project["panoramaparams"]["fileformat"] = "tiff"
    project["panoramaparams"]["tiffparams"].update({"datatype": "u16",
                                                     "compression": "none",
                                                     "alphatype": "unassociated"})
    project["projectsettings"]["alignsettings"].update({"generatecp": False,
                                                           "optimize": False,
                                                           "optimizeexposure": False})
    project["projectsettings"]["batchstitchersettings"].update({"align": False,
                                                                   "stitch": True})
    copy.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n",
                    encoding="utf-8")
    code, message = _run_cancellable_process([str(exe), "-stitchnogui", str(copy)], run)
    (run / "ptgui.log").write_text(message, encoding="utf-8")
    products = sorted(run.glob("流星源层*.tif"))
    if code or len(products) != 1:
        raise RuntimeError(f"PTGui 流星层导出失败：退出码 {code}，文件 {len(products)}，见 {run / 'ptgui.log'}")
    with tifffile.TiffFile(products[0]) as tif:
        height, width = tif.pages[0].shape[:2]
        channels = tif.pages[0].shape[-1]
        if tif.pages[0].dtype.name != "uint16" or channels != 4:
            raise ValueError("PTGui 流星层必须是 16 位 RGBA")
    return {"layer_tiff": str(products[0]), "layer_size": [width, height],
            "source_pts": str(source), "project_copy": str(copy),
            "ptgui_log": str(run / "ptgui.log"),
            "fraction_of_optimum": fraction_of_optimum,
            "meteor_source": new["images"][0]["filename"]}


def render_exact_meteor_layer_from_pts(project_file: str | Path,
                                       base_tiff: str | Path,
                                       output_dir: str | Path,
                                       *, ptgui_exe: str | Path | None = None) -> dict:
    """Probe PTGui's changed optimum, then render on exactly the base canvas."""
    with tifffile.TiffFile(base_tiff) as tif:
        base_height, base_width = tif.pages[0].shape[:2]
    output = Path(output_dir).resolve()
    probe = render_meteor_layer_from_pts(project_file, output / "size_probe",
                                         fraction_of_optimum=.05, ptgui_exe=ptgui_exe)
    # PTGui's optimum changes when a new lens enters the project. The original
    # fraction=1 must never be assumed to preserve the existing base canvas.
    optimum_w = probe["layer_size"][0] / .05
    fraction = base_width / optimum_w
    last = probe
    for attempt in range(4):
        if not 0 < fraction <= 1:
            raise ValueError("新图层的 PTGui 原生尺寸无法匹配底图")
        current = render_meteor_layer_from_pts(
            project_file, output / f"exact_{attempt+1}",
            fraction_of_optimum=fraction, ptgui_exe=ptgui_exe)
        last = current
        width, height = current["layer_size"]
        if (width, height) == (base_width, base_height):
            return {**current, "base_size": [base_width, base_height],
                    "canvas_size_verified": True,
                    "size_probe": probe["layer_tiff"]}
        # A single relative fraction controls both dimensions. A correction
        # from the two observed axes can land inside the integer rounding bin.
        correction_w = (base_width-width) * fraction/max(1,width)
        correction_h = (base_height-height) * fraction/max(1,height)
        correction = (correction_w+correction_h)/2
        if abs(correction) < 1e-8:
            correction = (1 if width < base_width or height < base_height else -1) * fraction/max(width,height)/4
        fraction += correction
    raise ValueError(f"PTGui 图层画布 {last['layer_size']} 与底图 {[base_width,base_height]} 不一致；已保留输出供核对")
