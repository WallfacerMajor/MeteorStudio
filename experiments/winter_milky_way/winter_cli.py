"""Headless CLI for winter Milky Way enhancement and local AI handoff."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import math
import tifffile

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

if __package__:
    from .engine import validate
    from .winter_workflow import open_developed, export_enhanced
    from .region_masks import validate_mask
    from .ground_editor import open_project
else:
    from engine import validate
    from winter_workflow import open_developed, export_enhanced
    from region_masks import validate_mask
    from ground_editor import open_project


UI_SLIDERS = frozenset(("strength", "galaxy", "galaxy_hue", "galaxy_saturation",
    "galaxy_transition", "galaxy_broad", "galaxy_detail", "emission", "emission_transition",
    "emission_reach", "emission_hue", "emission_saturation", "band", "color", "dust",
    "stars", "sky_balance", "sky_exposure", "glow", "width", "ground_blend", "lp_reblend",
    "lp_gradient.exposure", "lp_gradient.temp", "lp_gradient.feather"))


def _apply_slider_values(settings, assignments):
    result = dict(settings)
    for assignment in assignments:
        key, separator, raw = assignment.partition("=")
        if not separator or key not in UI_SLIDERS:
            raise ValueError(f"--set 需使用界面滑块 KEY=VALUE：{assignment}")
        try:
            value = float(raw)
        except ValueError as exc:
            raise ValueError(f"--set 数值无效：{assignment}") from exc
        minimum, maximum = {"width": (3, 100), "lp_gradient.exposure": (-2, .5),
                            "lp_gradient.temp": (-50, 50)}.get(key, (0, 100))
        if not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f"{key} 超出界面范围 {minimum}–{maximum}：{raw}")
        if key.startswith("lp_gradient."):
            result["lp_gradient"] = {**result.get("lp_gradient", {}), key.split(".")[1]: value}
        else:
            result[key] = value / 100 if key == "width" else value
        if key.startswith("lp_gradient.") or key == "ground_blend":
            result["processing_version"] = 2
        if key == "glow":
            result["glow_enabled"] = value > 0
    return validate(result)


def _same_registered_canvas(source, identity):
    """Accept old local selections only for a verifiable derivative of that frame."""
    sidecar_path = Path(source).parent / "winter-stack.json"
    if not sidecar_path.is_file():
        return False
    try:
        record = json.loads(sidecar_path.read_text(encoding="utf-8"))
        original = Path(record["source_identity"]["path"]).resolve()
        stat = original.stat()
        source_identity = record["source_identity"]
        if source_identity != identity or stat.st_size != identity["size"] or stat.st_mtime_ns != identity["modified_ns"]:
            return False
        old_sidecar = json.loads((original.parent / "winter-stack.json").read_text(encoding="utf-8"))
        return (Path(record["source_siril_dir"]).resolve() == original.parent.resolve()
                and record["crop_xywh"] == old_sidecar["crop_xywh"]
                and tifffile.memmap(source).shape == tifffile.memmap(original).shape)
    except (KeyError, TypeError, ValueError, OSError):
        return False


def _read_settings(path, source, *, global_only_on_mismatch=False):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError("参数文件须为 JSON 对象")
    if "settings" in document:
        saved = document["settings"]
        identity = document.get("source_identity")
        if not isinstance(saved, dict):
            raise ValueError("导出记录中的 settings 无效")
    else:
        saved = document
        identity = saved.get("source_identity")
    if not any(key in saved for key in
               ("strength", "galaxy", "emission", "masks", "points", "lp_gradient", "ground_blend")):
        raise ValueError("文件不包含冬季银河参数")
    data = validate(saved)
    for mask in data["masks"]:
        validate_mask(mask)
    if source is not None and (data["masks"] or data["points"]) and (identity is not None or global_only_on_mismatch):
        stat = Path(source).stat()
        try:
            same = (os.path.normcase(str(Path(identity["path"]).resolve())) ==
                    os.path.normcase(str(Path(source).resolve())) and
                    identity["size"] == stat.st_size and
                    identity["modified_ns"] == stat.st_mtime_ns)
        except (KeyError, TypeError, ValueError):
            same = False
        if not same and not _same_registered_canvas(source, identity):
            if global_only_on_mismatch:
                data.update(masks=[], points=[])
            else:
                raise ValueError("参数绑定的原图与当前输入不同，不能移用局部蒙版或银河中心线")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="冬季银河独立增强 CLI（无需 Tk）")
    parser.add_argument("source", type=Path, help="显影原图")
    parser.add_argument("--starless", type=Path, required=True, help="对应无星 RGB16 TIFF")
    parser.add_argument("--settings", type=Path, required=True, help="JSON 参数，含可选 masks")
    parser.add_argument("--output", type=Path, required=True, help="导出根目录（自动新建时间戳子目录）")
    parser.add_argument("--photoshop", action="store_true", help="同时导出可供 Photoshop 编辑的底图、成片与蒙版")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="重复指定界面数值滑块；范围 0–100，width 为短边百分比 3–100")
    args = parser.parse_args(argv)
    try:
        settings = _apply_slider_values(_read_settings(args.settings, args.source), args.set)
        prepared = open_developed(args.source, starless_source=args.starless)
        ground_project = open_project(prepared.source, prepared.model.shape)
        ground_mask = (ground_project.protection_mask if ground_project and ground_project.protection_mask is not None
                       else ground_project.mask if ground_project else None)
        width, height = prepared.model.shape[1], prepared.model.shape[0]
        for mask in settings["masks"]:
            if tuple(mask["geometry"]["size"]) != (width, height):
                raise ValueError(f"局部蒙版 {mask['name']} 尺寸与当前原图不符")
        if args.photoshop:
            if __package__:
                from .winter_ps import export_photoshop
            else:
                from winter_ps import export_photoshop
            folder = export_photoshop(prepared, args.output, settings, ground_mask=ground_mask)
        else:
            folder = export_enhanced(prepared, args.output, settings, ground_mask=ground_mask)
        print(json.dumps({"status": "complete", "folder": str(folder)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
