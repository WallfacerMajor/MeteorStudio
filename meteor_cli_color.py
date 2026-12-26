"""Headless laboratory and color commands using the GUI's processing services."""
from __future__ import annotations

import json
from pathlib import Path

from meteor_cli_common import output_parent


PATH = {"type": "string", "minLength": 1}
PATHS = {"type": "array", "items": PATH, "minItems": 1}
WB_SETTINGS = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "version": {"type": "integer", "enum": [1]},
        "warmth": {"type": "number", "minimum": -100, "maximum": 100},
        "tint": {"type": "number", "minimum": -100, "maximum": 100},
        "neutral": {"type": "array", "items": {"type": "number", "minimum": .125, "maximum": 8},
                    "minItems": 3, "maxItems": 3},
        "neutral_strength": {"type": "number", "minimum": 0, "maximum": 100},
        "raw_baseline": {"type": "string", "enum": ["camera", "daylight"]},
        "equipment": {"type": "object", "additionalProperties": False,
                      "properties": {name: {"type": "string"} for name in
                                     ("camera", "modification", "filter", "reference")}},
    },
}
POLLUTION_SETTINGS = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "direction": {"type": "string", "enum": ["bottom", "top", "left", "right"]},
        "start": {"type": "number", "minimum": 0, "maximum": .8},
        "falloff": {"type": "number", "minimum": .5, "maximum": 3},
        "strength": {"type": "number", "minimum": 0, "maximum": 1.5},
        "protected": {"type": "array", "items": {
            "type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
            "minItems": 4, "maxItems": 4}, "maxItems": 100},
    },
    "required": ["direction", "start", "falloff", "strength"],
}


def _folder_result(folder: Path, name: str) -> dict:
    folder = Path(folder).resolve()
    return {"output_dir": str(folder), "result_path": str(folder / name)}


def _experiment(payload: dict, mode: str) -> dict:
    from background_tasks import CancellationToken
    from laboratory import run_experiment
    paths = payload["sources"]
    parent = output_parent(payload["output_dir"], paths)
    folder = run_experiment(paths, parent, mode, CancellationToken("cli-laboratory", 1))
    return {"mode": mode, **_folder_result(folder,
            "quality.csv" if mode == "quality" else "result.tif"),
            "manifest_path": str(Path(folder).resolve() / "experiment.json")}


def _white_balance(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from white_balance import export_image
    source = payload["source"]
    parent = output_parent(payload["output_dir"], [source])
    folder = export_image(source, parent, payload.get("settings", {}),
                          CancellationToken("cli-white-balance", 1))
    return {**_folder_result(folder, "result.tif"),
            "manifest_path": str(Path(folder).resolve() / "white_balance.json")}


def _white_balance_batch(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from white_balance import export_batch
    sources = payload["sources"]
    parent = output_parent(payload["output_dir"], sources)
    folder = Path(export_batch(sources, parent, payload.get("settings", {}),
                               CancellationToken("cli-white-balance-batch", 1))).resolve()
    report_path = folder / "batch.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return {"output_dir": str(folder), "result_path": str(report_path),
            "status": report["status"], "items": report["items"]}


def _light_pollution(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from light_pollution import estimate, export_image
    from white_balance import read_source
    source = payload["source"]
    parent = output_parent(payload["output_dir"], [source])
    token = CancellationToken("cli-light-pollution", 1)
    settings = payload["settings"]
    model = estimate(read_source(source, reuse_decode=True), settings, token)
    folder = export_image(source, parent, settings, model, token, lambda *_: None)
    return {**_folder_result(folder, "result.tif"),
            "manifest_path": str(Path(folder).resolve() / "light_pollution.json"),
            "model": model}


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties,
            "required": required, "additionalProperties": False}


COMMANDS = {
    "laboratory.trails": {"summary": "固定机位星轨取亮叠加", "schema": _schema(
        {"sources": dict(PATHS, minItems=2), "output_dir": PATH}, ["sources", "output_dir"]),
        "run": lambda payload: _experiment(payload, "trails")},
    "laboratory.mean": {"summary": "已对齐照片平均降噪", "schema": _schema(
        {"sources": dict(PATHS, minItems=2), "output_dir": PATH}, ["sources", "output_dir"]),
        "run": lambda payload: _experiment(payload, "mean")},
    "laboratory.quality": {"summary": "批量画质体检 CSV", "schema": _schema(
        {"sources": PATHS, "output_dir": PATH}, ["sources", "output_dir"]),
        "run": lambda payload: _experiment(payload, "quality")},
    "color.white_balance": {"summary": "单张 16 位白平衡与改机校准", "schema": _schema(
        {"source": PATH, "output_dir": PATH, "settings": WB_SETTINGS},
        ["source", "output_dir"]), "run": _white_balance},
    "color.white_balance_batch": {"summary": "批量 16 位白平衡与改机校准", "schema": _schema(
        {"sources": PATHS, "output_dir": PATH, "settings": WB_SETTINGS},
        ["sources", "output_dir"]), "run": _white_balance_batch},
    "color.light_pollution": {"summary": "动态天空估计与方向性光污染校正", "schema": _schema(
        {"source": PATH, "output_dir": PATH, "settings": POLLUTION_SETTINGS},
        ["source", "output_dir", "settings"]), "run": _light_pollution},
}


def _white_balance_sample(payload: dict) -> dict:
    from white_balance import (calibration_for_reference, read_source, sample_neutral,
                               validate_settings)
    source = Path(payload["source"]).expanduser().resolve()
    image = read_source(source, payload.get("raw_baseline", "camera"), reuse_decode=True)
    x, y = payload["x"], payload["y"]
    gains = sample_neutral(image, x, y, payload.get("radius", 7))
    settings = calibration_for_reference(dict(payload.get("settings", {}),
                                              raw_baseline=payload.get("raw_baseline", "camera")), gains)
    return {"source": str(source), "x": x, "y": y, "gains": gains,
            "settings": validate_settings(settings)}


def _white_balance_suggest(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from neutral_candidates import suggest_neutral_points
    from white_balance import read_source
    source = Path(payload["source"]).expanduser().resolve()
    image = read_source(source, payload.get("raw_baseline", "camera"), reuse_decode=True)
    points = suggest_neutral_points(image, CancellationToken("cli-neutral", 1),
                                    payload.get("limit", 5))
    return {"source": str(source), "points": points}


def _white_balance_preset(payload: dict) -> dict:
    from white_balance import load_calibration_preset
    source = Path(payload["preset_path"]).expanduser().resolve()
    if not source.is_file():
        raise ValueError(f"Preset does not exist: {source}")
    return {"preset_path": str(source), "settings": load_calibration_preset(source)}


def _pollution_analyze(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from light_pollution import estimate, validate
    from white_balance import read_source
    source = Path(payload["source"]).expanduser().resolve()
    image = read_source(source, reuse_decode=True)
    settings = validate(payload["settings"])
    model = estimate(image, settings, CancellationToken("cli-pollution-model", 1))
    return {"source": str(source), "settings": settings, "model": model,
            "width": int(image.shape[1]), "height": int(image.shape[0])}


def _pollution_preview(payload: dict) -> dict:
    from background_tasks import CancellationToken
    from light_pollution import correct, estimate, validate
    from white_balance import make_pyramid, read_source, render_view
    from PIL import Image
    source = Path(payload["source"]).expanduser().resolve()
    output_parent(payload["output_dir"], [source])
    image = read_source(source, reuse_decode=True)
    settings = validate(payload["settings"])
    token = CancellationToken("cli-pollution-preview", 1)
    model = estimate(image, settings, token)
    h, w = image.shape[:2]
    maximum = payload.get("max_dimension", 1400)
    zoom = min(1.0, maximum / max(h, w))
    size = (max(1, round(w * zoom)), max(1, round(h * zoom)))
    rendered = render_view(make_pyramid(image, token), {}, zoom, (w / 2, h / 2),
                           size, processor=lambda view, x, y, z: correct(
                               view, settings, model, (h, w), (x, y), 1 / z))
    if rendered is None:
        raise ValueError("No visible pixels for preview")
    from meteor_cli_common import new_output_dir
    folder = new_output_dir(payload["output_dir"], [source], "light_pollution_preview")
    destination = folder / "preview.png"
    Image.fromarray(rendered[0], "RGB").save(destination)
    return {"output_dir": str(folder), "result_path": str(destination),
            "model": model, "width": rendered[0].shape[1],
            "height": rendered[0].shape[0], "clipped_fraction": rendered[2]}


def _laboratory_metrics(payload: dict) -> dict:
    from laboratory import quality_metrics, read_pixels
    source = Path(payload["source"]).expanduser().resolve()
    return {"source": str(source), "metrics": quality_metrics(read_pixels(source, reuse_decode=True))}


COMMANDS.update({
    "color.white_balance.sample": {"summary": "按原始像素坐标取中性参考并生成可应用校准",
        "schema": _schema({"source": PATH, "x": {"type": "integer", "minimum": 0},
                           "y": {"type": "integer", "minimum": 0},
                           "radius": {"type": "integer", "minimum": 0, "maximum": 100},
                           "raw_baseline": {"type": "string", "enum": ["camera", "daylight"]},
                           "settings": WB_SETTINGS}, ["source", "x", "y"]),
        "run": _white_balance_sample},
    "color.white_balance.suggest": {"summary": "推荐平滑中性参考点，结果需人工判断",
        "schema": _schema({"source": PATH, "limit": {"type": "integer", "minimum": 1, "maximum": 20},
                           "raw_baseline": {"type": "string", "enum": ["camera", "daylight"]}},
                          ["source"]), "run": _white_balance_suggest},
    "color.white_balance.preset": {"summary": "读取并校验白平衡 JSON 预设",
        "schema": _schema({"preset_path": PATH}, ["preset_path"]),
        "run": _white_balance_preset},
    "color.light_pollution.analyze": {"summary": "估计方向性光污染背景模型，不写图像",
        "schema": _schema({"source": PATH, "settings": POLLUTION_SETTINGS},
                          ["source", "settings"]), "run": _pollution_analyze},
    "color.light_pollution.preview": {"summary": "使用同一背景模型渲染 PNG 预览",
        "schema": _schema({"source": PATH, "settings": POLLUTION_SETTINGS,
                           "output_dir": PATH,
                           "max_dimension": {"type": "integer", "minimum": 256, "maximum": 4096}},
                          ["source", "settings", "output_dir"]),
        "run": _pollution_preview},
    "laboratory.metrics": {"summary": "读取单张照片的清晰度、背景和过曝指标",
        "schema": _schema({"source": PATH}, ["source"]), "run": _laboratory_metrics},
})

for _name, _spec in COMMANDS.items():
    if _name in {"color.white_balance", "color.white_balance_batch",
                 "color.light_pollution", "color.light_pollution.preview",
                 "laboratory.trails", "laboratory.mean", "laboratory.quality"}:
        _spec["outputs"] = {"output_dir": "absolute created result directory",
                            "result_path": "absolute primary output file"}
    elif _name == "color.white_balance.sample":
        _spec["outputs"] = {"gains": "measured RGB neutral gains",
                            "settings": "validated settings ready for color.white_balance"}
    elif _name == "color.white_balance.suggest":
        _spec["outputs"] = {"points": "reference suggestions; user review required"}
    elif _name == "color.white_balance.preset":
        _spec["outputs"] = {"settings": "validated white balance settings"}
    elif _name == "color.light_pollution.analyze":
        _spec["outputs"] = {"model": "estimated additive background model",
                            "settings": "validated correction settings"}
    elif _name == "laboratory.metrics":
        _spec["outputs"] = {"metrics": "width, height, sharpness, background and clipped fraction"}
