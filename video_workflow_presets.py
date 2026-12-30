"""Portable camera-video parameter presets with separate, versioned formats."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace


_SUFFIXES = {
    "retime": ".meteorretime",
    "retime_curve": ".meteorretimecurve",
    "live_same": ".meteorsame",
    "live_same_curve": ".meteorsamecurve",
}
_SCHEMAS = {kind: f"meteorstudio.video.{kind}" for kind in _SUFFIXES}
_VERSION = 1
_LOCAL_VERSION = 2
_DENSITY_POINTS_VERSION = 2
_MAX_BYTES = 32_768
_RETIME_CURVE = ("transition", "transition_curve")
_DENSITY_CURVE = ("density_preset", "density")
_FIELDS = {
    "retime": ("background_speed", "meteor_speed", "buffer_seconds", "merge_nearby", "merge_gap",
               *_RETIME_CURVE),
    "retime_curve": _RETIME_CURVE,
    "live_same": ("onset_min", "onset_max", *_DENSITY_CURVE),
    "live_same_curve": _DENSITY_CURVE,
}


def preset_suffix(kind):
    try:
        return _SUFFIXES[kind]
    except (KeyError, TypeError) as error:
        raise ValueError("未知的视频配置类型") from error


def _numeric(value, minimum, maximum, label, *, integer=False):
    if (type(value) not in (int, float) or not minimum <= value <= maximum or
            integer and (type(value) is not int and not value.is_integer())):
        raise ValueError(f"{label}需要在 {minimum:g}–{maximum:g} 之间")
    return int(value) if integer else float(value)


def _shape(mapping, fields, label):
    if not isinstance(mapping, dict) or set(mapping) != set(fields):
        raise ValueError(f"{label}的字段缺失或含有不支持的内容")


def _retime_fields(settings, kind):
    from video_intervals import TRANSITION_CURVES

    transition = _numeric(settings["transition"], 0, 600, "过渡时长", integer=True)
    curve = settings["transition_curve"]
    if curve not in TRANSITION_CURVES:
        raise ValueError("变速过渡曲线类型无效")
    result = {"transition": transition, "transition_curve": curve}
    if kind == "retime":
        merge = settings["merge_nearby"]
        if type(merge) is not bool:
            raise ValueError("相邻片段合并开关无效")
        result.update(background_speed=_numeric(settings["background_speed"], 1, 64, "非流星段最高倍速"),
                      meteor_speed=_numeric(settings["meteor_speed"], 25, 100, "流星速度百分比", integer=True),
                      buffer_seconds=_numeric(settings["buffer_seconds"], 0, 60, "缓冲秒数"),
                      merge_nearby=merge, merge_gap=_numeric(settings["merge_gap"], 0, 60, "合并间隔"))
    return result


def _positioned_density(value):
    return bool(value) and isinstance(value[0], (list, tuple))


def _same_fields(settings, kind):
    from video_live_same_screen import ONSET_DENSITY_PRESETS, normalize_onset_density, onset_density_points

    preset, value = settings["density_preset"], settings["density"]
    if not isinstance(preset, str) or preset not in ("original", "custom", *ONSET_DENSITY_PRESETS):
        raise ValueError("同屏出场曲线类型无效")
    if value is not None and not isinstance(value, (tuple, list)):
        raise ValueError("同屏出场曲线需要有效控制点")
    points = normalize_onset_density(value)
    if (preset == "original" and points is not None or
            preset == "custom" and points is None or
            preset in ONSET_DENSITY_PRESETS and onset_density_points(points) != onset_density_points(preset)):
        raise ValueError("同屏出场曲线与其类型不一致")
    serialized = ([list(point) for point in points] if _positioned_density(points) else
                  list(points) if points is not None else None)
    result = {"density_preset": preset, "density": serialized}
    if kind == "live_same":
        first = _numeric(settings["onset_min"], 0, 3600, "最早出场时间")
        last = _numeric(settings["onset_max"], 0, 3600, "最晚出场时间")
        if first > last:
            raise ValueError("最早出场时间不能晚于最晚时间")
        result.update(onset_min=first, onset_max=last)
    return result


def _selection_profile(value):
    if not isinstance(value, dict):
        raise ValueError("所选区间的参数无效")
    kind = value.get("kind")
    if kind not in ("meteor", "buffer", "nonmeteor"):
        raise ValueError("所选区间的类型无效")
    has_length = kind == "buffer" and "buffer_seconds" in value
    _shape(value, ("kind", "peak", "buffer_seconds") if has_length else ("kind", "peak"), "所选区间参数")
    low, high = (1, 64) if kind == "nonmeteor" else (.25, 1)
    result = {"kind": kind, "peak": _numeric(value["peak"], low, high, "所选区间倍速")}
    if has_length:
        result["buffer_seconds"] = _numeric(value["buffer_seconds"], 0, 3600, "所选缓冲秒数")
    return result


def _local_parameters(settings, kind):
    from video_intervals import normalize_speed_curve

    if not isinstance(settings, dict):
        raise ValueError("所选区间参数无效")
    selected_kind = settings.get("kind")
    if kind == "retime_curve" and selected_kind != "nonmeteor":
        raise ValueError("速度曲线配置只适用于非流星段")
    if selected_kind == "nonmeteor":
        _shape(settings, ("kind", "curve"), "非流星段配置")
        return {"kind": selected_kind, "curve": normalize_speed_curve(settings["curve"])}
    if selected_kind == "meteor":
        _shape(settings, ("kind", "peak", "buffer_before", "buffer_after"), "流星配置")
        return {"kind": selected_kind, "peak": _numeric(settings["peak"], .25, 1, "流星倍速"),
                "buffer_before": _numeric(settings["buffer_before"], 0, 60, "前侧缓冲秒数"),
                "buffer_after": _numeric(settings["buffer_after"], 0, 60, "后侧缓冲秒数")}
    if selected_kind == "buffer":
        _shape(settings, ("kind", "peak", "buffer_seconds"), "缓冲配置")
        return {"kind": selected_kind, "peak": _numeric(settings["peak"], .25, 1, "缓冲倍速"),
                "buffer_seconds": _numeric(settings["buffer_seconds"], 0, 60, "缓冲秒数")}
    raise ValueError("所选区间类型无效")


def _common_selection(state, selected, fps, info, kind):
    from studio_qt.live_video_review import interval_parameters, intervals_for_export

    chosen = tuple(selected or ())
    if not chosen:
        raise ValueError("请先选择要保存配置的区间")
    first = chosen[0]
    if any(item.kind != first.kind for item in chosen[1:]):
        raise ValueError("所选区间类型不同，无法保存为一组共同参数")
    if first.kind == "meteor" and info is None:
        raise ValueError("保存流星的两侧缓冲需要源视频信息")
    if info is None:
        info = SimpleNamespace(fps=_numeric(fps, .001, 1000, "原片帧率"))
    timeline = intervals_for_export(state, info) if first.kind == "meteor" else None
    values = []
    for item in chosen:
        current = interval_parameters(state, info, item, timeline=timeline)
        if item.kind == "nonmeteor":
            current = {"curve": current["curve"]}
        values.append(_local_parameters({"kind": item.kind, **current}, kind))
    if any(value != values[0] for value in values[1:]):
        raise ValueError("所选区间的速度、曲线或缓冲不同，无法保存为一组共同参数")
    return values[0]


def _validated(value, kind):
    preset_suffix(kind)
    if not isinstance(value, dict):
        raise ValueError("视频配置必须为 JSON 对象")
    if value.get("schema") != _SCHEMAS[kind]:
        raise ValueError("配置类型与当前工作页不一致")
    version = value.get("version")
    if type(version) is not int:
        raise ValueError("不支持此视频配置版本")
    if version == _LOCAL_VERSION and kind.startswith("retime"):
        _shape(value, ("schema", "version", "settings"), "所选区间配置")
        return {"schema": _SCHEMAS[kind], "version": _LOCAL_VERSION,
                "settings": _local_parameters(value["settings"], kind)}
    local = "selection" in value and kind == "retime"
    top = ("schema", "version", "settings", "selection") if local else ("schema", "version", "settings")
    _shape(value, top, "视频配置")
    allowed = (_VERSION,) if kind.startswith("retime") else (_VERSION, _DENSITY_POINTS_VERSION)
    if version not in allowed:
        raise ValueError("不支持此视频配置版本")
    settings = value["settings"]
    _shape(settings, _FIELDS[kind], "视频设置")
    normalized = _retime_fields(settings, kind) if kind.startswith("retime") else _same_fields(settings, kind)
    if kind.startswith("live_same") and (
            _positioned_density(normalized["density"]) != (version == _DENSITY_POINTS_VERSION)):
        raise ValueError("同屏出场曲线与配置文件版本不一致")
    result = {"schema": _SCHEMAS[kind], "version": version, "settings": normalized}
    if local:
        result["selection"] = _selection_profile(value["selection"])
    return result


def _check_suffix(path, kind, *, append=False):
    target = Path(path)
    suffix = preset_suffix(kind)
    if append and not target.suffix:
        return target.with_suffix(suffix)
    if target.suffix.casefold() != suffix:
        raise ValueError(f"此配置需要使用 {suffix} 文件")
    return target


def save_video_preset(path, kind, state, *, selected=None, fps=None, info=None, nonmeteor_curve=None):
    """Save whitelisted parameters only, without project or source references."""
    from studio_qt.video_project import initial_live_composite, initial_live_video

    target = _check_suffix(path, kind, append=True)
    if target.is_symlink() or target.exists() and not target.is_file():
        raise ValueError("请选择普通配置文件作为保存位置")
    if kind.startswith("retime"):
        effective = {**initial_live_video(), **state}
        if kind == "retime_curve" and nonmeteor_curve is not None:
            settings = _local_parameters({"kind": "nonmeteor", "curve": nonmeteor_curve}, kind)
        else:
            settings = _common_selection(effective, selected, fps, info, kind)
        payload = {"schema": _SCHEMAS[kind], "version": _LOCAL_VERSION,
                   "settings": settings}
    else:
        from video_live_same_screen import ONSET_DENSITY_PRESETS, normalize_onset_density, onset_density_points

        effective = {**initial_live_composite(), **state.get("live", {})}
        # Some legacy projects persisted the actual curve but no preset name.
        points = normalize_onset_density(effective.get("density"))
        if points is None:
            effective["density_preset"] = "original"
        elif onset_density_points(points) != onset_density_points(ONSET_DENSITY_PRESETS.get(effective.get("density_preset"))):
            effective["density_preset"] = "custom"
        effective["density"] = points
        version = _DENSITY_POINTS_VERSION if _positioned_density(points) else _VERSION
        payload = {"schema": _SCHEMAS[kind], "version": version,
                   "settings": {name: effective[name] for name in _FIELDS[kind]}}
    contents = json.dumps(_validated(payload, kind), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temporary = None
    try:
        with NamedTemporaryFile("w", dir=target.parent, prefix=".preset-", suffix=".tmp",
                                encoding="utf-8", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(contents)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("配置包含重复字段")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("配置不接受 NaN 或无穷大")


def load_video_preset(path, kind):
    """Validate extension, schema and all fields before returning any changes."""
    path = _check_suffix(path, kind)
    with path.open("rb") as stream:
        contents = stream.read(_MAX_BYTES + 1)
    if len(contents) > _MAX_BYTES:
        raise ValueError("视频配置文件超出大小限制")
    try:
        value = json.loads(contents.decode("utf-8-sig"), object_pairs_hook=_unique_pairs,
                           parse_constant=_invalid_constant)
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as error:
        raise ValueError("无法读取视频配置文件") from error
    validated = _validated(value, kind)
    if kind.startswith("retime"):
        preset_interval_parameters(validated)
    return validated


def _preset_kind(loaded):
    schema = loaded.get("schema") if isinstance(loaded, dict) else None
    kind = next((key for key, value in _SCHEMAS.items() if value == schema), None)
    if kind is None:
        raise ValueError("未知的视频配置类型")
    return kind


def preset_interval_parameters(loaded):
    """Read applicable values, never interpreting an old file as a global edit."""
    kind = _preset_kind(loaded)
    if not kind.startswith("retime"):
        raise ValueError("同屏配置不能用于变速区间")
    validated = _validated(loaded, kind)
    settings = validated["settings"]
    if validated["version"] == _LOCAL_VERSION:
        return settings
    if kind == "retime_curve":
        return {"kind": "nonmeteor", "transition_seconds": settings["transition"] / 10,
                "transition_curve": settings["transition_curve"], "curve": None}
    selected = validated.get("selection")
    if not selected:
        raise ValueError("旧配置未保存所选区间参数，请从所选区间重新导出配置")
    if selected["kind"] == "meteor":
        return {**selected, "buffer_before": settings["buffer_seconds"], "buffer_after": settings["buffer_seconds"]}
    if selected["kind"] == "nonmeteor":
        return {**selected, "transition_seconds": settings["transition"] / 10,
                "transition_curve": settings["transition_curve"], "curve": None}
    return selected


def preset_state_updates(loaded, state):
    """Apply portable global values, leaving candidate and source choices intact."""
    kind = _preset_kind(loaded)
    values = _validated(loaded, kind)["settings"]
    if kind.startswith("live_same"):
        return {"live": {**deepcopy(state.get("live", {})), **values}}
    return {}
