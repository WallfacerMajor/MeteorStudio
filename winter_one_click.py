"""Headless R10 workflow used by the 快速出图 workspace and command line."""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from experiments.winter_milky_way import engine, math_starless, starnet_cli, winter_workflow
from experiments.winter_milky_way.winter_cli import UI_SLIDERS, _apply_slider_values, _read_settings
from meteor_raw_io import RAW_SUFFIXES as _CAMERA_RAW
from output_paths import validate_output_parent
from software_registry import software_program_path
from white_balance import render_view


DEVELOPED_SUFFIXES = frozenset({".tif", ".tiff", ".png", ".jpg", ".jpeg"})
RAW_SUFFIXES = frozenset(_CAMERA_RAW)
DEFAULT_TRANSITION = 100
DEFAULT_GROUND_DENOISE = 80
DEFAULT_STYLE = "natural"
LINEAR_STYLE = "winter-linear"
STACK_PROJECT = "winter-stack.json"
LINEAR_PREVIEW_SIDE = 1600
LINEAR_ADJUSTMENTS = {
    "lp_reblend": (25, "自然光害保留"),
    "nebula_strength": (65, "银河与星云增强"),
    "star_reduction": (45, "缩星强度"),
}
PRESET_LABELS = {"natural": "自然", "clear": "清透暗夜", "winter": "冬季银河", "depth": "立体",
                 "nebula": "星云", "dynamic": "高动态", "winter-v4": "冬季银河 V4",
                 LINEAR_STYLE: "冬季星空 · 线性堆栈"}
_ENGINE_LABELS = {"depth": "立体", "nebula": "星云", "dynamic": "高动态"}
PRESETS = {key: dict(engine.PRESETS[label], sky_balance=balance)
           for (key, label), balance in zip(_ENGINE_LABELS.items(), (38, 40, 42))}
# 色相/饱和度 50 即传感器实测比例：默认“自然”不旋转色相、不增减饱和度。
PRESETS["natural"] = dict(strength=70, galaxy=58, galaxy_transition=50, galaxy_broad=50,
                          galaxy_detail=50, emission=35, emission_reach=35,
                          emission_hue=50, emission_saturation=50, emission_transition=50, stars=50,
                          sky_balance=32, glow=14)
# 流星优先：压低银河中频对比与弱星杂乱度，给暗流星和绿色余迹留出反差。
PRESETS["clear"] = dict(strength=60, galaxy=46, galaxy_transition=62, galaxy_broad=56,
                        galaxy_detail=34, emission=24, emission_reach=24, emission_hue=50,
                        emission_saturation=48, emission_transition=60, stars=32, sky_balance=42, glow=0)
PRESETS["winter"] = dict(strength=100, galaxy=92, galaxy_transition=38,
                         galaxy_broad=57, galaxy_detail=62, galaxy_saturation=28,
                         emission=100, emission_reach=100, emission_hue=50,
                         emission_saturation=56, emission_transition=31,
                         emission_red_excess=True, stars=0, sky_balance=36,
                         sky_exposure=100, protect_sky_shadows=True, glow=0)
PRESETS["winter-v4"] = PRESETS["winter"]
PRESETS = {key: {"sky_exposure": 80, "processing_version": 2, **values}
           for key, values in PRESETS.items()}
PRESETS[LINEAR_STYLE] = {key: default for key, (default, _) in LINEAR_ADJUSTMENTS.items()}
for _style in ("natural", "winter", "winter-v4"):
    PRESETS[_style].update(lp_gradient={"enabled": True, "auto": True}, ground_blend=55)


class WinterCancelled(RuntimeError):
    pass


class _EventToken:
    def __init__(self, event):
        self.event = event

    @property
    def cancelled(self):
        return self.event.is_set()

    def raise_if_cancelled(self):
        if self.cancelled:
            raise WinterCancelled("快速出图已取消")


def _token(value):
    if value is None or hasattr(value, "raise_if_cancelled"):
        return value
    return _EventToken(value)


def _check(token):
    if token is not None:
        token.raise_if_cancelled()


def _report(progress, message, fraction):
    if progress is not None:
        progress(message, fraction)


def _progress(progress, start, end):
    if progress is None:
        return None
    previous = start

    def report(percent, message):
        nonlocal previous
        previous = max(previous, start + (end - start) * min(100, max(0, percent)) / 100)
        progress(message, previous)

    return report


def _signature(path):
    stat = path.stat()
    if not path.is_file():
        raise ValueError(f"请选择照片文件：{path}")
    return str(path), stat.st_size, stat.st_mtime_ns


def _percent(value, label):
    amount = float(value)
    if not math.isfinite(amount) or not 0 <= amount <= 100:
        raise ValueError(f"{label}须在 0–100 之间")
    return amount


def preset_settings(name=DEFAULT_STYLE) -> dict:
    key = next((key for key, label in PRESET_LABELS.items() if name == label), name)
    if key not in PRESETS:
        raise ValueError(f"无法识别照片预设：{name}")
    values = PRESETS[key]
    if key == LINEAR_STYLE:
        return dict(values)
    return deepcopy(engine.validate(dict(values, glow_enabled=values["glow"] > 0)))


def linear_settings(values=None):
    """Validate the three linear-stack adjustments in their displayed units."""
    values = values or {}
    return {key: _percent(values.get(key, default), label)
            for key, (default, label) in LINEAR_ADJUSTMENTS.items()}


def load_linear_settings(path):
    document = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict):
        raise ValueError("参数文件须为 JSON 对象。")
    values = document.get("settings", document)
    if not isinstance(values, dict) or not values or values.keys() - LINEAR_ADJUSTMENTS.keys():
        raise ValueError("文件须包含冬季线性堆栈的调整参数。")
    return linear_settings(values)


def load_settings(path, source=None, *, global_only_on_mismatch=True) -> dict:
    """Read R10 parameters. Local edits can be rebound only to the matching image."""
    return _read_settings(path, source, global_only_on_mismatch=global_only_on_mismatch)


def render_settings(settings=None, overrides=None) -> dict:
    """Apply slider overrides in displayed units (width as a short-side percent)."""
    data = preset_settings() if settings is None else dict(settings)
    sliders = []
    for key, value in (overrides or {}).items():
        if key in UI_SLIDERS:
            sliders.append(f"{key}={value}")
        elif key in {"scope", "glow_enabled", "emission_target", "emission_target_mix",
                     "processing_version"}:
            data[key] = value
        elif key == "lp_gradient":
            data[key] = {**data.get(key, {}), **value}
        else:
            raise ValueError(f"无法识别照片参数：{key}")
    return _apply_slider_values(data, sliders)


def check_starnet(executable=None):
    info = starnet_cli.read_local_license(executable)
    return info, starnet_cli.has_consent(info)


def approve_starnet(license_info):
    """Record consent after the photographer has explicitly accepted the displayed license."""
    return starnet_cli.record_consent(license_info)


def stack_project_path(path):
    project = Path(path).expanduser().resolve()
    return project / STACK_PROJECT if project.is_dir() else project


def linear_output_parent(path, sources):
    root = validate_output_parent(str(path), sources)
    if any(root.is_relative_to(Path(source).resolve().parent) for source in sources):
        raise ValueError("请选择线性堆栈及原片目录以外的输出或缓存位置。")
    return root


def stack_preview_path(project):
    """Find the optional developed preview, without opening any cited RAW."""
    project = stack_project_path(project)
    document = json.loads(project.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or document.get("kind") != "winter_siril_stack":
        raise ValueError("请选择 Siril 冬季堆栈项目（winter-stack.json）。")
    name = document.get("base_image")
    if isinstance(name, str) and Path(name).name == name:
        preview = project.with_name(name)
        if preview.is_file() and preview.suffix.lower() in DEVELOPED_SUFFIXES:
            return preview
    return None


def load_linear_recipe(filename, project):
    path = Path(filename).expanduser().resolve()
    recipe = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(recipe, dict):
        raise ValueError("线性处理参数须为 JSON 对象。")
    regions = {key: recipe.get(key, []) for key in ("background_exclusions", "emission_regions")}
    for key, rows in regions.items():
        if (not isinstance(rows, list) or any(
                not isinstance(row, list) or len(row) != 4 or
                any(not isinstance(number, (int, float)) or not math.isfinite(number) for number in row) or
                min(row[2:]) <= 0 for row in rows)):
            raise ValueError(f"处理参数中的画面区域无效：{key}")
    if any(regions.values()):
        if project is None:
            raise ValueError("请先打开这份旧配方对应的 Siril 冬季堆栈。")
        document = json.loads(project.read_text(encoding="utf-8-sig"))
        if (recipe.get("stack_project_name") != project.parent.name
                or recipe.get("source_shape") != document["source_shape"]
                or recipe.get("crop_xywh") != document["crop_xywh"]):
            raise ValueError("旧配方所记录的堆栈与当前堆栈不匹配。")
    model = recipe.get("lens_model")
    profile = recipe.get("lcp_path")
    if (model is not None and not isinstance(model, str)) or (
            profile is not None and not isinstance(profile, str)):
        raise ValueError("处理参数中的镜头型号或镜头配置路径无效。")
    return {"lens_model": model or None, "lcp_path": (path.parent / profile).resolve() if profile else None,
            **regions}


@dataclass(frozen=True)
class PreparedWinter:
    image: winter_workflow.PreparedImage
    inputs: tuple[Path, ...]
    ground_mask: np.ndarray | None
    warnings: tuple[str, ...]
    transition: float | None = None
    ground_denoise: float | None = None
    reference_index: int | None = None
    method: str = "pair"            # pair | starnet | math — how the starless layer was made
    notes: tuple[str, ...] = ()     # informational only; never blocks export
    ground_mask_source: Path | None = None

    @property
    def source(self) -> Path:
        return self.image.source

    @property
    def starless(self) -> Path:
        return self.image.starless_source


@dataclass(frozen=True)
class WinterResult:
    folder: Path
    image: Path
    parameters: Path
    photoshop: Path | None
    warnings: tuple[str, ...]
    sky_exposure: dict | None
    gradient_endpoints: tuple | None = None


class WinterSession:
    """Reuse Siril preparation and one image's R10 model across a series of adjustments."""

    def __init__(self):
        self._siril = None
        self._ground = None
        self._prepared = None
        self._quick = None
        self._linear_stack = None
        self._linear_preview_source = None

    def prepare_linear(self, sources=(), *, project=None, work_root, lcp=None, lens=None, recipe=None,
                       siril=None, starnet=None, reference_index=None, token=None, progress=None):
        from experiments.winter_milky_way import linear_winter, stack_sequence

        token = _token(token)
        _check(token)
        project = stack_project_path(project) if project is not None else None
        paths = tuple(Path(value).expanduser().resolve() for value in sources) if project is None else ()
        root = linear_output_parent(work_root, (project,) if project else paths)
        _, info = self._resolve_method("starnet", starnet)
        if project is None:
            executable = software_program_path("siril", siril).absolute() if siril else stack_sequence.find_siril()
            key = (tuple(sorted(_signature(path) for path in paths)), reference_index,
                   _signature(executable), root)
            if self._linear_stack is None or self._linear_stack[0] != key or not self._linear_stack[1].is_file():
                _report(progress, "正在叠加线性 RAW", .01)
                base = stack_sequence.run(paths, root / "siril", reference_index=reference_index,
                                          siril=executable, quiet=True, require_sky=True, compact=True,
                                          preserve_frame=False, keep_linear=True, token=token,
                                          progress=_progress(progress, .01, .45))
                self._linear_stack = key, base.with_name(STACK_PROJECT)
            project = self._linear_stack[1]
            start = .45
        else:
            start = 0.
        inputs = linear_winter.load_project(project)
        recipe_values = load_linear_recipe(recipe, project) if recipe else {}
        _report(progress, "正在准备线性堆栈", start)
        prepared = linear_winter.prepare_linear_winter(
            inputs, root / "linear", lcp_path=lcp or recipe_values.get("lcp_path"),
            lens_model=lens or recipe_values.get("lens_model"), starnet_path=info.executable,
            background_exclusions=(), emission_regions=(),
            report=lambda message: _report(progress, message, None),
            cancel=lambda: bool(token is not None and token.cancelled))
        _check(token)
        _report(progress, "已完成自然天空、银河星云和星点分离", 1.)
        return prepared

    def preview_linear(self, prepared, lp_reblend=25, *, nebula_strength=65, star_reduction=45,
                       original=None, max_side=LINEAR_PREVIEW_SIDE):
        from experiments.winter_milky_way import linear_winter
        import cv2

        height, width = prepared.shape
        scale = min(1., max_side / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        changed = linear_winter.render_preview(
            prepared, lp_reblend, nebula_strength=nebula_strength,
            star_reduction=star_reduction, max_width=size[0])
        source = Path(original) if original else prepared.source
        key = (_signature(source), size)
        if self._linear_preview_source is None or self._linear_preview_source[0] != key:
            try:
                rgb = tifffile.memmap(source)
            except (OSError, ValueError):
                from white_balance import read_source
                rgb = read_source(source)
            preview = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            if preview.dtype == np.uint16:
                preview = np.uint8((preview.astype(np.uint32) + 128) // 257)
            self._linear_preview_source = key, preview
        return changed, self._linear_preview_source[1]

    @staticmethod
    def preview_linear_detail(prepared, roi, **values):
        from experiments.winter_milky_way import linear_winter

        return linear_winter.render_preview(prepared, **values, roi=roi)

    @staticmethod
    def preview_saved_linear_detail(output, roi):
        x, y, width, height = roi
        pixels = tifffile.memmap(output)[y:y + height, x:x + width]
        return ((pixels.astype(np.uint32) + 128) // 257).astype(np.uint8)

    def export_linear(self, prepared, output_root, lp_reblend=25, *, nebula_strength=65, star_reduction=45,
                      project=None, token=None, progress=None):
        from experiments.winter_milky_way import linear_winter

        token = _token(token)
        _check(token)
        source_project = stack_project_path(project) if project else prepared.inputs.settings
        root = linear_output_parent(output_root, (source_project,))
        root.mkdir(parents=True, exist_ok=True)
        values = linear_settings(dict(lp_reblend=lp_reblend, nebula_strength=nebula_strength,
                                      star_reduction=star_reduction))
        folder = root / datetime.now().strftime("快速出图_%Y%m%d_%H%M%S_%f")
        record = {"processing": LINEAR_STYLE, "source": str(prepared.source),
                  "stack_project": str(source_project) if source_project else None,
                  "settings": values, "linear": prepared.diagnostics,
                  "sky_exposure": None}
        _report(progress, "正在生成全分辨率 16 位成片", 0.)
        with TemporaryDirectory(prefix=".winter-export-", dir=root) as staging:
            intermediate = Path(staging) / "export"
            intermediate.mkdir()
            linear_winter.export_linear_winter(
                prepared, intermediate / "result.tif", **values,
                report=lambda message: _report(progress, message, None),
                cancel=lambda: bool(token is not None and token.cancelled))
            parameters = intermediate / "winter_milky_way.json"
            parameters.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            _check(token)
            intermediate.rename(folder)
        _report(progress, "快速出图完成", 1.)
        return WinterResult(folder, folder / "result.tif", folder / parameters.name, None, (), None)

    def prepare(self, sources, *, work_root, starless=None, transition=DEFAULT_TRANSITION,
                ground_denoise=DEFAULT_GROUND_DENOISE, reference_index=None,
                siril=None, starnet=None, token=None, progress=None,
                starless_method="auto", ground_mask=None) -> PreparedWinter:
        """``starless_method``: ``auto`` = StarNet2 when installed and licensed, otherwise the
        built-in mathematical separation; ``math`` = always built-in (fast, for live preview);
        ``starnet`` = StarNet2 only (raises when unavailable)."""
        if starless_method not in ("auto", "math", "starnet"):
            raise ValueError("去星方式须为 auto、math 或 starnet")
        token = _token(token)
        _check(token)
        if isinstance(sources, (str, Path)):
            sources = [sources]
        paths = tuple(Path(path).expanduser().resolve() for path in sources)
        signatures = tuple(_signature(path) for path in paths)
        is_raw = bool(paths) and all(path.suffix.lower() in RAW_SUFFIXES for path in paths)
        if is_raw and len(set(paths)) != len(paths):
            raise ValueError("请选择不同的 RAW 照片")
        if is_raw and len(paths) == 2:
            raise ValueError("请选择一张 RAW，或同机位连续拍摄的至少三张 RAW")
        stacked = is_raw and len(paths) >= 3
        if not is_raw and not (len(paths) == 1 and paths[0].suffix.lower() in DEVELOPED_SUFFIXES):
            raise ValueError("请选择一张照片（RAW 或已显影的 TIFF/JPG/PNG），或一组同机位 RAW")
        selected_pair = Path(starless).expanduser().resolve() if starless is not None else None
        if selected_pair is not None and is_raw:
            raise ValueError("新显影或叠加的 RAW 底图需要重新去星。已有去星 TIFF 可与生成它的显影底图配对使用。")
        if selected_pair is not None and selected_pair.samefile(paths[0]):
            raise ValueError("请选择与底图配对的独立去星 TIFF")
        root = Path(work_root).expanduser().resolve()
        source = paths[0]
        method, info = ("pair", None) if selected_pair is not None else self._resolve_method(starless_method, starnet)
        if stacked:
            transition = _percent(transition, "枝缝过渡")
            ground_denoise = _percent(ground_denoise, "地景降噪")
            source = self._prepare_raw(paths, signatures, root, transition, ground_denoise,
                                       reference_index, siril, token, progress)
        elif is_raw:
            source = self._develop_single_raw(paths[0], signatures[0], root, token, progress)
        _check(token)
        pair_identity = (_signature(selected_pair) if method == "pair" else
                         (_signature(info.executable), info.sha256, root) if method == "starnet" else
                         ("math", math_starless.VERSION, root))
        mask_path = Path(ground_mask).expanduser().resolve() if ground_mask is not None else None
        mask_identity = _signature(mask_path) if mask_path is not None else None
        key = (_signature(source), pair_identity, mask_identity)
        if self._prepared is not None and self._prepared[0] == key:
            prior = self._prepared[1]
            if prior.starless.is_file():
                _report(progress, "复用底图和增强分析", 1)
                return prior
        self._prepared = None
        pair = selected_pair
        if method == "starnet":
            _report(progress, "准备 StarNet2 去星底图", .67 if stacked else .03)
            pair = starnet_cli.run(source, executable=info.executable, cache_root=root / "starnet2-cache",
                                   token=token, progress=_progress(progress, .68 if stacked else .04, .89))
        elif method == "math":
            _report(progress, "内置数学去星", .67 if stacked else .03)
            pair = math_starless.run(source, cache_root=root / "math-starless-cache", token=token,
                                     progress=_progress(progress, .68 if stacked else .04, .89))
        _check(token)
        _report(progress, "分析银河、星云和星点", .9)
        mask = tifffile.imread(mask_path) if mask_path is not None else None
        if mask is not None:
            mask.flags.writeable = False
        image = winter_workflow.open_developed(source, starless_source=pair, token=token, ground_mask=mask)
        ground = image.ground_project
        _check(token)
        warnings = () if image.model.sky_available else ("自动范围找不到天空。可手动选择整图增强。",)
        prepared = PreparedWinter(image, paths, image.model.ground_mask, warnings,
                                  100 * ground.transition_strength if ground else None,
                                  100 * ground.ground_denoise_strength if ground else None,
                                  ground.reference_index if ground else None,
                                  method, ("使用内置数学去星；未调用 StarNet2",) if method == "math" else (),
                                  mask_path)
        self._prepared = (key, prepared)
        _report(progress, "增强分析已就绪", 1)
        return prepared

    @staticmethod
    def _resolve_method(mode, starnet):
        """Pick the starless engine without ever prompting: StarNet2 only when installed *and* licensed."""
        if mode == "math":
            return "math", None
        try:
            info, accepted = check_starnet(starnet)
        except (OSError, RuntimeError, ValueError):
            if mode == "starnet":
                raise
            return "math", None
        if accepted:
            return "starnet", info
        if mode == "starnet":
            raise PermissionError("请先阅读并明确同意本机 StarNet2 许可，或选择已配对的去星 TIFF。")
        return "math", None

    def _develop_single_raw(self, path, signature, root, token, progress):
        """Develop one RAW with the adaptive linear pipeline into a cached sRGB RGB16 TIFF."""
        import hashlib

        from PIL import ImageCms
        import tifffile

        from experiments.winter_milky_way import prepare_sample

        digest = hashlib.sha1(repr((signature, prepare_sample.DEVELOP_VERSION)).encode()).hexdigest()[:16]
        target = root / "single-raw" / f"{path.stem[:48]}_{digest}.tif"
        if target.is_file():
            return target
        _report(progress, "显影单张 RAW", .01)
        linear = prepare_sample.raw_linear(path, False)
        _check(token)
        params = prepare_sample.auto_params(linear, lambda: _check(token))
        image = np.empty(linear.shape, np.uint16)
        for top in range(0, len(linear), 256):
            _check(token)
            image[top:top+256], _ = prepare_sample.develop(linear[top:top+256], params)
        del linear
        target.parent.mkdir(parents=True, exist_ok=True)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        partial = target.with_suffix(".partial.tif")
        tifffile.imwrite(partial, image, photometric="rgb", iccprofile=profile)
        partial.replace(target)
        target.with_suffix(".json").write_text(json.dumps(
            {"source": str(path), "develop": params.tolist(), "version": prepare_sample.DEVELOP_VERSION},
            ensure_ascii=False, indent=2), encoding="utf-8")
        return target

    def _prepare_raw(self, paths, signatures, root, transition, denoise, reference, siril, token, progress):
        from experiments.winter_milky_way import stack_sequence

        executable = software_program_path("siril", siril).absolute() if siril else stack_sequence.find_siril()
        key = (tuple(sorted(signatures)), reference, _signature(executable), root)
        if self._siril is None or self._siril[0] != key or not self._siril[1].is_file():
            self._prepared = None
            self._ground = None
            _report(progress, "Siril 准备叠加 RAW", .01)
            base = stack_sequence.run(paths, root / "siril", reference_index=reference, siril=executable,
                                      quiet=True, require_sky=True, compact=True, preserve_frame=True,
                                      token=token, progress=_progress(progress, .01, .52))
            self._siril = (key, base)
        else:
            base = self._siril[1]
            _report(progress, "复用 Siril 叠加天空", .52)
        if not transition and not denoise:
            return base
        key = (base, transition, denoise)
        if self._ground is not None and self._ground[0] == key and self._ground[1].is_file():
            return self._ground[1]
        self._prepared = None
        data = json.loads((base.parent / "winter-stack.json").read_text(encoding="utf-8"))
        result = stack_sequence.recompose(base.parent, base.parent / data["default_ground_mask"],
                                          transition_strength=transition / 100, ground_denoise_strength=denoise / 100,
                                          token=token, progress=_progress(progress, .52, .67))
        self._ground = (key, result)
        return result

    def preview_quick(self, source, *, starless=None, ground_mask=None, settings=None, max_side=1600, token=None,
                      report_exposure=None, report_gradient=None):
        """Instant live preview before export: analyzes one photo in-memory (no StarNet2/Siril)."""
        token = _token(token)
        _check(token)
        path = Path(source).expanduser().resolve()
        pair = Path(starless).expanduser().resolve() if starless else None
        mask_path = Path(ground_mask).expanduser().resolve() if ground_mask else None
        if mask_path is not None and path.suffix.lower() in RAW_SUFFIXES:
            raise ValueError("请将地景保护图配对到同尺寸的已显影照片")
        key = (_signature(path), _signature(pair) if pair else None,
               _signature(mask_path) if mask_path else None)
        if self._quick is not None and self._quick[0] == key:
            prepared = self._quick[1]
        else:
            if path.suffix.lower() in RAW_SUFFIXES:
                from experiments.winter_milky_way import prepare_sample
                from white_balance import make_pyramid

                linear = prepare_sample.raw_linear(path, half=True)
                _check(token)
                params = prepare_sample.auto_params(linear, lambda: _check(token))
                pixels, _ = prepare_sample.develop(linear, params)
                model = engine.analyze(pixels, token=token, preview_starless=True)
                levels = make_pyramid(pixels, token or winter_workflow._NoCancellation())
                image = winter_workflow.PreparedImage(path, levels, model, None)
            else:
                mask = tifffile.imread(mask_path) if mask_path else None
                if mask is not None:
                    mask.flags.writeable = False
                image = winter_workflow.open_developed(path, starless_source=pair, token=token,
                                                      preview_starless=pair is None, ground_mask=mask)
            warnings = () if image.model.sky_available else ("自动范围找不到天空。可手动选择整图增强。",)
            prepared = PreparedWinter(image, (path,), image.model.ground_mask, warnings, method="quick",
                                      ground_mask_source=mask_path)
            self._quick = (key, prepared)
        changed = self.preview(prepared, settings, max_side=max_side, token=token)
        original = self.preview(prepared, None, original=True, max_side=max_side, token=token)
        if report_exposure is not None:
            report_exposure(engine.sky_exposure_report(prepared.image.model, self._settings(prepared, settings)))
        if report_gradient is not None:
            report_gradient(prepared.image.model.lp_endpoints)
        height, width = prepared.image.model.shape
        return changed, original, width, height

    def preview(self, prepared, settings=None, *, original=False, max_side=1600, token=None) -> np.ndarray:
        token = _token(token)
        _check(token)
        data = self._settings(prepared, settings)
        height, width = prepared.image.model.shape
        if max_side < 1:
            raise ValueError("预览长边必须大于零")
        scale = min(1., max_side / max(height, width))
        size = (max(1, math.ceil(width * scale)), max(1, math.ceil(height * scale)))
        def process(pixels, x, y, zoom):
            return engine.apply(pixels, prepared.image.model, data, origin=(x, y), step=1 / zoom,
                                ground_mask=prepared.ground_mask)

        result, _, _ = render_view(prepared.image.levels, {}, scale, (width / 2, height / 2),
                                   size, original=original, processor=process)
        _check(token)
        return result

    @staticmethod
    def _settings(prepared, settings):
        data = preset_settings() if settings is None else engine.validate(settings)
        height, width = prepared.image.model.shape
        for mask in data["masks"]:
            if tuple(mask["geometry"]["size"]) != (width, height):
                raise ValueError(f"局部蒙版 {mask['name']} 尺寸与当前照片不符")
        return data

    def export(self, prepared, output_root, settings=None, *, photoshop=False, exact_directory=False,
               token=None, progress=None) -> WinterResult:
        token = _token(token)
        _check(token)
        data = self._settings(prepared, settings)
        if prepared.warnings and data["scope"] == "auto" and data["strength"] > 0:
            raise ValueError(prepared.warnings[0])
        destination = Path(output_root).expanduser().resolve()
        if exact_directory and destination.exists():
            raise FileExistsError(f"请选择尚未存在的完整输出目录：{destination}")
        root = destination.parent if exact_directory else destination
        root.mkdir(parents=True, exist_ok=True)
        export = winter_workflow.export_enhanced
        if photoshop:
            from experiments.winter_milky_way.winter_ps import export_photoshop
            export = export_photoshop
        _report(progress, "生成 16 位成片", 0)
        with TemporaryDirectory(prefix=".winter-export-", dir=root) as staging:
            intermediate = export(prepared.image, staging, data, token=token,
                                  progress=_progress(progress, 0, .98), ground_mask=prepared.ground_mask)
            parameters = intermediate / "winter_milky_way.json"
            record = json.loads(parameters.read_text(encoding="utf-8"))
            record["detected_lp_endpoints"] = prepared.image.model.lp_endpoints
            record["settings"]["lp_gradient"] = engine.resolve_lp_gradient(prepared.image.model, data["lp_gradient"])
            record["quick_develop"] = {"inputs": [str(path) for path in prepared.inputs],
                                       "starless": str(prepared.starless), "starless_method": prepared.method,
                                       "ground_mask": str(prepared.ground_mask_source) if prepared.ground_mask_source else None,
                                       "transition": prepared.transition,
                                       "ground_denoise": prepared.ground_denoise,
                                       "reference_index_1based": prepared.reference_index}
            parameters.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
            document = None
            if photoshop:
                manifest = json.loads((intermediate / "photoshop_layers.json").read_text(encoding="utf-8"))
                document = manifest["document"]
            _check(token)
            folder = destination if exact_directory else root / intermediate.name.replace("冬季银河_", "快速出图_", 1)
            if folder.exists():
                raise FileExistsError(folder)
            intermediate.rename(folder)
        _report(progress, "快速出图完成", 1)
        warnings = prepared.warnings if data["scope"] == "auto" else ()
        return WinterResult(folder, folder / "result.tif", folder / parameters.name,
                            folder / document if document else None, warnings, record["sky_exposure"],
                            prepared.image.model.lp_endpoints)


def add_arguments(parser):
    parser.add_argument("sources", nargs="*", type=Path, metavar="素材",
                        help="单张照片、同机位 RAW 序列或 winter-stack.json")
    parser.add_argument("--stack-project", type=Path, help="使用已有 Siril 冬季线性堆栈")
    parser.add_argument("--lcp", type=Path, help="为线性堆栈选择 Adobe 镜头校正文件")
    parser.add_argument("--lens", help="为缺少镜头信息的线性堆栈指定镜头型号")
    parser.add_argument("--recipe", type=Path, help="载入线性堆栈的镜头配置")
    for key, (default, label) in LINEAR_ADJUSTMENTS.items():
        parser.add_argument("--" + key.replace("_", "-"), type=float,
                            help=f"线性堆栈{label}，0–100（默认 {default}）")
    parser.add_argument("--output", required=True, type=Path, help="成片输出根目录")
    parser.add_argument("--work", type=Path, help="可长期保留的叠加和去星缓存，默认为输出根目录的 .winter-work")
    parser.add_argument("--starless", type=Path, help="与已显影底图配对的 sRGB RGB16 去星 TIFF")
    parser.add_argument("--ground-mask", type=Path, help="与底图同尺寸的地景保护 TIFF，白色冻结")
    parser.add_argument("--starless-method", choices=("auto", "math", "starnet"), default="auto",
                        help="自动去星方式：auto 优先 StarNet2 否则内置数学去星；math 仅用内置纯数学；starnet 强制 StarNet2")
    parser.add_argument("--starnet", type=Path, help="本机 StarNet2 命令行路径")
    parser.add_argument("--siril", type=Path, help="本机 Siril 命令行路径")
    parser.add_argument("--reference", type=int, help="按拍摄时间排序的参考帧序号，从 1 开始")
    parser.add_argument("--transition", type=float, default=DEFAULT_TRANSITION, help="枝缝过渡，0–100")
    parser.add_argument("--ground-denoise", type=float, default=DEFAULT_GROUND_DENOISE, help="地景降噪，0–100")
    parser.add_argument("--preset", choices=tuple(PRESETS), default=DEFAULT_STYLE, help="快速出图预设（默认自然）")
    parser.add_argument("--settings", type=Path, help="载入现有快速出图参数 JSON")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="修改数值滑块，可重复")
    parser.add_argument("--scope", choices=("auto", "full"), help="增强范围，自动识别天空或整图")
    parser.add_argument("--photoshop", action="store_true", help="另存 Photoshop 可编辑分层和蒙版")


def run_cli(args):
    def progress(message, fraction):
        print(message if fraction is None else f"{fraction:.0%} {message}", file=sys.stderr, flush=True)

    try:
        sources = args.sources
        project = args.stack_project
        if project is None and len(sources) == 1 and (
                sources[0].suffix.lower() == ".json" or sources[0].is_dir()):
            project, sources = sources[0], []
        if project is not None and sources:
            raise ValueError("请分别处理已有堆栈和新选 RAW 序列。")
        if project is None and not sources:
            raise ValueError("请选择照片、同机位 RAW 序列或 winter-stack.json。")
        linear = project is not None or args.preset == LINEAR_STYLE
        assignments = [*args.set, *(f"{key}={getattr(args, key)}" for key in LINEAR_ADJUSTMENTS
                                    if getattr(args, key) is not None)]
        session = WinterSession()
        if linear:
            if args.starless or args.ground_mask or args.starless_method == "math" or args.photoshop or args.scope:
                raise ValueError("线性堆栈使用项目地景、StarNet2 和全尺寸 TIFF 输出。")
            values = load_linear_settings(args.settings) if args.settings else {}
            for assignment in assignments:
                key, separator, raw = assignment.partition("=")
                if not separator or key not in LINEAR_ADJUSTMENTS:
                    raise ValueError(f"线性堆栈参数须为 KEY=VALUE，可用参数为 {'、'.join(LINEAR_ADJUSTMENTS)}。")
                values[key] = _percent(raw, LINEAR_ADJUSTMENTS[key][1])
            settings = linear_settings(values)
            if project:
                project = stack_project_path(project)
            linear_output_parent(args.output, (project,) if project else sources)
            prepared = session.prepare_linear(sources, project=project,
                                              work_root=args.work or args.output / ".winter-work",
                                              lcp=args.lcp, lens=args.lens, recipe=args.recipe,
                                              starnet=args.starnet, siril=args.siril,
                                              reference_index=args.reference, progress=progress)
            result = session.export_linear(prepared, args.output, **settings, project=project, progress=progress)
        else:
            if args.lcp or args.lens or args.recipe or any(
                    value.partition("=")[0] in LINEAR_ADJUSTMENTS for value in assignments):
                raise ValueError("自然光害保留、银河与星云增强、缩星强度和镜头校正参数适用于冬季线性堆栈。")
            initial = load_settings(args.settings) if args.settings else preset_settings(args.preset)
            settings = _apply_slider_values(initial, assignments)
            prepared = session.prepare(sources, work_root=args.work or args.output / ".winter-work",
                                       starless=args.starless, starnet=args.starnet, siril=args.siril,
                                       reference_index=args.reference, transition=args.transition,
                                       ground_denoise=args.ground_denoise, progress=progress,
                                       starless_method=args.starless_method, ground_mask=args.ground_mask)
            if args.settings:
                bound = load_settings(args.settings, prepared.source)
                if bool(initial["masks"] or initial["points"]) and not (bound["masks"] or bound["points"]):
                    print("参数文件与当前底图不匹配，已载入整图参数。", file=sys.stderr)
                settings = _apply_slider_values(bound, assignments)
            if args.scope is not None:
                settings["scope"] = args.scope
            result = session.export(prepared, args.output, settings, photoshop=args.photoshop, progress=progress)
        print(json.dumps({"status": "complete", "folder": str(result.folder), "image": str(result.image),
                          "parameters": str(result.parameters), "photoshop": str(result.photoshop) if result.photoshop else None,
                          "warnings": result.warnings, "sky_exposure": result.sky_exposure}, ensure_ascii=False))
        return 0
    except KeyboardInterrupt:
        print(json.dumps({"status": "cancelled"}), file=sys.stderr)
        return 130
    except Exception as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="快速出图 · 冬季星空")
    add_arguments(parser)
    return run_cli(parser.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
