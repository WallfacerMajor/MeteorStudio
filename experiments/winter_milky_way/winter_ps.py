"""Photoshop handoff: RGB16 contribution layers and independent mask TIFFs."""
from __future__ import annotations

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from PIL import ImageCms

try:
    from .engine import (render_components, render_halo, galaxy_view, emission_view, local_mask_view,
                         effective_mask_view, ground_weight_view, _sample)
    from .winter_workflow import export_enhanced
    from .region_masks import validate_mask
    from .psd_write import Layer, write_document
except ImportError:
    from engine import (render_components, render_halo, galaxy_view, emission_view, local_mask_view,
                        effective_mask_view, ground_weight_view, _sample)
    from winter_workflow import export_enhanced
    from region_masks import validate_mask
    from psd_write import Layer, write_document


def _check(token):
    if token is not None:
        token.raise_if_cancelled()


def _safe(name):
    return "".join(c if c.isalnum() or c in " _-" else "_" for c in name)[:72]


def _signal_settings(settings, layer):
    """Supply an inspectable reference only for a fully disabled signal."""
    data = dict(settings)
    if data.get("strength", 75) == 0:
        data["strength"] = 75
    local_on = any(mask.get("enabled", True) and mask.get("layer") == layer and
                   float(mask.get("values", {}).get("strength", 0)) > 0
                   for mask in data.get("masks", []))
    if data.get(layer, 0) == 0 and not local_on:
        data[layer] = 70 if layer == "galaxy" else 45
    return data


def _selection_items(model, settings, ground_mask):
    galaxy_settings = _signal_settings(settings, "galaxy")
    emission_settings = _signal_settings(settings, "emission")
    items = [
        ("银河作用信号", lambda shape, y: galaxy_view(model, galaxy_settings, shape, origin=(0, y), depth=16, ground_mask=ground_mask)),
        ("发射星云作用信号", lambda shape, y: emission_view(model, emission_settings, shape, origin=(0, y), depth=16, ground_mask=ground_mask)),
    ]
    for mask in settings.get("masks", []):
        validate_mask(mask)
        if mask["geometry"]["size"] != [model.shape[1], model.shape[0]]:
            raise ValueError("局部蒙版尺寸与原图不符")
        name = f"{mask['layer']}_{mask['name']}_{mask['id'][:8]}"
        items.append((name + "_原始范围", lambda shape, y, m=mask: local_mask_view(m, shape, origin=(0, y), depth=16)))
        items.append((name + "_有效蒙版", lambda shape, y, m=mask: effective_mask_view(
            model, settings, m, shape, origin=(0, y), depth=16, ground_mask=ground_mask)))
    if ground_mask is not None:
        items.append(("地景保护", lambda shape, y: np.rint(np.clip(ground_weight_view(
            ground_mask, model, shape, origin=(0, y)), 0, 1) * 65535).astype(np.uint16)))
    elif model.sky_available:
        items.append(("地景参考_仅供选区", lambda shape, y: np.rint(np.clip(1 - _sample(
            model.sky, model, shape, (0, y), 1), 0, 1) * 65535).astype(np.uint16)))
    return items


def _write_selections(folder, model, settings, ground_mask, token, progress, resources=None):
    h, w = model.shape
    alphas, manifest = [], []
    items = _selection_items(model, settings, ground_mask)
    for index, (name, producer) in enumerate(items):
        _check(token)
        path = folder / f"{index:02d}_{_safe(name)}.tif"
        partial = path.with_name(path.name + ".partial")
        image = tifffile.memmap(partial, shape=(h, w), dtype=np.uint16, photometric="minisblack")
        try:
            for y in range(0, h, 256):
                _check(token)
                image[y:y + 256] = producer((min(256, h - y), w), y)
            image.flush()
            image._mmap.close()
            partial.replace(path)
        except BaseException:
            image._mmap.close()
            partial.unlink(missing_ok=True)
            raise
        alpha = tifffile.memmap(path)
        if resources is not None:
            resources.callback(alpha._mmap.close)
        alphas.append((name, alpha))
        manifest.append({"name": name, "file": path.name,
                         "reference_only": name == "地景参考_仅供选区"})
        if progress:
            progress(72 + 12 * (index + 1) / len(items), "写入作用范围…")
    return alphas, manifest


def _component_layers(source, result, model, settings, ground_mask, scratch, token, resources=None):
    """Build signed additive layers tile by tile; record only actual nonzero effects."""
    h, w = source.shape[:2]
    maps = {}
    discrepancies = {}
    preferred = ("光害柔衡", "光害渐变", "自动夜空曝光", "基础修正", "银河宽尺度", "银河细节",
                 "发射星云", "色彩修正", "亮星保护", "星点", "星晕")
    name_by_id = {}
    used_names = {}
    for region in settings.get("masks", []):
        if region.get("layer") != "emission":
            continue
        label = str(region.get("name") or "未命名目标").strip()
        used_names[label] = used_names.get(label, 0) + 1
        suffix = f" ({used_names[label]})" if used_names[label] > 1 else ""
        name_by_id[region["id"]] = f"发射星云 · {label}{suffix}"
    def display_name(name):
        if name == "发射星云:全局":
            return "发射星云 · 整体剩余"
        if name.startswith("发射星云:"):
            return name_by_id.get(name.split(":", 1)[1], name)
        return name
    def sort_key(item):
        name, sign = item[0]
        if name == "裁切与量化差额":
            return (2, 0, 0 if sign == "减" else 1)
        if name.startswith("发射星云:"):
            return (0, preferred.index("发射星云"), 0 if sign == "减" else 1)
        if name in preferred:
            return (0, preferred.index(name), 0 if sign == "减" else 1)
        return (1, name, 0 if sign == "减" else 1)

    def get_map(name, sign):
        key = (name, sign)
        if key not in maps:
            number = len(maps)
            rgb = np.memmap(Path(scratch) / f"layer_{number}.rgb", dtype=np.uint16, mode="w+", shape=(h, w, 3))
            if resources is not None:
                resources.callback(rgb._mmap.close)
            rgb[:] = 0
            mask = np.memmap(Path(scratch) / f"layer_{number}.mask", dtype=np.uint16, mode="w+", shape=(h, w))
            if resources is not None:
                resources.callback(mask._mmap.close)
            mask[:] = 0
            maps[key] = (rgb, mask)
        return maps[key]

    halo = render_halo(settings)
    for y in range(0, h, 128):
        _check(token)
        low, high = max(0, y - halo), min(h, y + 128 + halo)
        ground_chunk = ground_mask[low:high] if ground_mask is not None and np.shape(ground_mask) == model.shape else ground_mask
        components = render_components(source[low:high], model, settings, origin=(0, low), ground_mask=ground_chunk)
        a, b = y - low, min(y + 128, h) - low
        for name, entry in components.items():
            if name in ("base", "result", "量化余量"):
                continue
            delta = entry["delta"][a:b]
            evidence = np.asarray(entry["mask"][a:b], np.float32)
            # Engine deltas already contain the scope. Divide that scope out
            # before writing a real soft layer mask, so it is applied once.
            signed = np.rint(delta * 65535).astype(np.int32)
            for sign, part in (("减", np.maximum(-signed, 0)), ("加", np.maximum(signed, 0))):
                if np.any(part):
                    rgb, mask = get_map(name, sign)
                    support = np.any(part != 0, axis=2)
                    alpha = np.where(support, np.maximum(np.clip(evidence, 0, 1),
                                    np.max(part, axis=2) / 65535), 0)
                    alpha16 = np.where(support, np.maximum(1, np.rint(alpha * 65535)), 0).astype(np.uint16)
                    unmasked = np.rint(part / np.maximum(alpha16[..., None].astype(np.float32) / 65535, 1 / 65535))
                    pixels = np.clip(unmasked, 0, 65535).astype(np.uint16)
                    rgb[y:y + b - a] = pixels
                    mask[y:y + b - a] = alpha16
        cumulative = source[y:y + b - a].astype(np.int32)
        for (name, sign), (rgb, mask) in sorted(maps.items(), key=sort_key):
            if name == "裁切与量化差额":
                continue
            alpha = mask[y:y + b - a].astype(np.float32) / 65535
            effective = np.rint(rgb[y:y + b - a].astype(np.float32) * alpha[..., None]).astype(np.int32)
            cumulative = np.clip(cumulative + (-1 if sign == "减" else 1) * effective, 0, 65535)
        # Clipping at intermediate layer boundaries and rounding can differ
        # from the engine's single final quantization. Store only the measured
        # remainder; it is never a full-frame copy of the finished picture.
        remainder = result[y:y + b - a].astype(np.int32) - cumulative
        for sign, part in (("减", np.maximum(-remainder, 0)), ("加", np.maximum(remainder, 0))):
            if np.any(part):
                rgb, mask = get_map("裁切与量化差额", sign)
                rgb[y:y + b - a] = np.clip(part, 0, 65535).astype(np.uint16)
                mask[y:y + b - a] = np.where(np.any(part != 0, axis=2), 65535, 0).astype(np.uint16)
                discrepancies[sign] = discrepancies.get(sign, 0) + int(np.count_nonzero(part))
    layers = [Layer("未增强原图", source)]
    for (name, sign), (rgb, mask) in sorted(maps.items(), key=sort_key):
        layers.append(Layer(display_name(name) + " · " + sign, rgb,
                            b"fsub" if sign == "减" else b"lddg", mask))
    return layers, discrepancies


def write_psd(path, source, result, alpha_channels, *, token=None):
    """Preserve the existing low-level two-image interchange entry point."""
    return write_document(path, [Layer("未增强原图", source, visible=False),
                                 Layer("增强成片", result)], result, alpha_channels, token=token)


def export_photoshop(prepared, output_root, settings, *, token=None, progress=None, ground_mask=None) -> Path:
    folder = Path(export_enhanced(prepared, output_root, settings, token=token,
                                  progress=(lambda value, message="": progress(value * .7, message) if progress else None),
                                  ground_mask=ground_mask))
    with ExitStack() as resources:
        _export_layers(folder, prepared, settings, ground_mask, token, progress, resources)
    if progress:
        progress(100, "Photoshop 文件已完成")
    return folder


def _export_layers(folder, prepared, settings, ground_mask, token, progress, resources):
    _check(token)
    source = prepared.model.source_native
    h, w = source.shape[:2]
    result = tifffile.memmap(folder / "result.tif")
    resources.callback(result._mmap.close)
    if result.shape != source.shape:
        raise ValueError("成片与原图尺寸不一致")
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    source_path = folder / "未增强原图.tif"
    tifffile.imwrite(source_path, source, photometric="rgb", metadata=None,
                     extratags=[(34675, "B", len(profile), profile, False)])
    alphas, manifest = _write_selections(folder, prepared.model, settings, ground_mask, token, progress, resources)
    embedded_alphas = alphas[:53]
    for index, item in enumerate(manifest):
        item["embedded_alpha"] = index < len(embedded_alphas)
    with TemporaryDirectory(prefix="ps_layers_", dir=folder) as scratch, ExitStack() as maps:
        layers, discrepancy = _component_layers(source, result, prepared.model, settings,
                                                  ground_mask, scratch, token, maps)
        layers.append(Layer("增强成片参考（默认隐藏）", result, visible=False))
        estimated = h * w * 2 * (3 * (len(layers) + 1) + sum(x.mask is not None for x in layers) + len(embedded_alphas))
        psb = max(w, h) > 30000 or estimated + 4_000_000 > 2_000_000_000
        document = folder / ("冬季银河.psb" if psb else "冬季银河.psd")
        partial = document.with_name(document.name + ".partial")
        try:
            write_document(partial, layers, result, embedded_alphas, token=token, force_psb=psb)
            _check(token)
            partial.replace(document)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        layer_manifest = [{"name": x.name, "blend": x.blend.decode("ascii"),
                           "mask": x.mask is not None, "visible": x.visible} for x in layers]
    (folder / "photoshop_layers.json").write_text(json.dumps({
        "version": 2, "source": source_path.name, "result": "result.tif", "document": document.name,
        "layers_bottom_to_top": layer_manifest,
        "alpha_channels": manifest, "quantization_and_clipping_pixels": discrepancy,
        "embedded_alpha_count": len(embedded_alphas), "separate_tiff_count": len(manifest),
        "note": "RGB 增量在写入图层时按实际软蒙版解预乘，Photoshop 软图层蒙版只作用一次。只有完全关闭的整层信号选择提供中性参考强度，不改变成片。没有显式冻结地景而 SkySeg 有效时，地景参考只作选区、不参与重合成。引擎量化余量不重复导出；若图层量化或裁切留下差额，置顶差额层按实际重合成补足。超出 53 个 Alpha 的范围保留独立灰度 TIFF，embedded_alpha=false。",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
