"""Sparse, editable RGB16 Photoshop handoff for panorama meteor projects.

Every track is a small PSB layer at its original canvas coordinates.  Its
RGB pixels are unmasked signal and its independent 16-bit layer mask contains
the feather/support weight, so Photoshop applies the mask exactly once.
"""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import struct

import imagecodecs

import numpy as np
import tifffile

from panorama_composite import (_fresh_track, _prepare_track, _tiff_info,
                                load_project, projected_track_reader, read_base_roi)


def _u16(value):
    return struct.pack(">H", value)


def _u32(value):
    return struct.pack(">I", value)


def _u64(value):
    return struct.pack(">Q", value)


def _resource(number, data):
    return b"8BIM" + _u16(number) + b"\0\0" + _u32(len(data)) + data + (b"\0" if len(data) & 1 else b"")


def _layer_record(item):
    x0, y0, x1, y1 = item["box"]
    h, w = y1-y0, x1-x0
    name = item["name"]
    latin = name.encode("ascii", "replace")[:255]
    pascal = bytes((len(latin),)) + latin
    pascal += bytes((-len(pascal)) % 4)
    unicode_name = _u32(len(name.encode("utf-16-be")) // 2) + name.encode("utf-16-be")
    tag = b"8BIMluni" + _u32(len(unicode_name)) + unicode_name
    tag += bytes(len(unicode_name) & 1)
    mask_data = struct.pack(">iiiiBBH", y0, x0, y1, x1, 0, 0, 0)
    extra = _u32(len(mask_data)) + mask_data + _u32(0) + pascal + tag
    channel_length = _u64(2 + h*w*2)
    channels = b"".join(struct.pack(">h", channel) + channel_length for channel in (0, 1, 2, -2))
    return (struct.pack(">iiiiH", y0, x0, y1, x1, 4) + channels + b"8BIM" +
            (b"scrn" if item["blend_mode"] == "screen" else b"lddg") +
            bytes((255, 0, 0, 0)) + _u32(len(extra)) + extra)


def _write_plane(stream, pixels, channel=None):
    stream.write(_u16(0))  # Raw planar layer channel.
    for row in range(0, pixels.shape[0], 64):
        part = pixels[row:row+64] if channel is None else pixels[row:row+64, :, channel]
        stream.write(np.asarray(part, dtype=">u2").tobytes(order="C"))


def _merged_rows(items, height, width, channel):
    """PackBits-compress one composite channel, one full-width row at a time."""
    for row in range(0, height, 32):
        count = min(32, height-row)
        block = np.zeros((count, width), np.uint16)
        for item in items:
            x0, y0, x1, y1 = item["box"]
            sy0, sy1 = max(y0, row), min(y1, row+count)
            if sy0 >= sy1:
                continue
            signal = item["pixels"][sy0-y0:sy1-y0, :, channel].astype(np.float32)
            alpha = item["mask"][sy0-y0:sy1-y0].astype(np.float32) / 65535.0
            signal *= alpha
            target = block[sy0-row:sy1-row, x0:x1]
            if item["blend_mode"] == "screen":
                signal *= 1.0 - target.astype(np.float32)/65535.0
            target[:] = np.clip(target.astype(np.float32) + signal, 0, 65535).astype(np.uint16)
        for single in block:
            yield imagecodecs.packbits_encode(np.asarray(single, dtype=">u2").tobytes(order="C"))


def _write_psb(path, items, height, width, icc, check=lambda: None):
    records = b"".join(_layer_record(item) for item in items)
    raw_bytes = 2 + len(records) + sum(4 * (2 + (x1-x0)*(y1-y0)*2)
                                        for x in items for x0, y0, x1, y1 in (x["box"],))
    payload_bytes = raw_bytes + (raw_bytes & 1)
    tag_padding = (-payload_bytes) % 4
    resources = _resource(1039, icc) if icc else b""
    with Path(path).open("wb") as stream:
        stream.write(b"8BPS" + _u16(2) + bytes(6) + _u16(3) +
                     _u32(height) + _u32(width) + _u16(16) + _u16(3))
        stream.write(_u32(0) + _u32(len(resources)) + resources)
        stream.write(_u64(8 + 4 + 16 + payload_bytes + tag_padding))
        stream.write(_u64(0) + _u32(0))
        stream.write(b"8BIMLr16" + _u64(payload_bytes) + struct.pack(">h", len(items)) + records)
        for item in items:
            check()
            for channel in range(3):
                _write_plane(stream, item["pixels"], channel)
            _write_plane(stream, item["mask"])
        stream.write(bytes((raw_bytes & 1) + tag_padding))
        stream.write(_u16(1))  # PackBits RLE; PSB uses 4-byte per-row counts.
        count_position = stream.tell()
        stream.write(bytes(4 * height * 3))
        row_lengths = []
        for channel in range(3):
            for row, encoded in enumerate(_merged_rows(items, height, width, channel)):
                if row % 32 == 0:
                    check()
                row_lengths.append(len(encoded))
                stream.write(encoded)
        end_position = stream.tell()
        stream.seek(count_position)
        stream.write(b"".join(_u32(size) for size in row_lengths))
        stream.seek(end_position)


def _safe_name(value):
    return "".join(c if c.isalnum() or c in "_-" else "_" for c in value)[:90]


def _make_item(track, shape, global_ev, base_path, projected_reader=None):
    prepared = _prepare_track(track, shape, global_ev, projected_reader=projected_reader)
    if prepared is None:
        return None
    (x0, y0, x1, y1), weighted, weight = prepared
    if shape[2] == 4:
        alpha = read_base_roi(base_path, (x0, y0, x1, y1))[:, :, 3]
        weight = weight.copy()
        weight[alpha == 0] = 0
        weighted = weighted.copy()
        weighted[alpha == 0] = 0
    # A 16-bit RGB layer cannot store values beyond 65535.  Expand the mask
    # where needed before unpremultiplication, preserving the visible signal.
    mask_float = np.maximum(weight, np.max(weighted, axis=2) / 65535.0)
    mask_float = np.clip(mask_float, 0, 1)
    mask16 = np.where(mask_float > 0, np.maximum(1, np.rint(mask_float*65535)), 0).astype(np.uint16)
    pixels = np.clip(np.rint(weighted / np.maximum(mask16[:, :, None].astype(np.float32)/65535, 1/65535)),
                     0, 65535).astype(np.uint16)
    support = np.argwhere(mask16 != 0)
    if support.size == 0:
        return None
    top, left = support.min(axis=0)
    bottom, right = support.max(axis=0) + 1
    box = [x0+int(left), y0+int(top), x0+int(right), y0+int(bottom)]
    return {"id": track["id"], "name": track["id"], "box": box,
            "pixels": pixels[top:bottom, left:right].copy(),
            "mask": mask16[top:bottom, left:right].copy(),
            "blend_mode": track.get("blend_mode", "screen"),
            "effective_exposure_ev": global_ev + float(track.get("exposure_ev", 0)),
            "clipped_signal_pixels": int(np.count_nonzero(np.max(weighted, axis=2) > 65535))}


def _write_assembly_jsx(run, items, shape):
    """Write a self-contained Photoshop fallback using the adjacent crop TIFFs."""
    lines = [
        '#target photoshop',
        'app.displayDialogs = DialogModes.NO;',
        'var oldUnits = app.preferences.rulerUnits;',
        'app.preferences.rulerUnits = Units.PIXELS;',
        'var root = File($.fileName).parent;',
        'var layers = ' + json.dumps([{
            'name': item['name'], 'rgb': Path(item['rgb_tiff']).relative_to(run).as_posix(),
            'mask': Path(item['mask_tiff']).relative_to(run).as_posix(),
            'box': item['box'], 'mode': item['blend_mode']} for item in items], ensure_ascii=False) + ';',
        'function selectMask() {',
        '  var d=new ActionDescriptor(), r=new ActionReference();',
        '  r.putEnumerated(charIDToTypeID("Chnl"),charIDToTypeID("Chnl"),charIDToTypeID("Msk "));',
        '  d.putReference(charIDToTypeID("null"),r);',
        '  executeAction(charIDToTypeID("slct"),d,DialogModes.NO);',
        '}',
        'function hideAllMask() {',
        '  var d=new ActionDescriptor(), r=new ActionReference();',
        '  d.putClass(charIDToTypeID("Nw  "),charIDToTypeID("Chnl"));',
        '  r.putEnumerated(charIDToTypeID("Chnl"),charIDToTypeID("Chnl"),charIDToTypeID("Msk "));',
        '  d.putReference(charIDToTypeID("At  "),r);',
        '  d.putEnumerated(charIDToTypeID("Usng"),charIDToTypeID("UsrM"),charIDToTypeID("HdAl"));',
        '  executeAction(charIDToTypeID("Mk  "),d,DialogModes.NO);',
        '}',
        'try {',
        '  var doc=app.documents.add(' + str(shape[1]) + ',' + str(shape[0]) + ',72,"流星分层备用",' +
            'NewDocumentMode.RGB,DocumentFill.TRANSPARENT,1,BitsPerChannelType.SIXTEEN);',
        '  for(var i=0;i<layers.length;i++) {',
        '    var item=layers[i], box=item.box;',
        '    var rgbDoc=app.open(new File(root.fsName+"/"+item.rgb));',
        '    rgbDoc.selection.selectAll(); rgbDoc.selection.copy(); rgbDoc.close(SaveOptions.DONOTSAVECHANGES);',
        '    app.activeDocument=doc; doc.paste();',
        '    var layer=doc.activeLayer; layer.name=item.name;',
        '    var bounds=layer.bounds;',
        '    layer.translate(box[0]-bounds[0].as("px"),box[1]-bounds[1].as("px"));',
        '    layer.blendMode=item.mode=="screen" ? BlendMode.SCREEN : BlendMode.LINEARDODGE;',
        '    var maskDoc=app.open(new File(root.fsName+"/"+item.mask));',
        '    maskDoc.selection.selectAll(); maskDoc.selection.copy(); maskDoc.close(SaveOptions.DONOTSAVECHANGES);',
        '    app.activeDocument=doc; doc.activeLayer=layer; hideAllMask(); selectMask();',
        '    doc.selection.select([[box[0],box[1]],[box[2],box[1]],[box[2],box[3]],[box[0],box[3]]]);',
        '    doc.paste(); doc.selection.deselect();',
        '    doc.activeChannels=[doc.channels[0]];',
        '  }',
        '  doc.activeChannels=[doc.channels[0]];',
        '} finally { app.preferences.rulerUnits=oldUnits; }',
    ]
    target = run / '用Photoshop组装备用.jsx'
    target.write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
    return target


def export_ps_layers(project_path: str | Path, output_dir: str | Path,
                     *, export_psb: bool = True) -> dict:
    return export_ps_layers_data(load_project(project_path), output_dir, export_psb=export_psb,
                                 project_path=project_path)


def export_ps_layers_data(project: dict, output_dir: str | Path, *, export_psb: bool = True,
                          project_path=None, progress=None, check_cancelled=None) -> dict:
    check = check_cancelled or (lambda: None)
    progress = progress or (lambda *_: None)
    check()
    base_path = Path(project["base_path"]).resolve()
    info = _tiff_info(base_path)
    shape = info["shape"]
    if project["base_shape"] != shape:
        raise ValueError("底图尺寸已经变化")
    out_root = Path(output_dir).resolve()
    input_dirs = {base_path.parent, *(Path(item["source_raw"]).resolve().parent for item in project["tracks"])}
    if any(out_root == folder or folder in out_root.parents for folder in input_dirs):
        raise ValueError("输出目录必须与底图及流星原片目录分开")
    ready = [item for item in project["tracks"] if item.get("enabled") and item.get("status") == "verified"]
    if not ready:
        raise ValueError("没有已验证且启用的流星")
    run = out_root / ("Photoshop分层_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run.mkdir(parents=True)
    layers_dir = run / "单颗图层"
    layers_dir.mkdir()
    items = []
    project_track = projected_track_reader()
    total = len(ready) + 1
    for index, track in enumerate(ready):
        check()
        progress(index, total, f"正在生成 Photoshop 流星层 {index + 1}/{len(ready)}")
        fresh = _fresh_track(track, run)
        item = _make_item(fresh, shape, float(project["global_exposure_ev"]), base_path, project_track)
        if item is None:
            continue
        prefix = f"{len(items)+1:03d}_{_safe_name(item['id'])}"
        rgb_path = layers_dir / (prefix + "_RGB16.tif")
        mask_path = layers_dir / (prefix + "_蒙版16.tif")
        tifffile.imwrite(rgb_path, item["pixels"], photometric="rgb", compression="deflate",
                         iccprofile=info["icc"], metadata=None)
        tifffile.imwrite(mask_path, item["mask"], photometric="minisblack", compression="deflate",
                         metadata=None)
        item["rgb_tiff"] = str(rgb_path)
        item["mask_tiff"] = str(mask_path)
        items.append(item)
    if not items:
        raise ValueError("已启用流星均无画内有效像素")
    psb_path = run / "流星分层_无底图_RGB16.psb" if export_psb else None
    if psb_path:
        progress(len(ready), total, "正在写入 16 位 Photoshop PSB")
        partial = psb_path.with_suffix(".psb.writing")
        try:
            _write_psb(partial, items, shape[0], shape[1], info["icc"], check)
            os.replace(partial, psb_path)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    check()
    jsx_path = _write_assembly_jsx(run, items, shape)
    report = {"format": "meteor-panorama-ps-layers-v1",
              "project_path": str(Path(project_path).resolve()) if project_path else None,
              "base_path": str(base_path), "canvas_shape": shape, "psb_path": str(psb_path) if psb_path else None,
              "assembly_jsx": str(jsx_path),
              "layers_dir": str(layers_dir), "composed_ids": [x["id"] for x in items],
              "layers": [{k: v for k, v in item.items() if k not in ("pixels", "mask")}
                         for item in items],
              "pending": [{"id": x["id"], "reason": x.get("reason", x.get("status"))}
                          for x in project["tracks"] if x["id"] not in {item["id"] for item in items}],
              "note": "每颗 RGB16 为未蒙版信号，灰度16为真实独立蒙版；Photoshop 图层只应用一次蒙版。PSB 与底图同坐标、无底图；底图文件只读。"}
    manifest_path = run / "Photoshop分层清单.json"
    manifest_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["manifest_path"] = str(manifest_path)
    progress(total, total, "Photoshop 图层导出完成")
    return report


def cli_export_ps_layers(payload: dict) -> dict:
    return export_ps_layers(payload["project_path"], payload["output_dir"],
                            export_psb=bool(payload.get("export_psb", True)))
