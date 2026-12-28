"""Small, streaming RGB16 PSD/PSB writer with real editable layer masks."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

import numpy as np
from PIL import ImageCms


def _u16(n): return struct.pack(">H", n)
def _u32(n): return struct.pack(">I", n)
def _u64(n): return struct.pack(">Q", n)


def _unicode(s):
    data = s.encode("utf-16-be")
    return _u32(len(data) // 2) + data


def _alpha_unicode(s):
    # Resource 1045 counts the terminating UTF-16 NUL; layer tag luni does not.
    data = s.encode("utf-16-be") + b"\0\0"
    return _u32(len(data) // 2) + data


def _resource(number, data):
    return b"8BIM" + _u16(number) + b"\0\0" + _u32(len(data)) + data + (b"\0" if len(data) & 1 else b"")


@dataclass(frozen=True)
class Layer:
    name: str
    pixels: np.ndarray
    blend: bytes = b"norm"
    mask: np.ndarray | None = None
    visible: bool = True


def _record(layer, shape, psb):
    h, w = shape
    if layer.pixels.shape != (h, w, 3) or layer.pixels.dtype != np.uint16:
        raise ValueError("图层需要同尺寸 RGB16")
    if layer.blend not in (b"norm", b"lddg", b"fsub"):
        raise ValueError("不支持的 Photoshop 混合模式")
    if layer.mask is not None and (layer.mask.shape != (h, w) or layer.mask.dtype != np.uint16):
        raise ValueError("图层蒙版需要同尺寸灰度16")
    channel_length = (_u64 if psb else _u32)(2 + h * w * 2)
    channels = (0, 1, 2) + ((-2,) if layer.mask is not None else ())
    # Layer mask data: bounds, default color, flags, padding.
    mask_data = struct.pack(">iiiiBBH", 0, 0, h, w, 0, 0, 0) if layer.mask is not None else b""
    latin = layer.name.encode("ascii", "replace")[:255]
    pascal = bytes([len(latin)]) + latin
    pascal += bytes((-len(pascal)) % 4)
    uni = _unicode(layer.name)
    tagged = b"8BIMluni" + _u32(len(uni)) + uni + (b"\0" if len(uni) & 1 else b"")
    extra = _u32(len(mask_data)) + mask_data + _u32(0) + pascal + tagged
    return (struct.pack(">iiiiH", 0, 0, h, w, len(channels)) +
            b"".join(struct.pack(">h", c) + channel_length for c in channels) +
            b"8BIM" + layer.blend + bytes((255, 0, 0 if layer.visible else 2, 0)) +
            _u32(len(extra)) + extra)


def _plane(handle, image, channel, h, token):
    handle.write(_u16(0))  # raw planar compression
    for y in range(0, h, 64):
        if token is not None:
            token.raise_if_cancelled()
        tile = image[y:y + 64] if channel is None else image[y:y + 64, :, channel]
        handle.write(np.asarray(tile, dtype=">u2").tobytes(order="C"))


def write_document(path, layers, merged, alpha_channels=(), *, token=None, force_psb=False):
    """Write layer records in Photoshop bottom-to-top order, with no full-plane copy."""
    layers = tuple(layers)
    alpha_channels = tuple(alpha_channels)
    h, w = merged.shape[:2]
    if merged.shape != (h, w, 3) or merged.dtype != np.uint16 or not layers:
        raise ValueError("合并预览需要 RGB16，且至少有一层")
    if len(alpha_channels) > 53:
        raise ValueError("额外 Alpha 通道不能超过 53 个")
    for name, mask in alpha_channels:
        if mask.shape != (h, w) or mask.dtype != np.uint16:
            raise ValueError(f"Alpha 通道尺寸或位深不符: {name}")
    # PSD has 32-bit section lengths. Prefer PSB well before the limit.
    estimated = h * w * 2 * (3 * (len(layers) + 1) + sum(x.mask is not None for x in layers) + len(alpha_channels))
    psb = force_psb or max(h, w) > 30000 or estimated + 4_000_000 > 2_000_000_000
    length = _u64 if psb else _u32
    records = b"".join(_record(layer, (h, w), psb) for layer in layers)
    layer_bytes = 2 + len(records) + sum((3 + (layer.mask is not None)) * (2 + h * w * 2) for layer in layers)
    layer_bytes += layer_bytes & 1
    tag_padding = (-layer_bytes) % 4
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    resources = _resource(1039, profile)
    if alpha_channels:
        names = [name for name, _ in alpha_channels]
        resources += _resource(1006, b"".join(bytes([min(len(name.encode('ascii', 'replace')), 255)]) + name.encode('ascii', 'replace')[:255] for name in names))
        resources += _resource(1045, b"".join(_alpha_unicode(name) for name in names))
    with open(path, "wb") as handle:
        handle.write(b"8BPS" + _u16(2 if psb else 1) + bytes(6) + _u16(3 + len(alpha_channels)) +
                     _u32(h) + _u32(w) + _u16(16) + _u16(3))
        handle.write(_u32(0) + _u32(len(resources)) + resources)
        handle.write(length((8 if psb else 4) + 4 + (16 if psb else 12) + layer_bytes + tag_padding))
        handle.write(length(0) + _u32(0))
        handle.write(b"8BIMLr16" + length(layer_bytes) + struct.pack(">h", len(layers)) + records)
        for layer in layers:
            for c in range(3):
                _plane(handle, layer.pixels, c, h, token)
            if layer.mask is not None:
                _plane(handle, layer.mask, None, h, token)
        if tag_padding:
            handle.write(bytes(tag_padding))
        handle.write(_u16(0))
        for c in range(3):
            for y in range(0, h, 64):
                if token is not None:
                    token.raise_if_cancelled()
                handle.write(np.asarray(merged[y:y + 64, :, c], dtype=">u2").tobytes(order="C"))
        for _, mask in alpha_channels:
            for y in range(0, h, 64):
                if token is not None:
                    token.raise_if_cancelled()
                handle.write(np.asarray(mask[y:y + 64], dtype=">u2").tobytes(order="C"))
    return Path(path)
