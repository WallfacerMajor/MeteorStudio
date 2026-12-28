"""First-party atomic star reduction & star-layer separation engine.

Clean-room optical PSF tightening implementation (no GPL/DSA transfer formulas,
no external companion subprocess required):
1. Isotropic morphological diameter contraction shrinks bloated saturated star
   discs instead of leaving flat white pancakes.
2. Local apex preservation keeps 1-2px pinpoint star cores crisp and sparkling
   rather than dimming them into flat gray ghosts.
3. Unsaturated annular shoulder color recovery restores true stellar B-V hue
   (e.g. Betelgeuse amber-orange, Sirius/Rigel ice-blue) into contracted rims.
4. Tile-safe within ``STAR_REDUCE_HALO`` pixels (<= 8px), suitable for both
   full-frame streaming 16-bit TIFF export and tiled darkroom/winter pipelines.
"""
from __future__ import annotations

from pathlib import Path
import math
import os
import subprocess
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageCms
import tifffile
from platform_utils import external_program_environment, terminate_process_tree
from software_registry import software_program_path


STAR_REDUCE_HALO = 8
METHODS = frozenset({"natural", "local", "strong"})

_ELLIPSE_3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_ELLIPSE_5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_apex_axis = np.arange(-4, 5)
_apex_radius2 = _apex_axis[:, None] ** 2 + _apex_axis[None, :] ** 2
_APEX_ANNULUS = ((_apex_radius2 >= 9) & (_apex_radius2 <= 16)).astype(np.uint8)
_SHOULDER_NEIGHBORS = _ELLIPSE_3.astype(np.float32) / 5


def _check(token) -> None:
    if token is not None:
        token.raise_if_cancelled()


def _smoothstep(x: np.ndarray) -> np.ndarray:
    t = np.clip(x, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _to_float01(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    arr = np.asarray(arr)
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535.0, True
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255.0, False
    return np.clip(arr.astype(np.float32, copy=False), 0.0, 1.0), False


def reduce_stars_array(
    original: np.ndarray,
    starless: np.ndarray,
    amount: float,
    *,
    method: str = "natural",
    mask: np.ndarray | None = None,
    step: float = 1.0,
    recover_color: bool = True,
) -> np.ndarray:
    """Atomically tighten or attenuate stars between ``original`` and ``starless``.

    Parameters
    ----------
    original, starless:
        Same-shape ``(H, W, 3)`` RGB arrays (``uint16`` 0..65535 or ``float32`` 0..1).
        Returns the same dtype as ``original``.
    amount:
        Reduction strength in ``[0, 1]``. ``0`` returns ``original`` unchanged.
    method:
        - ``"natural"`` / ``"local"``: core-preserving morphological PSF tightening
          with wing skirt compression and annular star-color recovery.
        - ``"strong"``: stronger halo & amplitude suppression; ``amount == 1``
          returns ``starless`` bit-for-bit where ``mask`` is 1 (or everywhere if ``mask`` is None).
    mask:
        Optional ``(H, W)`` float32 weight in ``[0, 1]`` (e.g. sky weight / ``1 - ground``).
    step:
        Original-image pixels per array pixel (``1.0`` at native resolution, ``>1`` on downsampled previews).
    """
    if method not in METHODS:
        raise ValueError(f"未知缩星方式：{method}")
    if original.shape != starless.shape or original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("原图与无星图的尺寸或通道数不一致")
    amount = float(np.clip(amount, 0.0, 1.0))
    if amount <= 0.0:
        return original.copy()
    if method == "strong" and amount >= 1.0 and mask is None:
        return starless.copy()

    orig_f, is_u16 = _to_float01(original)
    base_f, _ = _to_float01(starless)
    is_u8 = original.dtype == np.uint8

    weight = None
    if mask is not None:
        weight = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
        if weight.shape != orig_f.shape[:2]:
            raise ValueError("缩星保护蒙版尺寸与图像不一致")
        if not np.any(weight > 0):
            return original.copy()

    if method == "strong" and amount >= 1.0 and weight is not None:
        out_f = orig_f * (1.0 - weight[..., None]) + base_f * weight[..., None]
        return _restore_dtype(out_f, is_u16, is_u8)

    # Positive stellar excess above the starless continuum.
    floor_bg = np.minimum(base_f, orig_f)
    delta = orig_f - floor_bg
    s = delta.max(axis=2)
    if not np.any(s > 1e-6):
        return original.copy()

    headroom = np.maximum(1.0 - floor_bg.max(axis=2), 1e-4)
    rel = np.clip(s / headroom, 0.0, 1.0)

    # Spatial morphological tightening scales smoothly with viewport step so
    # zoomed-out thumbnails do not over-erode 1px downsampled stars.
    spatial_scale = 1.0 / max(float(step), 1.0)
    e3 = cv2.GaussianBlur(cv2.erode(s, _ELLIPSE_3), (5, 5), 0.67)
    e5 = cv2.GaussianBlur(cv2.erode(s, _ELLIPSE_5), (5, 5), 0.88)
    morph_mix = 0.58 * amount * spatial_scale
    contracted = e3 * (1.0 - morph_mix) + e5 * morph_mix
    s_morph = s + spatial_scale * (np.minimum(s, contracted) - s)

    if method == "strong":
        # Stronger skirt + amplitude compression that converges smoothly to starless at amount=1.
        tight = 0.60 * s_morph + 0.40 * s * np.power(rel, 1.15 * amount)
        s_target = (1.0 - amount) * (s + amount * (tight - s))
    else:
        # A compact peak can have a subpixel apex or a short flat top and a
        # visible PSF shoulder. Require a drop across its surrounding annulus
        # to distinguish a compact core from the edge of a wide plateau.
        local_peak = cv2.dilate(s, _ELLIPSE_5)
        shoulder = cv2.dilate(s, _APEX_ANNULUS)
        prominence = (s - shoulder) / np.maximum(s, .003)
        peak_ratio = s / np.maximum(local_peak, .003)
        apex = _smoothstep((prominence - .11) / .14) * _smoothstep((peak_ratio - .92) / .065)
        # Apply the smooth skirt falloff to the contracted PSF so it cannot
        # reintroduce the wider original shoulder around the protected apex.
        tight = s_morph * np.power(rel, 1.5 * amount)
        tight = tight + apex * (np.maximum(tight, 0.96 * s) - tight)
        s_target = s + amount * (tight - s)

    upper = s * (1.0 - 0.0001 * amount)
    s_target = np.clip(np.minimum(s_target, upper), 0.0, s)
    gain = np.divide(s_target, s, out=np.ones_like(s), where=s > 1e-7)
    new_delta = delta * gain[..., None]

    # Recover true spectral star hue into newly unclipped rims from the star's
    # own unsaturated annular shoulder (never invents color on neutral stars).
    if recover_color and method != "strong":
        orig_min = orig_f.min(axis=2)
        orig_max = orig_f.max(axis=2)
        clipped_support = (orig_max >= .94) & (s > .025)
        clipped = _smoothstep((orig_min - .77) / .13) * clipped_support
        if np.any(clipped > 0):
            # Seed only measured unsaturated shoulders attached to a clipped
            # core. Background pixels and nearby unconnected stars cannot seed hue.
            near_core = cv2.dilate(clipped_support.astype(np.float32), _ELLIPSE_3)
            ring_w = s * near_core * (orig_max < .94) * _smoothstep((s - .025) / .1)
            if weight is not None:
                ring_w *= weight
            if np.any(ring_w > 0):
                # Carry shoulder color inward through connected clipped pixels.
                # A small dark gap blocks spill from the next star's shoulder.
                seed_rgb = delta * ring_w[..., None]
                support = clipped_support[..., None]
                if weight is not None:
                    support = support & (weight[..., None] > 0)
                ring_rgb = seed_rgb
                for _ in range(4):
                    ring_rgb = seed_rgb + support * cv2.filter2D(ring_rgb, -1, _SHOULDER_NEIGHBORS)
                ring_peak = ring_rgb.max(axis=2)
                ring_chroma = ring_rgb / np.maximum(ring_peak[..., None], 1e-5)
                removed = (s - s_target) / np.maximum(s, .003)
                rim = _smoothstep((removed - .035) / .26)
                confidence = _smoothstep((ring_peak - 0.001) / 0.03)
                original_chroma = delta.min(axis=2) / np.maximum(s, .003)
                measured_chroma = ring_chroma.min(axis=2)
                color_gain = _smoothstep((original_chroma - measured_chroma) / .10)
                chroma_mix = (0.78 * amount * spatial_scale * clipped * rim * confidence * color_gain)[..., None]
                new_delta += chroma_mix * (s_target[..., None] * ring_chroma - new_delta)

    reduced = np.clip(floor_bg + new_delta, floor_bg, orig_f)
    if weight is not None:
        reduced = orig_f * (1.0 - weight[..., None]) + reduced * weight[..., None]
    result = _restore_dtype(reduced, is_u16, is_u8)
    if method != "strong" and (is_u16 or is_u8):
        # Preserve a strictly intermediate value where the integer format
        # has a representable code between the source and the continuum.
        floor = _restore_dtype(floor_bg, is_u16, is_u8)
        interior = original - floor > 1
        if weight is not None:
            interior &= weight[..., None] > 0
        too_low = interior & (result <= floor)
        too_high = interior & (result >= original)
        result[too_low] = floor[too_low] + 1
        result[too_high] = original[too_high] - 1
    return result


def _restore_dtype(arr_f: np.ndarray, is_u16: bool, is_u8: bool) -> np.ndarray:
    clipped = np.clip(arr_f, 0.0, 1.0)
    if is_u16:
        return np.rint(clipped * 65535.0).astype(np.uint16)
    if is_u8:
        return np.rint(clipped * 255.0).astype(np.uint8)
    return clipped.astype(np.float32)


def _read_rgb16_any(path: str | Path) -> tuple[np.ndarray, bytes | None]:
    """Read TIFF / PNG / JPEG / FITS / RAW into RGB uint16 + optional ICC profile bytes."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".fit", ".fits", ".fts"):
        from astropy.io import fits

        with fits.open(path, mode="denywrite", memmap=False) as hdus:
            data = next((hdu.data for hdu in hdus if hdu.data is not None), None)
            if data is None:
                raise ValueError("FITS 中没有图像数据")
            pixels = np.asarray(data).squeeze()
            if pixels.ndim == 3 and pixels.shape[0] in (3, 4):
                pixels = pixels[:3].transpose(1, 2, 0)
            elif pixels.ndim == 3 and pixels.shape[-1] in (3, 4):
                pixels = pixels[..., :3]
            elif pixels.ndim == 2:
                pixels = np.repeat(pixels[..., None], 3, axis=2)
            else:
                raise ValueError("仅支持单色或 RGB FITS 图像")
            maximum = np.iinfo(pixels.dtype).max if pixels.dtype.kind in "ui" else 1.0
            norm = np.clip(np.flipud(pixels.astype(np.float32) / maximum), 0.0, 1.0)
            return np.rint(norm * 65535.0).astype(np.uint16), None
    if suffix in (".tif", ".tiff"):
        profile = None
        with tifffile.TiffFile(path) as tf:
            page = tf.pages[0]
            tag = page.tags.get(34675)
            if tag is not None:
                profile = tag.value
            orientation_tag = page.tags.get(274)
            orientation = orientation_tag.value if orientation_tag is not None else 1
            try:
                pixels = tf.asarray()
            except (ValueError, NotImplementedError):
                raw_bytes = np.fromfile(path, np.uint8)
                bgr = cv2.imdecode(raw_bytes, cv2.IMREAD_UNCHANGED)
                if bgr is None:
                    raise ValueError(f"无法解码 TIFF：{path}")
                pixels = bgr[..., :3][..., ::-1] if bgr.ndim == 3 else bgr
                # OpenCV's TIFF decoder has already applied the orientation.
                orientation = 1
        if pixels.ndim == 2:
            pixels = np.repeat(pixels[..., None], 3, axis=2)
        elif pixels.ndim == 3 and pixels.shape[0] in (3, 4) and pixels.shape[-1] not in (3, 4):
            pixels = pixels.transpose(1, 2, 0)
        pixels = pixels[..., :3]
        if orientation != 1:
            from white_balance import apply_exif_orientation

            pixels = apply_exif_orientation(pixels, orientation)
        if pixels.dtype == np.uint16:
            return np.ascontiguousarray(pixels), profile
        if pixels.dtype == np.uint8:
            return (pixels.astype(np.uint16) * 257), profile
        maximum = np.iinfo(pixels.dtype).max if pixels.dtype.kind in "ui" else 1.0
        return np.rint(np.clip(pixels.astype(np.float32) / maximum, 0.0, 1.0) * 65535.0).astype(np.uint16), profile

    from white_balance import RAW_SUFFIXES, read_pixels, read_source

    if suffix in RAW_SUFFIXES:
        rgb = read_source(path, reuse_decode=True)
        srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        return rgb, srgb
    with Image.open(path) as im:
        icc = im.info.get("icc_profile")
    return np.ascontiguousarray(read_pixels(path, allow_alpha=True)[..., :3]), icc


def _siril_starless(source, work, siril, starnet, *, token=None) -> Path:
    """Run Siril with fresh preferences and a separately authorized StarNet executable."""
    siril = software_program_path("siril", siril).absolute()
    config = work / "siril-local.ini"
    config.write_text(f"[core]\nstarnet_exe={starnet.as_posix()}\n", encoding="utf-8")
    script = work / "separate.ssf"
    script.write_text(f"requires 1.2.0\nset32bits\nload {source.name}\n"
                      "starnet -nostarmask\nsavetif starless\nclose\n", encoding="ascii")
    log = work / "separate.log"
    with log.open("wb") as stream, subprocess.Popen(
        [str(siril), "-o", "-i", str(config), "-d", str(work), "-s", str(script)],
        cwd=work, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
        env=external_program_environment(siril), start_new_session=os.name != "nt",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        try:
            while True:
                _check(token)
                try:
                    code = process.wait(timeout=.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
        except BaseException:
            terminate_process_tree(process)
            process.wait()
            raise
    target = work / "starless.tif"
    if code or not target.is_file():
        tail = log.read_text(encoding="utf-8", errors="replace")[-2500:]
        raise RuntimeError(f"Siril 分离星点失败（退出码 {code}）：\n{tail}")
    return target


def separate_stars_atomic(
    source: str | Path,
    destination: str | Path,
    *,
    siril: str | Path | None = None,
    starnet: str | Path | None = None,
    method: str = "auto",
    token=None,
    progress=None,
) -> Path:
    """Atomically generate a 16-bit starless TIFF.

    Priority in ``auto`` mode:
    1. Direct StarNet2 CLI (when installed & consented) — fastest, no Siril detour needed.
    2. Siril + StarNet2 companion bridge (when both are configured).
    3. Built-in pure-mathematical multi-scale starless separation (zero neural weights, always available).
    """
    from output_paths import new_output_dir
    from experiments.winter_milky_way import math_starless, starnet_cli

    if method not in {"auto", "starnet", "siril", "math"}:
        raise ValueError(f"未知星点分离方式：{method}")
    _check(token)
    source_path = Path(source).expanduser().resolve()
    dest_root = Path(destination).expanduser().resolve()
    folder = new_output_dir(str(dest_root), [str(source_path)], "Starless")
    target = folder / "starless.tif"

    info = None
    if method != "math":
        try:
            candidate = starnet_cli.read_local_license(starnet)
        except (OSError, ValueError):
            if method != "auto":
                raise
        else:
            if starnet_cli.has_consent(candidate):
                info = candidate
            elif method != "auto":
                raise PermissionError("请先阅读并明确同意本机 StarNet2 完整许可。")
            elif progress:
                progress(0, "StarNet2 许可尚未确认，正在使用内置去星")

    pixels, profile = _read_rgb16_any(source_path)
    _check(token)
    if profile is None:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    with tempfile.TemporaryDirectory(prefix="meteorstudio-starless-") as tmp:
        work = Path(tmp)
        working_src = work / "source_rgb16.tif"
        tifffile.imwrite(working_src, pixels, photometric="rgb", iccprofile=profile)
        shape = pixels.shape
        del pixels

        used = None
        if method in ("auto", "starnet") and info is not None:
            try:
                used = starnet_cli.run(working_src, executable=info.executable,
                                       cache_root=dest_root / "starnet2-cache",
                                       token=token, progress=progress)
            except (OSError, RuntimeError, ValueError):
                _check(token)
                if method == "starnet":
                    raise
                if progress:
                    progress(0, "StarNet2 直接分离失败，正在尝试其他方式")

        if used is None and method in ("auto", "siril") and info is not None and siril:
            try:
                if progress:
                    progress(0, "正在用 Siril 和 StarNet 分离星点")
                used = _siril_starless(working_src, work, siril, info.executable, token=token)
            except (OSError, RuntimeError, ValueError):
                _check(token)
                if method == "siril":
                    raise

        if used is None and method in ("auto", "math"):
            used = math_starless.run(working_src, cache_root=dest_root / "math-starless-cache",
                                     token=token, progress=progress)

        if used is None:
            raise RuntimeError("未能生成无星底图")

        _check(token)
        result, _ = _read_rgb16_any(used)
        if result.shape != shape:
            raise ValueError("自动分离生成的无星图尺寸与原图不一致")
        partial = target.with_suffix(".partial.tif")
        try:
            tifffile.imwrite(partial, result, photometric="rgb", iccprofile=profile)
            _check(token)
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return target


def star_preview_atomic(
    source: str | Path,
    starless: str | Path,
    method: str = "local",
    amount: float | None = None,
    *,
    protect_ground: bool = False,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Fast in-process multi-anchor or single-frame preview for UI sliders (uint8 RGB)."""
    orig16, _ = _read_rgb16_any(source)
    base16, _ = _read_rgb16_any(starless)
    if orig16.shape != base16.shape:
        raise ValueError("原图与无星图的尺寸不一致")
    height, width = orig16.shape[:2]
    limit = 960 if amount is None else 2400
    ratio = min(1.0, limit / max(width, height))
    size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    step = 1.0 / ratio
    if size != (width, height):
        orig_small = cv2.resize(orig16, size, interpolation=cv2.INTER_AREA)
        base_small = cv2.resize(base16, size, interpolation=cv2.INTER_AREA)
    else:
        orig_small, base_small = orig16, base16

    mask = None
    if protect_ground and min(orig_small.shape[:2]) >= 32:
        from experiments.winter_milky_way.engine import analyze_sky

        scope = analyze_sky(orig16)
        if scope.available:
            mask = cv2.resize(scope.weight, (orig_small.shape[1], orig_small.shape[0]),
                              interpolation=cv2.INTER_LINEAR)

    def to_u8(u16: np.ndarray) -> np.ndarray:
        return np.rint(u16.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)

    orig_u8 = to_u8(orig_small)
    if amount is not None:
        reduced = reduce_stars_array(orig_small, base_small, float(amount),
                                     method=method, mask=mask, step=step)
        return to_u8(reduced)[None, ...], orig_u8, (width, height)

    anchors = [
        to_u8(reduce_stars_array(orig_small, base_small, float(a),
                                 method=method, mask=mask, step=step))
        for a in np.linspace(0.0, 1.0, 11)
    ]
    return np.stack(anchors, axis=0), orig_u8, (width, height)


def reduce_stars_file(
    original_path: str | Path,
    starless_path: str | Path,
    output_path: str | Path,
    *,
    amount: float = 0.55,
    method: str = "local",
    protect_ground: bool = False,
    token=None,
    progress=None,
) -> Path:
    """Write full-resolution 16-bit RGB reduced-star TIFF in halo-padded row strips."""
    if method not in METHODS:
        raise ValueError(f"未知缩星方式：{method}")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or not 0 <= amount <= 1:
        raise ValueError("amount 必须是 0–1 之间的缩星强度")

    orig_p = Path(original_path).expanduser().resolve()
    base_p = Path(starless_path).expanduser().resolve()
    out_p = Path(output_path).expanduser().resolve()
    if orig_p == base_p or not orig_p.is_file() or not base_p.is_file():
        raise ValueError("请提供两张不同且存在的原图、无星图")
    if out_p.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("缩星结果必须为 16 位 TIFF")
    if out_p.exists():
        raise ValueError(f"输出文件不能覆盖已有文件：{out_p}")
    if any(out_p.parent == p.parent for p in (orig_p, base_p)):
        raise ValueError("输出目录必须与输入目录分开")

    _check(token)
    orig16, profile = _read_rgb16_any(orig_p)
    base16, _ = _read_rgb16_any(base_p)
    if orig16.shape != base16.shape:
        raise ValueError("原图与无星图的尺寸不一致")
    h, w = orig16.shape[:2]

    sky_scope = None
    if protect_ground and min(h, w) >= 32:
        from experiments.winter_milky_way.engine import analyze_sky, sky_weight_view

        scope = analyze_sky(orig16)
        if scope.available:
            sky_scope = (scope, sky_weight_view)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    partial = out_p.with_name(out_p.name + ".partial")
    tags = [(34675, "B", len(profile), profile, False)] if profile else []
    strip_rows = 256
    halo = STAR_REDUCE_HALO
    with partial.open("xb"):
        pass
    target = None
    try:
        target = tifffile.memmap(partial, shape=orig16.shape, dtype=np.uint16,
                                photometric="rgb", bigtiff=h * w * 6 >= 2**32 - 65536,
                                extratags=tags)
        for y0 in range(0, h, strip_rows):
            _check(token)
            y1 = min(h, y0 + strip_rows)
            py0, py1 = max(0, y0 - halo), min(h, y1 + halo)
            mask_strip = None
            if sky_scope is not None:
                scope, view_fn = sky_scope
                mask_strip = view_fn(scope, (py1 - py0, w), origin=(0, py0), step=1).astype(np.float32) / 255.0
            rendered = reduce_stars_array(orig16[py0:py1], base16[py0:py1], float(amount),
                                          method=method, mask=mask_strip, step=1.0)
            target[y0:y1] = rendered[y0 - py0:y1 - py0]
            if progress:
                progress(min(99, round(100 * y1 / h)), "写入 16 位缩星 TIFF…")
        target.flush()
        target._mmap.close()
        target = None
        _check(token)
        if out_p.exists():
            raise ValueError(f"输出文件不能覆盖已有文件：{out_p}")
        partial.replace(out_p)
    finally:
        if target is not None:
            target._mmap.close()
        partial.unlink(missing_ok=True)
    if progress:
        progress(100, "缩星完成")
    return out_p
