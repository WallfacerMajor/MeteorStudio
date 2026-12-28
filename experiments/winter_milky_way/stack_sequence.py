"""Optional Siril sky-stack workflow for an explicit selection of RAW files.

The public ``run`` composes independent, Tk-free steps. Original RAWs are read
only; all temporary and final images live below a new output subdirectory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import tifffile

from meteor_raw_io import RAW_SUFFIXES
from platform_utils import external_program_environment, terminate_process_tree
from software_registry import SoftwareRegistry, software_program_path

if __package__:
    from .prepare_sample import blend_display, develop, exif, raw_linear, siril_finish
else:
    from prepare_sample import blend_display, develop, exif, raw_linear, siril_finish

Progress = Callable[[int, str], None]


def _check(token) -> None:
    if token is None:
        return
    if hasattr(token, "raise_if_cancelled"):
        token.raise_if_cancelled()
    elif hasattr(token, "is_set") and token.is_set():
        raise RuntimeError("Siril 叠图已取消")


def validate_sequence(sources: Sequence[Path]) -> tuple[list[Path], list[dict]]:
    """Check explicitly chosen files and sort by EXIF capture time."""
    paths = [Path(p).resolve() for p in sources]
    if len(paths) < 3 or len(set(paths)) != len(paths):
        raise ValueError("请选择至少三张不同的 RAW 照片")
    rows = []
    for path in paths:
        if path.suffix.lower() not in RAW_SUFFIXES or not path.is_file():
            raise ValueError(f"请选择可读取的相机 RAW 照片：{path}")
        meta = exif(path)
        rows.append((path, meta))
    rows.sort(key=lambda row: (row[1]["captured"], row[0].name))
    return [row[0] for row in rows], [row[1] for row in rows]


def decode_raw_sequence(paths: Sequence[Path], work: Path, *, token=None,
                        progress: Progress | None = None) -> list[dict]:
    """Read RAW in memory and write disposable, full-size linear RGB16 TIFFs."""
    work.mkdir(parents=True, exist_ok=True)
    records = []
    expected = None
    for i, source in enumerate(paths, 1):
        _check(token)
        image = raw_linear(source, False)
        if expected is None:
            expected = image.shape
        elif image.shape != expected:
            raise ValueError(f"照片尺寸不一致：{source.name}")
        target = work / f"light_{i:05d}.tif"
        tifffile.imwrite(target, image, photometric="rgb")
        records.append({"source": str(source), "temp": str(target), "exif": exif(source),
                        "source_size": source.stat().st_size, "source_mtime_ns": source.stat().st_mtime_ns})
        if progress:
            progress(round(i / len(paths) * 25), f"读取 RAW {i}/{len(paths)}：{source.name}")
    return records


def find_siril() -> Path:
    if executable := SoftwareRegistry().resolve("siril"):
        return executable
    raise FileNotFoundError("未找到 Siril CLI，请安装 Siril 或设置 METEOR_STAR_SIRIL")


def execute_siril(work: Path, name: str, commands: Sequence[str], *,
                  token=None, siril: Path | None = None) -> Path:
    """Execute one reproducible Siril step offline, with its own script/log."""
    siril = software_program_path("siril", siril).absolute() if siril else find_siril()
    script = work / f"{name}.ssf"
    script.write_text("\n".join(("requires 1.4.4", *commands, "exit", "")), encoding="ascii")
    log = work / f"{name}.log"
    with log.open("w", encoding="utf-8", errors="replace") as stream:
        process = subprocess.Popen([str(siril), "-o", "-d", str(work), "-s", str(script)],
                                   stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=work,
                                   env=external_program_environment(siril), start_new_session=os.name != "nt",
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        try:
            while True:
                _check(token)
                try:
                    code = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    pass
        except BaseException:
            terminate_process_tree(process)
            process.wait()
            raise
    if code:
        tail = log.read_text(encoding="utf-8", errors="replace")[-3000:]
        raise RuntimeError(f"Siril {name} 失败（退出码 {code}）：\n{tail}")
    return log


def locate_common_crop(full_path: Path, min_path: Path) -> tuple[int, int, int, int]:
    """Locate Siril -framing=min within the full reference canvas by stars."""
    full = tifffile.memmap(full_path)
    small = tifffile.memmap(min_path)
    h, w = full.shape[:2]
    ch, cw = small.shape[:2]
    if ch > h or cw > w:
        raise ValueError("Siril 公共覆盖尺寸无效")
    step = 16
    a = full[::step, ::step, 1].astype(np.float32)
    b = small[::step, ::step, 1].astype(np.float32)
    a -= cv2.GaussianBlur(a, (0, 0), 2)
    b -= cv2.GaussianBlur(b, (0, 0), 2)
    _, score, _, (coarse_x, coarse_y) = cv2.minMaxLoc(cv2.matchTemplate(a, b, cv2.TM_CCOEFF_NORMED))
    x0, y0 = coarse_x * step, coarse_y * step
    px, py = cw // 3, ch // 4
    side = min(512, cw-px, ch-py)
    left, top = max(0, x0-20), max(0, y0-20)
    right, bottom = min(w, x0+px+side+20), min(h, y0+py+side+20)
    sample = small[py:py+side, px:px+side, 1].astype(np.float32)
    search = full[top+py:bottom, left+px:right, 1].astype(np.float32)
    sample -= cv2.GaussianBlur(sample, (0, 0), 3)
    search -= cv2.GaussianBlur(search, (0, 0), 3)
    _, fine_score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(search, sample, cv2.TM_CCOEFF_NORMED))
    x, y = left + dx, top + dy
    if fine_score < .75 or x + cw > w or y + ch > h:
        raise ValueError(f"无法核验 Siril 公共裁切位置：{score:.2f}/{fine_score:.2f}")
    return x, y, cw, ch


def run(sources: Sequence[Path], output_root: Path, *, reference_index: int | None = None,
        token=None, progress: Progress | None = None, siril: Path | None = None,
        quiet: bool = False, require_sky: bool = False, compact: bool = False,
        preserve_frame: bool = False, keep_linear: bool = False) -> Path:
    """Stack selected RAWs with Siril; return developed RGB16 TIFF.

    When ``preserve_frame`` is True, keeps 100% of the reference frame's native
    sensor dimensions (no ``-framing=min`` crop) so the resulting base map aligns
    pixel-for-pixel with meteor frames in the composite workspace.
    """
    paths, metadata = validate_sequence(sources)
    _check(token)
    reference_index = (len(paths) + 1) // 2 if reference_index is None else int(reference_index)
    if not 1 <= reference_index <= len(paths):
        raise ValueError("参考帧序号不在所选序列内（从1开始）")
    reference = paths[reference_index-1]
    siril = software_program_path("siril", siril).absolute() if siril is not None else find_siril()
    version = subprocess.run([str(siril), "--version"], capture_output=True,
                             text=True, check=True, timeout=15, env=external_program_environment(siril),
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip()
    output_root = Path(output_root).resolve()
    if compact:
        from meteor_raw_io import image_info
        _check(token)
        width, height, _, _ = image_info(reference)
        # Peak: linear RGB16 TIFF and FIT input frames, one RGB32 aligned
        # sequence, and current stack/crop intermediates with room for headers.
        needed = int(width * height * (24 * len(paths) + 60) * 1.1) + (512 << 20)
        output_root.mkdir(parents=True, exist_ok=True)
        available = shutil.disk_usage(output_root).free
        if available < needed:
            raise OSError(f"Siril 缓存盘空间不足，预计需要 {needed / 2**30:.1f} GiB，"
                          f"可用 {available / 2**30:.1f} GiB。请选择空间更大的缓存盘。")
    output = output_root / datetime.now().strftime("winter-siril-%Y%m%d-%H%M%S-%f")
    work = output / "siril-work"
    work.mkdir(parents=True, exist_ok=False)
    records = decode_raw_sequence(paths, work, token=token, progress=progress)
    (output / "input-manifest.json").write_text(json.dumps({"sources": records,
        "reference_index_1based": reference_index, "reference": str(reference),
        "siril": str(siril), "version": version}, indent=2, ensure_ascii=False), encoding="utf-8")
    _check(token)
    if progress: progress(29, "Siril 转换线性序列")
    execute_siril(work, "convert", ["convert lights -fitseq"], token=token, siril=siril)
    if progress: progress(38, "Siril 星点配准")
    execute_siril(work, "register", [f"setref lights {reference_index}",
        "register lights -transf=homography -maxstars=2000 -prefix=fixed_ -interp=lanczos4"],
        token=token, siril=siril)
    if progress: progress(55, "Siril 异常值剔除叠加")
    execute_siril(work, "stack-full", ["stack fixed_lights rej w 3 3 -norm=addscale -out=siril-fixed-linear.fit",
        "load siril-fixed-linear.fit", "savetif siril-fixed-linear"], token=token, siril=siril)
    if compact:
        for name in ("fixed_lights.fit", "fixed_lights.seq", "siril-fixed-linear.fit"):
            (work / name).unlink(missing_ok=True)
    if preserve_frame:
        if compact:
            for name in ("lights.fit", "siril-fixed-linear.fit"):
                (work / name).unlink(missing_ok=True)
        h, w = tifffile.memmap(work / "siril-fixed-linear.tif").shape[:2]
        crop = (0, 0, w, h)
    else:
        if progress: progress(69, "Siril 计算公共覆盖")
        execute_siril(work, "stack-min", ["seqapplyreg lights -framing=min -prefix=min_ -interp=lanczos4",
            "stack min_lights rej w 3 3 -norm=addscale -out=siril-min-linear.fit",
            "load siril-min-linear.fit", "savetif siril-min-linear"], token=token, siril=siril)
        if compact:
            for name in ("lights.fit", "min_lights.fit", "min_lights.seq", "siril-min-linear.fit"):
                (work / name).unlink(missing_ok=True)
        crop = locate_common_crop(work / "siril-fixed-linear.tif", work / "siril-min-linear.tif")
    if progress: progress(85, "融合参考地景与统一显影")
    result = siril_finish(output, reference_index, crop, len(paths), check_cancelled=lambda: _check(token),
                          quiet=quiet, require_sky=require_sky, compact=compact,
                          preserve_frame=preserve_frame)
    if compact:
        retained = "siril-fixed-linear.tif" if preserve_frame else "siril-min-linear.tif"
        for path in (work / "siril-fixed-linear.tif", work / "siril-min-linear.tif",
                     output / "reference-full.tif"):
            if not keep_linear or path.name != retained:
                path.unlink(missing_ok=True)
    if progress: progress(100, f"完成：{result.name}")
    return result


def _read_mask(mask: np.ndarray | Path, shape: tuple[int, int]) -> np.ndarray:
    if isinstance(mask, (str, Path)):
        path = Path(mask)
        if path.suffix.lower() in (".tif", ".tiff"):
            data = tifffile.imread(path)
        else:
            from PIL import Image
            data = np.asarray(Image.open(path).convert("L"))
    else:
        data = np.asarray(mask)
    if data.shape != shape or data.ndim != 2:
        raise ValueError(f"地景蒙版需是裁后灰度图 {shape[1]}×{shape[0]}")
    if data.dtype == np.uint16:
        data = np.right_shift(data, 8).astype(np.uint8)
    elif data.dtype != np.uint8:
        raise ValueError("地景蒙版需为 uint8 或 uint16")
    return data


def recompose(folder: Path, ground_mask: np.ndarray | Path, *,
              reference_index: int | None = None, transition_strength: float = 0.0,
              ground_denoise_strength: float = 0.0, manual_override: np.ndarray | None = None, token=None,
              progress: Progress | None = None) -> Path:
    """Reblend immutable Siril sky and a chosen reference, without stacking."""
    folder = Path(folder).resolve()
    sidecar_path = folder / "winter-stack.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    source_folder = Path(sidecar.get("source_siril_dir", folder)).resolve()
    if sidecar.get("kind") != "winter_siril_stack" or sidecar.get("schema") != 1:
        raise ValueError("不是可重融的冬季银河叠图")
    x, y, w, h = sidecar["crop_xywh"]
    mask = _read_mask(ground_mask, (h, w))
    override = _read_mask(manual_override, (h, w)) if manual_override is not None else None
    sky = tifffile.memmap(source_folder / sidecar["sky_layer"])
    if sky.shape != (h, w, 3) or sky.dtype != np.uint16:
        raise ValueError("叠加天空层不匹配")
    index = sidecar["reference_index_1based"] if reference_index is None else int(reference_index)
    if not 1 <= index <= len(sidecar["sources"]):
        raise ValueError("地景参考序号不在所选序列内（从1开始）")
    if index == sidecar["reference_index_1based"]:
        ground = tifffile.memmap(source_folder / sidecar["reference_layer"])
    else:
        linear = tifffile.memmap(source_folder / "siril-work" / f"light_{index:05d}.tif")
        if linear.shape[:2] != tuple(sidecar["source_shape"]):
            raise ValueError("替换参考帧尺寸不匹配")
        ground = None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    result_name = f"recomposed-{stamp}.tif"
    mask_name = f"ground-mask-{stamp}.tif"
    override_name = f"ground-override-{stamp}.tif" if override is not None and np.any(override) else None
    if override_name:
        tifffile.imwrite(folder / override_name, override, photometric="minisblack")
    gains = np.asarray(sidecar["gains"], np.float64)
    protection_name = None
    if transition_strength or ground_denoise_strength:
        if __package__:
            from .branch_transition import prepare as prepare_transition, render as render_transition
        else:
            from branch_transition import prepare as prepare_transition, render as render_transition
        light_paths = [source_folder / "siril-work" / f"light_{i:05d}.tif" for i in range(1, len(sidecar["sources"])+1)]
        missing = [path for path in light_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"缺少原相机坐标线性帧：{missing[0]}；可将枝缝过渡和地景降噪调回 0% 使用旧重融")
        reference_path = source_folder / sidecar["reference_layer"]
        if index != sidecar["reference_index_1based"]:
            reference_path = folder / f"branch-reference-{index:05d}.tif"
            if not reference_path.is_file():
                target = tifffile.memmap(reference_path, shape=sky.shape, dtype=np.uint16, photometric="rgb")
                for top in range(0, h, 128):
                    _check(token)
                    end = min(h, top+128)
                    target[top:end], _ = develop(linear[y+top:y+end, x:x+w], gains)
                target.flush()
        tifffile.imwrite(folder / mask_name, mask, photometric="minisblack")
        auto_mask_path = folder / sidecar["default_ground_mask"]
        if not auto_mask_path.is_file():
            auto_mask_path = source_folder / sidecar["default_ground_mask"]
        _check(token)
        if progress: progress(5, "准备参考帧与原相机坐标线性帧")
        prepared = prepare_transition(reference_path, source_folder / sidecar["sky_layer"], folder / mask_name,
                                      light_paths, index-1, folder / "branch-cache",
                                      crop_xywh=sidecar["crop_xywh"], gains=sidecar["gains"],
                                      auto_mask_path=auto_mask_path,
                                      manual_override_path=folder / override_name if override_name else None,
                                      token=token,
                                      progress=(lambda p, message: progress(5 + round(p*.2), message)) if progress else None)
        _check(token)
        protection_name = f"ground-protection-{stamp}.tif"
        report = render_transition(prepared, folder / result_name,
                                   transition_strength=transition_strength,
                                   ground_denoise_strength=ground_denoise_strength,
                                   protection_path=folder / protection_name, token=token,
                                   progress=(lambda p, message: progress(25 + round(p*.65), message)) if progress else None)
        if Path(report["output"]) != folder / result_name or Path(report["protection"]) != folder / protection_name:
            raise RuntimeError("枝缝处理输出路径不匹配")
    else:
        output = tifffile.memmap(folder / result_name, shape=sky.shape,
                                 dtype=np.uint16, photometric="rgb")
        for top in range(0, h, 128):
            _check(token)
            end = min(top + 128, h)
            reference_strip = (ground[top:end] if ground is not None else
                               develop(linear[y+top:y+end, x:x+w], gains)[0])
            weight_sky = 1 - mask[top:end].astype(np.float32)/255
            output[top:end] = blend_display(sky[top:end], reference_strip, weight_sky)
            if progress:
                progress(round(90 * end/h), f"重融地景 {end}/{h} 行")
        output.flush()
        tifffile.imwrite(folder / mask_name, mask, photometric="minisblack")
    _check(token)
    sidecar["current_image"] = result_name
    sidecar["current_ground_mask"] = mask_name
    sidecar["reference_index_current"] = index
    version = {"image": result_name, "mask": mask_name, "reference_index_1based": index,
               "transition_strength": transition_strength, "ground_denoise_strength": ground_denoise_strength}
    if protection_name:
        version["protection_mask"] = protection_name
    if override_name:
        version["manual_override_mask"] = override_name
    sidecar.setdefault("versions", []).append(version)
    temporary = folder / "winter-stack.json.tmp"
    temporary.write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(sidecar_path)
    if progress: progress(100, f"重融完成：{result_name}")
    return folder / result_name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", type=Path)
    parser.add_argument("--list", type=Path, help="UTF-8 text file with one RAW path per line")
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    sources = args.sources + ([Path(p) for p in args.list.read_text(encoding="utf-8").splitlines() if p.strip()] if args.list else [])
    print(run(sources, args.output_root, progress=lambda p, m: print(f"{p}% {m}", flush=True)))


if __name__ == "__main__":
    main()
