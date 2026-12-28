"""Read-only discovery and isolated compatibility checks for MeteorStudio."""
from __future__ import annotations

import importlib.util
import json
import logging
import multiprocessing
import os
import re
import stat
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from platform_utils import bundled_program_roots, external_program_environment
from software_registry import SOFTWARE, SoftwareLocation, SoftwareRegistry

COMPONENTS = {
    "raw": "相机 RAW 解码",
    "screening": "流星筛片模型",
    "composite": "流星合成与 16 位 TIFF",
    "video": "视频读取与导出",
    "siril": "Siril CLI",
    "starnet": "StarNet CLI",
    "ptgui": "PTGui",
}
_SOFTWARE_TITLES = {item.key: item.title for item in SOFTWARE}
_CHECK_TIMEOUT = 25
_COMMAND_TIMEOUT = 6
_MODEL_FILES = {
    "metdetpy": ("yolov5s_v2.onnx",),
    "skyseg": ("skysegsmall_sim-opt-fp16.param", "skysegsmall_sim-opt-fp16.bin"),
}
_MODEL_RUNTIME = {"metdetpy": "onnxruntime", "skyseg": "ncnn"}
_BUILTIN_TITLES = {"raw": "RAW 解码", "metdetpy": "MetDetPy 流星模型", "skyseg": "SkySeg 天空模型",
                   "composite": "融合与 TIFF 导出"}
_INTERNAL = {
    "raw": ("raw",), "screening": ("metdetpy", "skyseg"), "composite": ("composite",),
}
_VALID_VERSION = re.compile(r"v?\d[\d.]{0,15}\Z")


@dataclass(frozen=True)
class CheckResult:
    key: str
    title: str
    status: str
    detail: str
    version: str | None = None
    path: Path | None = None
    source: str = "built_in"


@dataclass(frozen=True)
class ComponentResult:
    key: str
    title: str
    status: str
    source: str
    path: Path | None
    detail: str
    version: str | None = None
    checks: tuple[CheckResult, ...] = ()


def _builtin_result(key: str, status: str, detail: str, version=None) -> CheckResult:
    return CheckResult(key, _BUILTIN_TITLES[key], status, detail, version)


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _asset_root() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "model_assets"


def _nonempty(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _builtin_discovery(key: str) -> CheckResult:
    if key in _MODEL_RUNTIME:
        if os.environ.get("METEOR_DISABLE_PRETRAINED") == "1":
            return _builtin_result(key, "needs_attention", "当前运行环境已关闭预训练模型。")
        required = ("manifest.json", *_MODEL_FILES[key])
        if not all(_nonempty(_asset_root() / name) for name in required):
            return _builtin_result(key, "needs_attention", "缺少随程序提供的模型文件。请检查发行包是否完整。")
        modules = ("cv2", _MODEL_RUNTIME[key])
    else:
        modules = ("rawpy", "tifffile") if key == "raw" else ("cv2", "tifffile", "PIL")
    if missing := [module for module in modules if not _module_available(module)]:
        return _builtin_result(key, "needs_attention", "缺少运行库 " + "、".join(missing) + "。")
    return _builtin_result(key, "found", "已找到运行库及所需内置资源。")


def _isolated_environment(work: Path, executable: Path | None = None) -> dict[str, str]:
    inherited = external_program_environment(executable) if executable is not None else None
    environment = dict(os.environ) if inherited is None else inherited
    for key in ("HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "XDG_CONFIG_HOME", "XDG_CACHE_HOME",
                "XDG_DATA_HOME", "TMP", "TEMP", "TMPDIR"):
        environment[key] = str(work)
    environment.update(METEOR_CACHE_DISABLE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return environment


def _raw_sample(work: Path) -> str:
    import numpy as np
    import rawpy
    import tifffile
    from meteor_raw_io import read_rgb

    sample = work / "camera.dng"
    tags = [(50706, "B", 4, (1, 4, 0, 0), False), (50707, "B", 4, (1, 1, 0, 0), False),
            (50708, "s", 0, "MeteorStudio synthetic", False), (33421, "H", 2, (2, 2), False),
            (33422, "B", 4, (0, 1, 1, 2), False), (50717, "I", 1, 4095, False)]
    mosaic = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    tifffile.imwrite(sample, mosaic, photometric=32803, metadata=None, extratags=tags)
    image = read_rgb(sample)
    if image.shape != (64, 64, 3) or image.dtype != np.uint16 or not np.ptp(image):
        raise RuntimeError("Invalid RAW output")
    return rawpy.__version__


def _composite_sample(work: Path) -> None:
    import numpy as np
    import tifffile
    from meteor_blending import blend_signal
    from meteor_composer_core import atomic_write_tiff

    base = np.full((8, 8, 3), 1001, dtype=np.uint16)
    signal = np.full_like(base, 1222)
    alpha = np.ones(base.shape[:2], dtype=np.float32)
    sample = work / "blend.tif"
    for mode, expected in (("add", 2223), ("screen", 2204)):
        result = np.rint(blend_signal(base, signal, alpha, 65535, mode)).astype(np.uint16)
        atomic_write_tiff(sample, result)
        written = tifffile.imread(sample)
        if written.shape != base.shape or written.dtype != np.uint16 or not np.all(written == expected):
            raise RuntimeError("Invalid 16-bit TIFF output")


def _model_sample(key: str) -> None:
    import numpy as np
    import pretrained_detection as detection

    image = np.full((64, 64, 3), (12, 16, 26), dtype=np.uint8)
    if key == "skyseg":
        import ncnn

        mask, _ = detection._sky_mask_once(image, ncnn, gpu=False)
        if mask.shape != image.shape[:2] or mask.dtype != np.uint8:
            raise RuntimeError("Invalid SkySeg output")
        return

    from screening_inference_backend import create_screening_model

    model, _ = create_screening_model(force_cpu=True)
    prediction = detection.predict_meteor(image, model, cache=False)
    if prediction.model is not model or not model.backend.run_count:
        raise RuntimeError("MetDetPy inference did not run")


_BUILTIN_SUCCESS = {
    "raw": "已用内置测试图验证 DNG 解码为 16 位 RGB。",
    "composite": "已验证滤色、线性减淡及 16 位 RGB TIFF 写入和读回。",
    "metdetpy": "已用内置测试图完成 CPU 流星模型推理。",
    "skyseg": "已用内置测试图完成 CPU 天空模型推理。",
}


def _builtin_worker(key: str, work: Path, output) -> None:
    with output:
        os.environ.update(_isolated_environment(work))
        logging.disable(logging.CRITICAL)
        try:
            version = None
            if key == "raw":
                version = _raw_sample(work)
            elif key == "composite":
                _composite_sample(work)
            else:
                _model_sample(key)
            output.send(_builtin_result(key, "passed", _BUILTIN_SUCCESS[key], version))
        except Exception:
            # Exception strings from native libraries may contain local paths.
            output.send(_builtin_result(key, "needs_attention", "测试未完成。请检查运行库和发行包是否完整。"))


def _check_builtin(detected: CheckResult) -> CheckResult:
    key = detected.key
    context = multiprocessing.get_context("spawn")
    with tempfile.TemporaryDirectory(prefix="meteorstudio-components-") as folder:
        receiver, sender = context.Pipe(duplex=False)
        with receiver, sender:
            process = context.Process(target=_builtin_worker, args=(key, Path(folder), sender), daemon=True)
            try:
                process.start()
            except (OSError, RuntimeError):
                return _builtin_result(key, "unverified", "无法启动隔离测试进程。")
            sender.close()
            try:
                if receiver.poll(_CHECK_TIMEOUT):
                    return receiver.recv()
                return _builtin_result(key, "needs_attention", "测试超时。")
            except (EOFError, OSError):
                return _builtin_result(key, "needs_attention", "测试进程提前退出。")
            finally:
                process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                    process.join()
                process.close()


def _external_result(key, location, status, detail, version=None) -> CheckResult:
    return CheckResult(key, _SOFTWARE_TITLES[key], status, detail, version, location.path, location.source)


def _external_discovery(key: str, location: SoftwareLocation) -> CheckResult:
    messages = {
        "not_found": "未找到程序。可安装此组件，或在设置中指定已安装的程序。",
        "missing_selection": "手动选择的程序文件已不存在。请重新选择或恢复自动检测。",
        "invalid_selection": "手动选择的文件无法用作此组件。请检查程序文件。",
    }
    if location.issue:
        return _external_result(key, location, "needs_attention", messages[location.issue])
    if not location.recognized:
        return _external_result(key, location, "unverified", "程序使用自定义文件名，无法确认组件身份。")
    return _external_result(key, location, "found", "已找到程序。")


def _locate(registry: SoftwareRegistry, key: str) -> SoftwareLocation:
    if key not in registry.specs:
        return SoftwareLocation(None, "missing", "not_found")
    return registry.locate(key)


def _registered_siril_product(path: Path) -> bool:
    """Recognize the version resource in Siril's system-managed Windows install."""
    from ctypes import (POINTER, byref, cast, create_string_buffer, create_unicode_buffer,
                        windll, wstring_at)
    from ctypes.wintypes import DWORD, UINT, WORD, LPVOID

    program_files = create_unicode_buffer(260)
    roots = []
    for folder in (0x26, 0x2A):
        if windll.shell32.SHGetFolderPathW(None, folder, None, 0, program_files) == 0:
            roots.append(Path(program_files.value).resolve())
    if not any(path == root / "Siril" / "bin" / "siril-cli.exe"
               or path == root / "Siril" / "siril-cli.exe" for root in roots):
        return False
    native = windll.version
    handle = DWORD()
    size = native.GetFileVersionInfoSizeW(str(path), byref(handle))
    if not 0 < size <= 1 << 20:
        return False
    data = create_string_buffer(size)
    if not native.GetFileVersionInfoW(str(path), 0, size, data):
        return False
    translation = LPVOID()
    length = UINT()
    if not native.VerQueryValueW(data, "\\VarFileInfo\\Translation", byref(translation), byref(length)):
        return False
    entries = cast(translation, POINTER(WORD))
    for index in range(0, length.value // 2 - 1, 2):
        prefix = f"\\StringFileInfo\\{entries[index]:04x}{entries[index + 1]:04x}\\"
        fields = []
        for name in ("CompanyName", "ProductName"):
            value = LPVOID()
            count = UINT()
            if native.VerQueryValueW(data, prefix + name, byref(value), byref(count)) and count.value:
                fields.append(wstring_at(value).casefold())
        if fields == ["team free-astro", "siril"]:
            return True
    return False


def _trusted_software(path: Path, key: str) -> bool:
    """Limit execution to our distribution or protected system package directories."""
    try:
        actual = path.resolve(strict=True)
        roots = bundled_program_roots()
        if any(actual.is_relative_to(root) for root in roots):
            if any((root / path.name).resolve() == actual for root in roots):
                return True
        if sys.platform.startswith("linux") and actual.parent == Path("/usr/bin"):
            for entry in (actual, *actual.parents):
                file_stat = entry.stat()
                if file_stat.st_uid != 0 or file_stat.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
                    return False
            return True
        if sys.platform == "win32" and key == "siril":
            return _registered_siril_product(actual)
    except (OSError, RuntimeError):
        pass
    return False


def _run(path: Path, args: list[str], work: Path) -> str:
    return subprocess.run(
        [str(path.resolve()), *args], cwd=work, env=_isolated_environment(work, path),
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace", timeout=_COMMAND_TIMEOUT, check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ).stdout


def _version(key: str, output: str) -> str | None:
    product = r"(?:siril(?:-cli)?)" if key == "siril" else key
    match = re.search(rf"^\s*{product}\s+(?:version\s+)?v?(\d[\d.]*)(?=\s|[-+]|$)",
                      output, re.I | re.M)
    return match.group(1) if match and _VALID_VERSION.fullmatch(match.group(1)) else None


def _external_probe(key: str, location: SoftwareLocation, test) -> CheckResult:
    if location.issue:
        return _external_discovery(key, location)
    if not location.recognized:
        return _external_discovery(key, location)
    path = location.path
    if path is None or not _trusted_software(path, key):
        return _external_result(key, location, "unverified", "已找到程序，来源未确认，未启动自检。")
    try:
        return test(path)
    except subprocess.TimeoutExpired:
        return _external_result(key, location, "needs_attention", "程序自检超时。")
    except (OSError, ValueError, subprocess.SubprocessError):
        return _external_result(key, location, "needs_attention", "程序未通过自检，请检查安装及运行库。")


def _siril_check(location: SoftwareLocation, check: bool) -> CheckResult:
    key = "siril"
    if not check:
        return _external_discovery(key, location)

    def test(path):
        with tempfile.TemporaryDirectory(prefix="meteorstudio-siril-check-") as folder:
            version = _version(key, _run(path, ["--version"], Path(folder)))
        if not version:
            raise ValueError("Unexpected Siril version")
        return _external_result(key, location, "passed", "Siril CLI 已在临时环境正常启动并报告版本。", version)

    return _external_probe(key, location, test)


def _starnet_check(location: SoftwareLocation, check: bool) -> CheckResult:
    key = "starnet"
    if location.issue or not location.recognized:
        return _external_discovery(key, location)
    binary_dir = location.path.parent
    directories = (binary_dir, binary_dir.parent, binary_dir.parent / "lib",
                   binary_dir.parent / "lib" / "starnet2", binary_dir.parent / "share" / "starnet2")
    weights = ("StarNet2_weights.onnx", "starnet2_weights.onnx", "rgb_starnet2.pb", "rgb_starnet++.pb")
    if not any(_nonempty(root / filename) for root in directories for filename in weights):
        return _external_result(key, location, "unverified", "已找到程序，常用位置未发现独立模型权重。请核对本机安装。")
    if check:
        return _external_result(key, location, "unverified", "已找到程序与权重文件，模型加载和本机许可尚未验证。")
    return _external_result(key, location, "found", "已找到程序与权重文件。")


def _ptgui_check(location: SoftwareLocation, check: bool) -> CheckResult:
    if location.issue or not location.recognized or not check:
        return _external_discovery("ptgui", location)
    return _external_result("ptgui", location, "unverified", "已找到程序。许可证及命令行渲染需要在实际工作流中确认。")


def _video_checks(registry: SoftwareRegistry, check: bool) -> tuple[CheckResult, ...]:
    encoder = _locate(registry, "ffmpeg")
    reader = _locate(registry, "ffprobe")
    if not check:
        return _external_discovery("ffmpeg", encoder), _external_discovery("ffprobe", reader)

    with tempfile.TemporaryDirectory(prefix="meteorstudio-video-check-") as folder:
        work = Path(folder)
        sample = work / "tiny.mp4"

        def ffmpeg_test(path):
            version = _version("ffmpeg", _run(path, ["-version"], work))
            if not version:
                raise ValueError("Unexpected FFmpeg version")
            _run(path, ["-v", "error", "-f", "lavfi", "-i", "color=c=black:s=32x32:r=1",
                        "-frames:v", "1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(sample)], work)
            _run(path, ["-v", "error", "-i", str(sample), "-map", "0:v:0", "-f", "null", "-"], work)
            return _external_result("ffmpeg", encoder, "passed", "已用内置样片验证 H.264 编码和解码。", version)

        def ffprobe_test(path):
            version = _version("ffprobe", _run(path, ["-version"], work))
            if not version:
                raise ValueError("Unexpected ffprobe version")
            if not sample.is_file() or ffmpeg.status != "passed":
                return _external_result("ffprobe", reader, "unverified", "版本查询通过，尚无已验证的视频样片。", version)
            output = _run(path, ["-v", "error", "-select_streams", "v:0", "-show_entries",
                                 "stream=codec_name,width,height", "-of", "json", str(sample)], work)
            if {"codec_name": "h264", "width": 32, "height": 32} not in json.loads(output).get("streams", []):
                raise ValueError("Unexpected ffprobe stream metadata")
            return _external_result("ffprobe", reader, "passed", "已读取 H.264 样片的编码与尺寸。", version)

        ffmpeg = _external_probe("ffmpeg", encoder, ffmpeg_test)
        ffprobe = _external_probe("ffprobe", reader, ffprobe_test)
        return ffmpeg, ffprobe


def inspect_components(registry: SoftwareRegistry, *, check: bool = False, keys=None) -> tuple[ComponentResult, ...]:
    """Detect current components and optionally verify supported capabilities."""
    selected = tuple(COMPONENTS if keys is None else keys)
    if unknown := set(selected) - COMPONENTS.keys():
        raise ValueError(f"未知组件：{', '.join(sorted(unknown))}")
    results = []
    for key in dict.fromkeys(selected):
        if key in _INTERNAL:
            detected = [_builtin_discovery(item) for item in _INTERNAL[key]]
            checks = tuple(_check_builtin(item) if check and item.status == "found" else item for item in detected)
        elif key == "video":
            checks = _video_checks(registry, check)
        else:
            probe = {"siril": _siril_check, "starnet": _starnet_check, "ptgui": _ptgui_check}[key]
            checks = (probe(_locate(registry, key), check),)
        status = next(status for status in ("needs_attention", "unverified", "found", "passed")
                      if any(item.status == status for item in checks))
        primary = checks[0]
        detail = " ".join(dict.fromkeys(item.detail for item in checks if item.status == status))
        results.append(ComponentResult(key, COMPONENTS[key], status, primary.source, primary.path,
                                       detail, primary.version, checks))
    return tuple(results)


def diagnostic_report(results) -> dict:
    """Return an allowlisted summary without paths, logs, or command output."""
    def item_fields(item):
        version = item.version if item.version and _VALID_VERSION.fullmatch(item.version) else None
        return {"key": item.key, "title": item.title, "status": item.status,
                "source": item.source, "detail": item.detail, "version": version}

    return {"format": "meteorstudio-component-diagnostic-v1", "platform": sys.platform,
            "components": [dict(item_fields(item), checks=[item_fields(check) for check in item.checks])
                           for item in results]}
