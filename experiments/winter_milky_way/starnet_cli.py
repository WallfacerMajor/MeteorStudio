"""Optional, separately installed StarNet2 CLI bridge.

No executable, model, weights, license or photograph is distributed with this app.
The CLI and this module both enforce consent for the exact local license bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import tifffile
from white_balance import read_source
from platform_utils import external_program_environment, terminate_process_tree
from software_registry import SoftwareRegistry, software_program_path

try:
    from .winter_workflow import read_rgb16_tiff
except ImportError:
    from winter_workflow import read_rgb16_tiff


@dataclass(frozen=True)
class LocalLicense:
    executable: Path
    license_path: Path
    text: str
    sha256: str


def user_data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return base / "MeteorStudio" / "WinterMilkyWay"


def default_executable() -> Path:
    if executable := SoftwareRegistry().resolve("starnet"):
        return executable
    raise FileNotFoundError("未找到本机 StarNet2 命令行。请先单独安装，或设置 STARNET2_CLI。")


def read_local_license(executable: str | Path | None = None) -> LocalLicense:
    exe = software_program_path("starnet", executable) if executable is not None else default_executable()
    if not exe.is_file():
        raise FileNotFoundError(f"未找到本机 StarNet2 命令行：{exe}。请先单独安装，或设置 STARNET2_CLI。")
    directories = (exe.parent.parent, exe.parent, exe.parent.parent / "Resources")
    candidates = (directory / name for name in ("LICENSE.txt", "LICENSE") for directory in directories)
    license_path = next((p for p in candidates if p.is_file()), None)
    if license_path is None:
        raise FileNotFoundError("未找到本机 StarNet2 完整许可文本；本功能不会启动。")
    raw = license_path.read_bytes()
    try:
        content = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        content = raw.decode("cp1252")
    return LocalLicense(exe.resolve(), license_path.resolve(), content, hashlib.sha256(raw).hexdigest())


def consent_file() -> Path:
    return user_data_dir() / "starnet2-consent.json"


def has_consent(license_info: LocalLicense, *, record_path: str | Path | None = None) -> bool:
    path = Path(record_path) if record_path is not None else consent_file()
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return record.get("version") == 1 and record.get("license_sha256") == license_info.sha256


def record_consent(license_info: LocalLicense, *, record_path: str | Path | None = None,
                   confirmation_source: str = "用户在许可窗口明确同意") -> Path:
    """Call only after a real user confirmation; never from a smoke or an implicit run."""
    path = Path(record_path) if record_path is not None else consent_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"version": 1, "product": "StarNet2", "license_sha256": license_info.sha256,
              "license_path": str(license_info.license_path), "accepted_at": datetime.now(timezone.utc).isoformat(),
              "confirmation_source": confirmation_source}
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix="consent-", suffix=".json", delete=False) as out:
        json.dump(record, out, ensure_ascii=False, indent=2)
        temporary = Path(out.name)
    temporary.replace(path)
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_rgb16_tiff(path: Path, shape: tuple[int, int, int] | None = None) -> np.ndarray:
    if path.suffix.lower() not in (".tif", ".tiff"):
        raise ValueError("StarNet2 输入和输出须是已显影 RGB 16 位 TIFF")
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if page.dtype != np.dtype("uint16") or page.samplesperpixel != 3:
            raise ValueError("StarNet2 输入和输出须是真正的 RGB 16 位 TIFF")
    image = read_rgb16_tiff(path)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("StarNet2 TIFF 色彩格式无效")
    if shape is not None and image.shape != shape:
        raise ValueError(f"StarNet2 去星图尺寸 {image.shape} 与原图 {shape} 不同")
    return image


def _read_developed_source(path: Path) -> np.ndarray:
    """Normalize supported developed inputs to internal RGB16 without inventing detail."""
    if path.suffix.lower() in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.dtype == np.dtype("uint16") and page.samplesperpixel == 3:
                return read_rgb16_tiff(path)
    image = read_source(path)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("需要已显影的 RGB 照片")
    return image


def run(source: str | Path, *, executable: str | Path | None = None,
        cache_root: str | Path | None = None, record_path: str | Path | None = None,
        token=None, progress=None) -> Path:
    """Run separately installed StarNet2 using only --input/--output, with exact-license consent."""
    info = read_local_license(executable)
    if not has_consent(info, record_path=record_path):
        raise PermissionError("请先阅读并明确同意本机 StarNet2 完整许可；许可改变后须重新确认。")
    source = Path(source).resolve()
    if token is not None:
        token.raise_if_cancelled()
    image = _read_developed_source(source)
    source_shape = image.shape
    root = Path(cache_root) if cache_root is not None else user_data_dir() / "starnet2-cache"
    stat = info.executable.stat()
    identity = f"{_sha256(source)}|{stat.st_size}|{stat.st_mtime_ns}|{info.sha256}"
    cache = root / hashlib.sha256(identity.encode("ascii")).hexdigest()
    output = cache / "starless.tif"
    if output.is_file():
        try:
            _check_rgb16_tiff(output, image.shape)
            return output
        except (OSError, ValueError):
            pass
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="星图-StarNet2-", dir=cache) as folder:
        work = Path(folder)
        input_path = work / "输入.tif"
        output_path = work / "去星.tif"
        tifffile.imwrite(input_path, image, photometric="rgb")
        del image
        if token is not None:
            token.raise_if_cancelled()
        if progress:
            progress(0, "正在调用本机 StarNet2")
        with (work / "starnet2.log").open("wb") as log:
            proc = subprocess.Popen([str(info.executable), "--input", str(input_path),
                                     "--output", str(output_path)], cwd=info.executable.parent,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                    env=external_program_environment(info.executable),
                                    start_new_session=os.name != "nt",
                                    shell=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while proc.poll() is None:
                    if token is not None:
                        token.raise_if_cancelled()
                    time.sleep(0.15)
            except BaseException:
                terminate_process_tree(proc)
                proc.wait()
                raise
        if proc.returncode != 0 or not output_path.is_file():
            tail = (work / "starnet2.log").read_text(encoding="utf-8", errors="replace")[-4000:]
            raise RuntimeError(f"StarNet2 处理失败（退出码 {proc.returncode}）：\n{tail}")
        _check_rgb16_tiff(output_path, source_shape)
        output_path.replace(output)
    if progress:
        progress(100, "StarNet2 去星图已验证并缓存")
    return output


def main():
    parser = argparse.ArgumentParser(description="调用用户另行安装并已明确许可的 StarNet2 CLI")
    parser.add_argument("source", help="已显影 RGB16 sRGB TIFF；原文件只读")
    parser.add_argument("--executable", help="本机 StarNet2 命令行路径")
    parser.add_argument("--cache-root", help="隔离缓存根目录")
    args = parser.parse_args()
    result = run(args.source, executable=args.executable, cache_root=args.cache_root)
    print(json.dumps({"starless_tiff": str(result)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
