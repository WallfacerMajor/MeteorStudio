"""Pure output directory boundaries for desktop services and CLI adapters."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import re


_INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9¹²³]|LPT[1-9¹²³])(?:\..*)?", re.I)


def validate_output_parent(output_dir, inputs) -> Path:
    """Validate the proposed location without creating directories."""
    if not isinstance(output_dir, str) or not output_dir.strip():
        raise ValueError("请选择导出目录。")
    destination = Path(output_dir).expanduser().resolve()
    for value in inputs:
        source = Path(value).expanduser().resolve()
        if not source.is_file():
            raise ValueError(f"源文件不存在：{source}")
        if destination == source.parent:
            raise ValueError("为保护原片，导出目录不能与源照片或视频所在文件夹相同。")
    for ancestor in (destination, *destination.parents):
        if ancestor.exists() and not ancestor.is_dir():
            raise ValueError(f"此路径中的名称已被文件占用：{ancestor}")
    return destination


def output_parent(output_dir, inputs) -> Path:
    """Validate and prepare a parent directory separate from every source."""
    destination = validate_output_parent(output_dir, inputs)
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def sanitize_output_prefix(value):
    value = _INVALID_NAME.sub("_", str(value)).strip().rstrip(". ")
    return f"_{value}" if _RESERVED_NAME.fullmatch(value) else value


def named_output_path(parent, prefix, timestamp=None, *, create=False):
    """Preview or atomically reserve an unused child. Stale previews never overwrite files."""
    if not prefix or prefix != sanitize_output_prefix(prefix):
        raise ValueError("请输入有效的结果子文件夹名称，不能包含斜线、冒号或系统保留名称。")
    name = f"{prefix}_{timestamp}" if timestamp else prefix
    if Path(name).name != name or name in {".", ".."}:
        raise ValueError("结果子文件夹名称无效。")
    if create:
        parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 101):
        folder = parent / (name if attempt == 1 else f"{name}_{attempt}")
        if create:
            try:
                folder.mkdir()
                return folder
            except FileExistsError:
                continue
        if not (folder.exists() or folder.is_symlink()):
            return folder
    raise FileExistsError("该名称下已有过多导出结果，请更换子文件夹名称。")


def new_output_dir(output_dir, inputs, prefix) -> Path:
    """Create a unique timestamped child for a command that writes directly."""
    if not isinstance(prefix, str) or not prefix or prefix in {".", ".."} or any(
        char in prefix for char in ("/", "\\", ":")
    ):
        raise ValueError("结果子文件夹名称无效。")
    parent = output_parent(output_dir, inputs)
    for attempt in range(100):
        suffix = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder = parent / f"{prefix}_{suffix}{f'_{attempt}' if attempt else ''}"
        try:
            folder.mkdir()
            return folder
        except FileExistsError:
            continue
    raise FileExistsError("无法创建独立的结果文件夹，请更换导出位置。")
