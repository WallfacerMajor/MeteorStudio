"""Atomic, application-specific persistence for Qt workbench projects."""
from __future__ import annotations

import base64
import json
import os
import re
import stat
import tempfile
from pathlib import Path
from datetime import datetime
from uuid import uuid4

from PySide6.QtCore import QBuffer, QIODevice, QLockFile, QSize, QStandardPaths, Qt
from PySide6.QtGui import QImage, QImageReader

from studio_qt.state_snapshot import json_value


PROJECT_FORMAT = "meteor-studio-qt-v1"
PROJECT_SUFFIX = ".meteorqt"
PROJECT_FILTER = "MeteorStudio 项目 (*.meteorqt)"
MODULES = {"screening": "筛片", "alignment": "对齐", "composite": "合成",
           "darkroom": "暗房", "live_video": "实拍视频", "timelapse_video": "延时视频"}


def default_autosave_path() -> Path:
    override = os.environ.get("METEOR_QT_AUTOSAVE")
    if override:
        return Path(override).expanduser()
    location = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    return Path(location) / "workbench-recovery.meteorqt"


def is_recovery_path(base: Path, path: Path) -> bool:
    if path.parent != base.parent:
        return False
    if path == base:
        return True
    prefix, suffix = f"{base.stem}.session-", base.suffix
    if not path.name.startswith(prefix) or path.suffix != suffix:
        return False
    token = path.stem[len(prefix):]
    return len(token) == 32 and all(char in "0123456789abcdef" for char in token)


def recovery_paths(base: Path):
    """Find the legacy slot and other sessions' drafts, newest first."""
    entries = []
    try:
        for path in base.parent.iterdir():
            if not is_recovery_path(base, path):
                continue
            try:
                if path.is_file() and not path.is_symlink():
                    entries.append((path.stat().st_mtime_ns, path))
            except FileNotFoundError:
                continue
    except FileNotFoundError:
        pass
    return [path for _, path in sorted(entries, reverse=True)]


def reserve_recovery_path(base: Path) -> Path:
    """Claim an exclusive slot without touching any existing recovery record."""
    base.parent.mkdir(parents=True, exist_ok=True)
    path = base
    while True:
        try:
            with path.open("xb"):
                pass
            return path
        except FileExistsError:
            path = base.with_name(f"{base.stem}.session-{uuid4().hex}{base.suffix}")


def read_project(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("format") != PROJECT_FORMAT:
        raise ValueError("请选择由 MeteorStudio Qt 保存的项目文件。")
    for key in ("screening", "composite"):
        if not isinstance(data.get(key), dict):
            raise ValueError("项目文件缺少模块数据。")
    for key in ("alignment", "darkroom", "video", "live_video", "timelapse_video", "project_meta", "photo_workflow"):
        if key in data and not isinstance(data[key], dict):
            raise ValueError("项目文件包含无效的模块数据。")
    from studio_qt.video_project import migrate_video_project

    return migrate_video_project(data)


def project_file_revision(path: Path):
    try:
        info = path.stat(follow_symlinks=False)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise OSError("项目目标必须是普通文件，不能是文件夹或文件链接。")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def read_project_with_revision(path: Path):
    revision = project_file_revision(path)
    state = read_project(path)
    if project_file_revision(path) != revision:
        raise OSError("项目在读取期间已被修改，请重新打开。")
    return state, revision


def publish_project(path: Path, temporary: Path, expected):
    """Publish prepared bytes only over the revision this editor knows."""
    prepared = project_file_revision(temporary)
    lock = QLockFile(str(path.with_name(f".{path.name}.lock")))
    if not lock.tryLock(100):
        raise OSError("项目文件正由其他进程写入，或目录不可写。")
    try:
        if project_file_revision(path) != expected:
            raise OSError("正式项目在磁盘上已被修改或移走。请将当前版本另存为项目。")
        if expected is not None and not path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            raise PermissionError("正式项目是只读文件。请另存为项目。")
        temporary.replace(path)
        revision = project_file_revision(path)
        if revision is None or revision[:4] != prepared[:4]:
            raise OSError("正式项目在保存期间已被外部修改，请将当前版本另存为项目。")
        return revision
    finally:
        lock.unlock()


_JSON_MARK = re.compile(r'["\\{}\[\],:]')


class _ProjectHeader:
    """Skip large top-level bodies without building their Python objects."""

    def __init__(self, handle):
        self.handle = handle
        self.chunk = ""
        self.index = 0

    def _space(self):
        while True:
            if self.index == len(self.chunk):
                self.chunk, self.index = self.handle.read(65536), 0
                if not self.chunk:
                    raise ValueError("项目文件不完整。")
            if self.chunk[self.index] not in " \r\n\t":
                return self.chunk[self.index]
            self.index += 1

    def _value(self, retain):
        first = self._space()
        depth, quoted, escape = 0, False, False
        pieces = [] if retain else None
        start = self.index
        while True:
            for match in _JSON_MARK.finditer(self.chunk, self.index):
                pos, char = match.start(), match[0]
                if escape and pos == self.index:
                    escape = False
                elif quoted and char == "\\":
                    escape = True
                    self.index = pos + 1
                    continue
                elif char == '"':
                    quoted = not quoted
                    if not quoted and first == '"':
                        self.index = pos + 1
                        return self._decode(start, self.index, pieces)
                elif not quoted:
                    if char in "{[":
                        depth += 1
                    elif char in "}]":
                        if not depth:
                            self.index = pos
                            return self._decode(start, pos, pieces)
                        depth -= 1
                        if depth == 0:
                            self.index = pos + 1
                            return self._decode(start, self.index, pieces)
                    elif not depth and char in ",:":
                        self.index = pos
                        return self._decode(start, pos, pieces)
                escape = False
                self.index = pos + 1
            if pieces is not None:
                pieces.append(self.chunk[start:])
                if len(pieces) > 5:
                    raise ValueError("项目摘要过长。")
            escape = escape and self.index == len(self.chunk)
            self.chunk, self.index, start = self.handle.read(65536), 0, 0
            if not self.chunk:
                raise ValueError("项目文件不完整。")

    def _decode(self, start, end, pieces):
        if pieces is not None:
            pieces.append(self.chunk[start:end])
            return json.loads("".join(pieces))

    def read(self, metadata_only):
        return self._object({"format", "recovery_preview", "project_meta", "module", "dirty", "project_path"},
                            metadata_only, root=True)

    def _object(self, fields, metadata_only=False, *, root=False):
        if self._space() != "{":
            raise ValueError("项目文件格式无效。")
        self.index += 1
        result = {}
        while self._space() == '"':
            key = self._value(True)
            if self._space() != ":":
                raise ValueError("项目文件格式无效。")
            self.index += 1
            if root and key == "video" and self._space() == "{":
                result["legacy_video_mode"] = self._object({"mode"}).get("mode")
            else:
                value = self._value(key in fields)
                if key in fields:
                    result[key] = value
            if "recovery_preview" in result:
                return result
            if metadata_only and "project_meta" in result:
                return result
            delimiter = self._space()
            self.index += 1
            if delimiter == "}":
                return result
            if delimiter != ",":
                raise ValueError("项目文件格式无效。")
        if self._space() != "}":
            raise ValueError("项目文件格式无效。")
        self.index += 1
        return result


def read_project_header(path: Path, *, metadata_only=False):
    with path.open(encoding="utf-8") as handle:
        result = _ProjectHeader(handle).read(metadata_only)
    if result.get("format") != PROJECT_FORMAT:
        raise ValueError("请选择由 MeteorStudio Qt 保存的项目文件。")
    return result


def read_recovery_summary(path: Path):
    header = read_project_header(path)
    preview = header.get("recovery_preview")
    if preview is not None:
        if not isinstance(preview, dict) or not isinstance(preview.get("project_meta", {}), dict):
            raise ValueError("项目恢复摘要格式无效。")
        return preview or None
    if not header.get("dirty", not header.get("project_path")):
        return None
    # Older drafts have metadata at the end and may lack a recovery header.
    module = header.get("module", "screening")
    meta = header.get("project_meta") or {}
    if not isinstance(meta, dict):
        raise ValueError("项目摘要格式无效。")
    if module == "video":
        module = "timelapse_video" if header.get("legacy_video_mode") == 1 else "live_video"
    return {"module": module, "project_meta": meta}


def source_paths(state, module=None):
    """Yield file references without discarding missing media or its edits."""
    keys = (module,) if module else MODULES
    for key in keys:
        part = state.get(key, {})
        if key == "screening":
            yield from (item["path"] for item in part.get("results", ()) if item.get("path"))
        elif key == "alignment":
            yield from part.get("sources", ())
            yield from part.get("group_paths", ())
            yield from (part.get("reference"), part.get("project"))
        elif key == "composite":
            yield from part.get("sources", ())
            yield from part.get("base_paths", ())
            yield from part.get("originals", {}).values()
            yield part.get("panorama_pts")
        elif key in ("darkroom", "live_video", "timelapse_video"):
            yield from part.get("paths", ())
            if key == "darkroom":
                winter = part.get("winter", {})
                yield from winter.get("sources", ())
                yield winter.get("starless")
            if key == "timelapse_video":
                yield from (item.get("clean") for item in part.get("states", {}).values())
    if not module:
        base = (state.get("photo_workflow") or {}).get("base")
        if isinstance(base, dict):
            yield from (base.get(key) for key in ("developed_path", "source_path") if isinstance(base.get(key), str))


def project_summary(state, kept=None):
    key = state.get("module", "screening")
    part = state.get(key, {})
    if key == "screening":
        if kept is None:
            from screening_selection import score_cutoff

            decisions = {path: review.get("decision") for path, review in part.get("reviews", {}).items()}
            decisions = decisions or part.get("decisions", {})
            cutoff = score_cutoff(part.get("sensitivity", 45))
            kept = sum((decision == "accept" if (decision := decisions.get(item["path"])) else
                        item.get("score", 0) >= cutoff) for item in part.get("results", ()))
        return f"{len(part.get('results', ()))} 张照片 · 已保留 {kept} 张"
    if key == "alignment":
        count = len(part.get("sources", ())) if not part.get("mode") else len(part.get("group_paths", ()))
        stage = "整组控制点" if part.get("mode") else "逐张星空对齐"
        return f"{count} 张照片 · {stage}"
    if key == "composite":
        if part.get("mode") == "panorama":
            placements = part.get("panorama_placements", {})
            placed = sum(layer.get("visible", True) and layer.get("source") in placements
                         for layer in part.get("layers", ()))
            return f"银拱全景 · {placed} 颗已定位"
        visible = sum(layer.get("visible", True) for layer in part.get("layers", ()))
        return f"{len(part.get('sources', ()))} 张素材 · {visible} 颗可见流星"
    if key == "darkroom":
        tools = ("白平衡", "光污染校正", "缩星", "堆栈", "画质体检")
        mode = part.get("mode", 0)
        if mode == 5:
            return f"{len(part.get('winter', {}).get('sources', ()))} 张照片 · 快速出图"
        tool = tools[mode] if isinstance(mode, int) and 0 <= mode < len(tools) else "暗房"
        return f"{len(part.get('paths', ()))} 张照片 · {tool}"
    if key in ("live_video", "timelapse_video"):
        count = len(part.get("paths", ()))
        selected = sum(video_selected(item) for item in part.get("states", {}).values())
        return f"{count} 段视频 · {selected} 条入选"
    return ""


def video_selected(item):
    scan = item.get("scan") or {}
    return sum(bool(record.get("accepted")) for record in scan.get("candidates", ()))


def project_metadata(state, *, name, thumbnail="", preferences=None, kept=None):
    return {"name": name, "saved_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "active_module": state.get("module", "screening"), "summary": project_summary(state, kept),
            "thumbnail_jpg_b64": thumbnail, "export_preferences": dict(preferences or {})}


def project_thumbnail(image, candidates=()):
    bounds = QSize(320, 200)
    if image is None or image.isNull():
        image = QImage()
        for path in candidates:
            reader = QImageReader(str(path))
            size = reader.size()
            if size.isEmpty() or size.width() * size.height() > 24_000_000:
                continue
            reader.setScaledSize(size.scaled(bounds, Qt.AspectRatioMode.KeepAspectRatio))
            image = reader.read()
            if not image.isNull():
                break
    if image.isNull():
        return ""
    image = image.scaled(bounds, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
    for quality in (85, 72, 60, 45, 30):
        buffer = QBuffer()
        buffer.open(QIODevice.OpenModeFlag.WriteOnly)
        if image.save(buffer, "JPEG", quality) and buffer.size() <= 18_000:
            return base64.b64encode(bytes(buffer.data())).decode("ascii")
    return ""


def prepare_project(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    from studio_qt.video_project import migrate_video_project

    data = dict(data)
    view = migrate_video_project(data) if data.get("video") is not None else data
    options = data.pop("_metadata_options", {})
    meta = data.pop("project_meta", None)
    if meta is None:
        meta = project_metadata(view, **({"name": path.stem} | dict(options)))
    header = {"format": PROJECT_FORMAT}
    if data.get("dirty"):
        has_work = (any(source_paths(view)) or meta.get("export_preferences") or view.get("asset_annotations")
                    or view.get("photo_workflow")
                    or any(view.get("composite", {}).get(key) for key in ("layers", "panorama_placements")))
        preview_meta = view.get("project_meta") or meta
        header["recovery_preview"] = {"module": view.get("module"), "project_meta": preview_meta} if has_work else {}
    header["project_meta"] = meta
    # Keep the temporary file on the same filesystem and close it before replace on Windows.
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.",
                                     suffix=".tmp", delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        try:
            encoded = json.dumps({**header, **data}, ensure_ascii=False, separators=(",", ":"),
                                 allow_nan=False, default=json_value)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.close()
            temporary.unlink(missing_ok=True)
            raise
    return temporary


def write_project(path: Path, data: dict) -> None:
    temporary = prepare_project(path, data)
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
