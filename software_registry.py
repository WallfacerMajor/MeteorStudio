"""Window-free external software discovery shared by desktop and CLI."""
from __future__ import annotations

import json
import os
import plistlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

from platform_utils import bundled_program_roots


@dataclass(frozen=True)
class SoftwareSpec:
    key: str
    title: str
    executables: tuple[str, ...]
    candidates: tuple[str, ...] = ()


SOFTWARE = (
    SoftwareSpec("siril", "Siril CLI", ("siril-cli",)),
    SoftwareSpec("starnet", "StarNet CLI", ("starnet2", "starnet++")),
    SoftwareSpec("ptgui", "PTGui", ("PTGui", "PTGui Pro")),
    SoftwareSpec("ffmpeg", "FFmpeg", ("ffmpeg",)),
    SoftwareSpec("ffprobe", "ffprobe", ("ffprobe",)),
)
_ENV = {"siril": ("METEOR_STAR_SIRIL",), "starnet": ("STARNET2_CLI",)}
_INSTALL_DIRS = {
    "siril": ("Siril/bin", "Siril"),
    "starnet": ("StarNet2/bin", "starnet21", "starnet21/bin", "StarNet++", "StarNet2"),
    "ptgui": ("PTGui", "PTGui Pro"),
    "ffmpeg": ("FFmpeg/bin", "FFmpeg"),
    "ffprobe": ("FFmpeg/bin", "FFmpeg"),
}
_REGISTRY_NAMES = {
    "siril": re.compile(r"^siril(?:\s|$)", re.I),
    "starnet": re.compile(r"^star\s*net(?:\+\+|2|\s|$)", re.I),
    "ptgui": re.compile(r"^ptgui(?:\s|$)", re.I),
    "ffmpeg": re.compile(r"^ffmpeg(?:\s|$)", re.I),
    "ffprobe": re.compile(r"^ffmpeg(?:\s|$)", re.I),
}
_MAC_BUNDLES = {
    "siril": ("Siril.app", "SiriL.app", "siril.app"),
    "starnet": ("StarNet2.app", "StarNet++.app"),
    "ptgui": ("PTGui Pro.app", "PTGui.app"),
}


@dataclass(frozen=True)
class SoftwareLocation:
    path: Path | None
    source: str
    issue: str | None = None
    recognized: bool = True


def settings_path() -> Path:
    isolated = os.environ.get("METEOR_QT_SETTINGS")
    if isolated:
        return Path(isolated).with_suffix(".software.json")
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", str(Path.home())))
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return root / "MeteorStudio" / "software.json"


def _names(spec: SoftwareSpec) -> tuple[str, ...]:
    if sys.platform == "win32":
        return tuple(name + ".exe" for name in spec.executables)
    return spec.executables


def _absolute(value: str) -> Path | None:
    try:
        path = Path(os.path.expandvars(value.strip().strip('"'))).expanduser()
        return path if path.is_absolute() else None
    except (OSError, ValueError, RuntimeError):
        return None


def _command_path(value: str) -> Path | None:
    if not isinstance(value, str):
        return None
    match = re.match(r'^\s*(?:"([^"]+\.exe)"|(.+?\.exe))(?:\s|,|$)', value, re.I)
    return _absolute(match.group(1) or match.group(2)) if match else None


def _windows_registry(spec: SoftwareSpec):
    import winreg

    match_name = _REGISTRY_NAMES.get(spec.key)
    if match_name is None:
        return

    def value(handle, key):
        try:
            return winreg.QueryValueEx(handle, key)[0]
        except OSError:
            return ""

    uninstall = r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"
    app_paths = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
    views = dict.fromkeys((winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY, 0))
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in views:
            access = winreg.KEY_READ | view
            for name in _names(spec):
                try:
                    with winreg.OpenKey(hive, app_paths + "\\" + name, 0, access) as handle:
                        path = _command_path(value(handle, ""))
                        if path:
                            yield path
                except OSError:
                    pass
            try:
                with winreg.OpenKey(hive, uninstall, 0, access) as parent:
                    for index in range(winreg.QueryInfoKey(parent)[0]):
                        try:
                            with winreg.OpenKey(parent, winreg.EnumKey(parent, index)) as handle:
                                display = value(handle, "DisplayName")
                                if not isinstance(display, str) or not match_name.match(display):
                                    continue
                                install_value = value(handle, "InstallLocation")
                                icon_value = value(handle, "DisplayIcon")
                                install = _absolute(install_value) if isinstance(install_value, str) else None
                                icon = _command_path(icon_value) if isinstance(icon_value, str) else None
                                if icon:
                                    yield icon
                                for directory in (install, icon.parent if icon else None):
                                    if directory:
                                        for name in _names(spec):
                                            yield directory / name
                                            yield directory / "bin" / name
                        except OSError:
                            continue
            except OSError:
                continue


def _windows_common(spec: SoftwareSpec):
    roots = [os.environ.get(key) for key in ("ProgramW6432", "ProgramFiles", "ProgramFiles(x86)")]
    local = os.environ.get("LOCALAPPDATA")
    if local:
        roots.append(str(Path(local) / "Programs"))
    for root in dict.fromkeys(filter(None, roots)):
        for directory in _INSTALL_DIRS.get(spec.key, ()):
            for name in _names(spec):
                yield Path(root) / directory / name
    if local and spec.key in {"ffmpeg", "ffprobe"}:
        links = Path(local) / "Microsoft" / "WinGet" / "Links"
        for name in _names(spec):
            yield links / name


def _mac_bundle_executable(bundle: Path, spec: SoftwareSpec):
    contents = bundle / "Contents"
    directory = contents / "MacOS"
    for root in (directory, contents / "Resources" / "bin"):
        for name in _names(spec):
            yield root / name
    if spec.key == "ptgui":
        try:
            with (contents / "Info.plist").open("rb") as stream:
                info = plistlib.load(stream)
            executable = info.get("CFBundleExecutable")
            if isinstance(executable, str) and executable not in {"", ".", ".."} and Path(executable).name == executable:
                yield directory / executable
        except (OSError, ValueError, AttributeError, plistlib.InvalidFileException):
            pass


def _mac_common(spec: SoftwareSpec):
    for root in (Path("/Applications"), Path.home() / "Applications"):
        for name in _MAC_BUNDLES.get(spec.key, ()):
            yield from _mac_bundle_executable(root / name, spec)
    for root in ("/opt/homebrew/bin", "/usr/local/bin", "/opt/local/bin"):
        for name in _names(spec):
            yield Path(root) / name


def _manual_path(value: str, spec: SoftwareSpec) -> Path:
    path = Path(value).expanduser()
    if sys.platform == "darwin" and path.suffix.lower() == ".app" and path.is_dir():
        return next((entry for entry in _mac_bundle_executable(path, spec)
                     if _valid_executable(entry, spec, manual=True)), path)
    return path


def software_program_path(key: str, value: str | Path) -> Path:
    """Expand a supplied executable or macOS application package path."""
    spec = next(item for item in SOFTWARE if item.key == key)
    return _manual_path(str(value), spec)


def _valid_executable(path: Path, spec: SoftwareSpec, *, manual=False) -> bool:
    # Keep CLI scripts with the canonical name usable on Unix, but do not
    # execute scripts in a diagnostic probe. Windows launchers must be EXEs.
    try:
        if not spec.executables:
            return path.is_file()
        expected = {name.casefold() for name in _names(spec)}
        custom_name = spec.key == "ptgui" and (
            path.parent.parent.name == "Contents"
            and path.parent.parent.parent.name.casefold() in {"ptgui.app", "ptgui pro.app"}
        )
        name = path.name.casefold()
        other_names = {candidate.casefold() for item in SOFTWARE if item.key != spec.key for candidate in _names(item)}
        if not path.is_file() or not (name in expected or custom_name or (manual and name not in other_names)):
            return False
        with path.open("rb") as stream:
            header = stream.read(4)
            if sys.platform == "win32":
                if not header.startswith(b"MZ") or path.suffix.casefold() != ".exe":
                    return False
                stream.seek(0x3c)
                offset = int.from_bytes(stream.read(4), "little")
                stream.seek(offset)
                return offset >= 64 and stream.read(4) == b"PE\0\0"
        if not os.access(path, os.X_OK):
            return False
        if header.startswith(b"#!"):
            return True
        if sys.platform == "darwin":
            return header in {b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf",
                              b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf",
                              b"\xbe\xba\xfe\xca", b"\xbf\xba\xfe\xca"}
        return header == b"\x7fELF"
    except (OSError, ValueError):
        return False


class SoftwareRegistry:
    def __init__(self, path: Path | None = None, specs=SOFTWARE):
        self.path = Path(path) if path is not None else settings_path()
        self.specs = {spec.key: spec for spec in specs}
        self.paths: dict[str, str] = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.paths = {k: v for k, v in data.items() if isinstance(v, str)}
        except (OSError, ValueError):
            pass

    def _candidates(self, spec: SoftwareSpec):
        bundled = bundled_program_roots() or (Path(__file__).resolve().parent,)
        names = _names(spec)
        ffmpeg = self.resolve("ffmpeg") if spec.key == "ffprobe" and "ffmpeg" in self.specs else None
        if ffmpeg and self.paths.get("ffmpeg"):
            for name in names:
                yield ffmpeg.with_name(name), "common"
        for root in dict.fromkeys((*bundled, Path(sys.executable).absolute().parent)):
            for name in names:
                yield root / name, "bundled" if root in bundled else "common"
        if ffmpeg:
            for name in names:
                yield ffmpeg.with_name(name), "common"
        for env in _ENV.get(spec.key, ()):
            if (value := os.environ.get(env)) and (path := _absolute(value)):
                yield _manual_path(str(path), spec), "system"
        # Restrict the lookup to the explicit PATH; Windows shutil.which on
        # older Python versions can add the process working directory.
        for name in names:
            for directory in os.get_exec_path():
                if directory and (root := _absolute(directory)):
                    yield root / name, "system"
        for candidate in spec.candidates:
            yield Path(candidate), "common"
        if sys.platform == "win32":
            for candidate in _windows_common(spec):
                yield candidate, "common"
            for candidate in _windows_registry(spec):
                yield candidate, "system"
        elif sys.platform == "darwin":
            for candidate in _mac_common(spec):
                yield candidate, "common"

    def locate(self, key: str) -> SoftwareLocation:
        spec = self.specs[key]
        if selected := self.paths.get(key):
            try:
                path = _manual_path(selected, spec)
                if _valid_executable(path, spec, manual=True):
                    named = path.name.casefold() in {name.casefold() for name in _names(spec)}
                    return SoftwareLocation(path.absolute(), "manual",
                                            recognized=named or Path(selected).suffix.casefold() == ".app")
                issue = "invalid_selection" if path.exists() else "missing_selection"
                return SoftwareLocation(path, "manual", issue)
            except (OSError, ValueError, RuntimeError):
                return SoftwareLocation(Path(selected), "manual", "invalid_selection")
        seen = set()
        for candidate, source in self._candidates(spec):
            if candidate in seen:
                continue
            seen.add(candidate)
            if _valid_executable(candidate, spec):
                return SoftwareLocation(candidate, source)
        return SoftwareLocation(None, "missing", "not_found")

    def resolve(self, key: str) -> Path | None:
        location = self.locate(key)
        return location.path if location.issue is None else None

    def save(self, key: str, path: str) -> None:
        self.save_many({key: path})

    def save_many(self, paths: dict[str, str]) -> None:
        updated = dict(self.paths)
        for key, value in paths.items():
            if key not in self.specs:
                raise ValueError(f"未知软件：{key}")
            if value == updated.get(key, ""):
                continue
            if value and not _valid_executable(_manual_path(value, self.specs[key]), self.specs[key], manual=True):
                raise ValueError(f"请选择有效的 {self.specs[key].title} 程序文件")
            updated[key] = value
        if updated == self.paths:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", encoding="utf-8", prefix="software-", suffix=".tmp",
                                dir=self.path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(updated, stream, ensure_ascii=False, indent=2)
                stream.close()
                temporary.replace(self.path)
            finally:
                temporary.unlink(missing_ok=True)
        self.paths = updated
