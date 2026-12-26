"""Window-free external software discovery shared by desktop and CLI."""
from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SoftwareSpec:
    key: str
    title: str
    executables: tuple[str, ...]
    candidates: tuple[str, ...] = ()


SOFTWARE = (
    SoftwareSpec("siril", "Siril CLI", ("siril-cli",), (r"C:\Program Files\Siril\bin\siril-cli.exe", r"C:\Program Files\Siril\siril-cli.exe", "/Applications/Siril.app/Contents/MacOS/siril-cli")),
    SoftwareSpec("ptgui", "PTGui", ("PTGui", "ptgui"), (r"C:\Program Files\PTGui\PTGui.exe", "/Applications/PTGui Pro.app/Contents/MacOS/PTGui Pro")),
    SoftwareSpec("ffmpeg", "FFmpeg", ("ffmpeg",)),
)


def settings_path() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", str(Path.home())))
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    return root / "MeteorStudio" / "software.json"


class SoftwareRegistry:
    def __init__(self, path: Path | None = None, specs=SOFTWARE):
        self.path = path or settings_path()
        self.specs = {spec.key: spec for spec in specs}
        self.paths = {}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.paths = {k: v for k, v in data.items() if isinstance(v, str)}
        except (OSError, ValueError):
            pass

    def resolve(self, key: str) -> Path | None:
        spec = self.specs[key]
        # A broken explicit selection must be repaired, not silently replaced.
        if self.paths.get(key):
            selected = Path(self.paths[key])
            return selected if selected.is_file() else None
        bundled = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
        candidates = [bundled / (name + (".exe" if sys.platform == "win32" else ""))
                      for name in spec.executables]
        candidates += [Path(value) for value in spec.candidates]
        candidates += [Path(value) for name in spec.executables
                       if (value := shutil.which(name))]
        return next((candidate for candidate in candidates if candidate.is_file()), None)

    def save(self, key: str, path: str) -> None:
        if key not in self.specs:
            raise ValueError(f"未知软件：{key}")
        if path and not Path(path).is_file():
            raise ValueError("请选择有效的程序文件")
        updated = dict(self.paths, **{key: path})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.path)
        self.paths = updated
