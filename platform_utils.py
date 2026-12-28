from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path


def open_folder(path: str | Path) -> Path:
    """Open a directory in the native file manager and return that directory."""
    target = Path(path).expanduser()
    folder = target if target.is_dir() else target.parent
    if not folder.is_dir():
        raise FileNotFoundError(f"文件夹不存在：{folder}")
    if sys.platform == "win32":
        os.startfile(str(folder))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(folder)])
    else:
        subprocess.Popen(["xdg-open", str(folder)])
    return folder


def mac_application_bundle(path: str | Path) -> Path | None:
    """Find the application package containing a macOS executable."""
    for parent in Path(path).absolute().parents:
        if parent.suffix.casefold() == ".app" and (parent / "Contents").is_dir():
            return parent
    return None


def bundled_program_roots() -> tuple[Path, ...]:
    bundle = getattr(sys, "_MEIPASS", None)
    if not getattr(sys, "frozen", False) or not bundle:
        return ()
    roots = (Path(bundle).resolve(),)
    if sys.platform == "darwin" and (app := mac_application_bundle(sys.executable)):
        contents = app / "Contents"
        roots += tuple((contents / name).resolve() for name in ("MacOS", "Resources", "Frameworks"))
    return tuple(dict.fromkeys(roots))


def external_program_environment(executable: str | Path) -> dict[str, str] | None:
    """Keep PyInstaller's private library paths out of third-party POSIX tools."""
    if sys.platform == "win32" or not (roots := bundled_program_roots()):
        return None

    def bundled(value: str | Path) -> bool:
        path = Path(value)
        return path.is_absolute() and any(path.resolve().is_relative_to(root) for root in roots)

    if bundled(executable):
        return None
    env = os.environ.copy()
    if sys.platform != "darwin":
        if original := env.get("LD_LIBRARY_PATH_ORIG"):
            env["LD_LIBRARY_PATH"] = original
        else:
            env.pop("LD_LIBRARY_PATH", None)
    variables = ("PATH", "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH",
                 "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_FALLBACK_FRAMEWORK_PATH")
    for key in variables:
        if key in env:
            paths = [part for part in env[key].split(os.pathsep) if not bundled(part)]
            if any(paths):
                env[key] = os.pathsep.join(paths)
            else:
                env.pop(key)
    return env


def terminate_process_tree(process: subprocess.Popen) -> None:
    """Stop a process launched in its own POSIX session, including child tools."""
    if os.name != "nt":
        try:
            os.killpg(process.pid, signal.SIGKILL)
            return
        except ProcessLookupError:
            pass
    else:
        import psutil

        try:
            parent = psutil.Process(process.pid)
            children = parent.children(recursive=True)
            for child in children:
                child.terminate()
            parent.terminate()
            _, alive = psutil.wait_procs([*children, parent], timeout=2.0)
            for item in alive:
                item.kill()
        except (psutil.Error, OSError):
            pass
    if process.poll() is None:
        process.kill()
