"""Select a single ONNX Runtime provider build before any native import."""
from __future__ import annotations

import importlib.util
import os
import sys
import sysconfig
from pathlib import Path


_DLL_DIRECTORY = None
_NATIVE_FILES = ("DirectML.dll", "onnxruntime.dll", "onnxruntime_providers_shared.dll",
                 "onnxruntime_pybind11_state.pyd")


def native_library_paths(directory: Path) -> list[Path]:
    """Find Python extensions and native dependencies in a runtime directory."""
    return sorted({path for pattern in ("*.pyd", "*.dll", "*.so", "*.so.*", "*.dylib")
                   for path in directory.glob(pattern) if path.is_file()})


def local_directml(root: Path) -> Path | None:
    runtime = root / ".local-inference-runtime" / "dml"
    if not runtime.exists():
        return None
    package = runtime / "onnxruntime"
    if not (package / "__init__.py").is_file() or any(
            not (package / "capi" / name).is_file() for name in _NATIVE_FILES):
        raise ValueError(f"Incomplete DirectML runtime: {runtime}")
    wheels = tuple(runtime.glob("onnxruntime_directml-*.dist-info/WHEEL"))
    interpreter = f"cp{sys.version_info.major}{sys.version_info.minor}"
    abi = f"{interpreter}{getattr(sys, 'abiflags', '')}"
    architecture = sysconfig.get_platform().replace("-", "_").replace(".", "_")
    expected = f"Tag: {interpreter}-{abi}-{architecture}"
    if len(wheels) != 1 or expected not in wheels[0].read_text(encoding="utf-8").splitlines():
        raise ValueError(f"DirectML runtime ABI does not match this Python: {runtime} ({expected})")
    return runtime


def enable_local_directml():
    global _DLL_DIRECTORY
    if sys.platform != "win32" or getattr(sys, "frozen", False) or "onnxruntime" in sys.modules:
        return
    # The presence of the DML runtime DLL identifies the Windows DirectML
    # wheel without importing the CPU wheel and fixing its native ABI in RAM.
    spec = importlib.util.find_spec("onnxruntime")
    if spec and spec.origin and (Path(spec.origin).parent / "capi" / "DirectML.dll").is_file():
        return
    try:
        local = local_directml(Path(__file__).resolve().parent)
        if local:
            _DLL_DIRECTORY = os.add_dll_directory(str(local / "onnxruntime" / "capi"))
            sys.path.insert(0, str(local))
    except (OSError, ValueError):
        # The base runtime remains usable when the optional local copy is gone.
        return
