"""Build the Qt workbench as an independent Windows onedir package.

Run from the Python environment that has the workbench dependencies and PyInstaller.
Use --check to verify inputs without building or changing any package directory.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from inference_runtime import local_directml


ROOT = Path(__file__).resolve().parent
APP_ICON_DIRECTORY = ROOT / "studio_qt" / "assets"
APP_ICON_WINDOWS = APP_ICON_DIRECTORY / "meteorstudio.ico"
APP_ICON_MACOS = APP_ICON_DIRECTORY / "meteorstudio.icns"
LEGACY_INTERNAL = ROOT / "dist" / "MeteorStudio" / "_internal"
PACKAGE_NAME = "MeteorStudio"
HIDDEN_IMPORTS = (
    "PySide6.QtSvg",
    "pretrained_detection", "metdetpy_inference", "screening_inference_backend",
    "screening_skyseg_process", "studio_qt.packaged_smoke", "studio_qt.modules.home_module",
    "studio_qt.modules.alignment_module", "studio_qt.modules.darkroom_module", "winter_one_click",
    "experiments.winter_milky_way.winter_ps", "experiments.winter_milky_way.psd_write",
    "experiments.winter_milky_way.linear_winter",
    "studio_qt.modules.live_video_module", "studio_qt.modules.timelapse_video_module",
    "studio_qt.modules.video_base", "studio_qt.video_project", "studio_qt.widgets.video_live_timeline",
    "studio_qt.widgets.video_onset_density", "video_live_same_screen", "video_same_screen_preview",
    "video_meteor_core", "video_timelapse_detection", "video_intervals", "video_clip_export", "video_scan", "video_playback_plan",
    "starpoint_bridge.bridge", "meteor_cli_star", "star_reduction_launcher", "laboratory",
    "light_pollution", "white_balance", "software_registry", "ptgui_pipeline",
)
EXCLUDED_MODULES = (
    "torch", "torchvision", "transformers", "triton", "llvmlite", "numba", "onnx", "matplotlib",
    "timm", "tokenizers", "IPython", "PyQt5", "PyQt6", "PySide2", "pytest", "notebook", "jupyter",
    "jupyterlab", "pandas", "sphinx",
)
PROJECT_DATA = (
    ("meteor_ranker.json", "."), ("candidate_dataset.npz", "."), ("model_assets", "model_assets"),
    ("third_party_licenses", "third_party_licenses"),
    ("docs/PRETRAINED_MODELS.md", "docs"), ("docs/CLI.md", "docs"),
    ("docs/PANORAMA_COMPOSITE.md", "docs"), ("docs/workflows", "docs/workflows"),
    ("metdetpy_inference.py", "third_party_source"),
    ("studio_qt/widgets/checkmark.svg", "studio_qt/widgets"),
    ("studio_qt/widgets/chevron-down.svg", "studio_qt/widgets"),
    ("studio_qt/assets/meteorstudio.png", "studio_qt/assets"),
)


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist-dir", type=Path, default=ROOT / "dist" / "Qt-M2",
                        help="Parent of the new MeteorStudio directory (default: dist/Qt-M2).")
    parser.add_argument("--star-reduction", type=Path,
                        default=os.environ.get("METEOR_QT_STAR_REDUCTION", LEGACY_INTERNAL / "star_reduction"),
                        help="StarReductionCompare directory including its source tree (METEOR_QT_STAR_REDUCTION).")
    parser.add_argument("--ffmpeg", type=Path, default=os.environ.get("METEOR_FFMPEG_PATH", LEGACY_INTERNAL / "ffmpeg.exe"),
                        help="Path to ffmpeg.exe (METEOR_FFMPEG_PATH).")
    parser.add_argument("--ffprobe", type=Path, default=os.environ.get("METEOR_FFPROBE_PATH"),
                        help="Path to ffprobe.exe (METEOR_FFPROBE_PATH, default: beside ffmpeg.exe).")
    parser.add_argument("--check", action="store_true", help="Verify paths and PyInstaller availability only.")
    parser.add_argument("--build-cache", type=Path, help="Keep PyInstaller work and analysis in this directory.")
    return parser.parse_args(argv)


def _validate(star_reduction, ffmpeg, ffprobe, target):
    legacy = LEGACY_INTERNAL.parent.resolve()
    if target == legacy or target.is_relative_to(legacy) or target.exists() or target.is_symlink():
        raise ValueError(f"Output already exists or is within the legacy package: {target}")
    sources = (star_reduction / "source" / name for name in ("COPYING", "app.py", "engine.py"))
    required_files = (star_reduction / "StarReductionCompare.exe", *sources, ffmpeg, ffprobe, APP_ICON_WINDOWS,
                      ROOT / "run_studio_qt.py", ROOT / "windows.manifest", ROOT / "studio_qt" / "__init__.py")
    missing = [path for path in required_files if not path.is_file()]
    missing.extend(ROOT / source for source, _ in PROJECT_DATA if not (ROOT / source).exists())
    if missing:
        raise FileNotFoundError("Missing packaging inputs:\n" + "\n".join(str(path) for path in missing))
    if importlib.util.find_spec("PyInstaller") is None:
        raise RuntimeError("Install PyInstaller in the workbench environment before building.")


def _arguments(stage, icon, star_reduction, ffmpeg, ffprobe, *, directml=False):
    command = [
        sys.executable, "-m", "PyInstaller", "--clean", "--onedir", "--windowed", "--noupx",
        "--name", PACKAGE_NAME, "--distpath", str(stage / "dist"), "--workpath", str(stage / "work"),
        "--specpath", str(stage / "spec"), "--paths", str(ROOT), "--icon", str(icon),
        "--manifest", str(ROOT / "windows.manifest"), "--collect-data", "setuptools._vendor.jaraco.text",
    ]
    for collection in ("ncnn", "onnxruntime", "imagecodecs"):
        command.extend(("--collect-all", collection))
    if directml:
        command.extend(("--copy-metadata", "onnxruntime-directml"))
    for module in HIDDEN_IMPORTS:
        command.extend(("--hidden-import", module))
    for module in EXCLUDED_MODULES:
        command.extend(("--exclude-module", module))
    for source, destination in (*((ROOT / source, dest) for source, dest in PROJECT_DATA),
                                (star_reduction, "star_reduction")):
        command.extend(("--add-data", f"{source}{os.pathsep}{destination}"))
    for executable in (ffmpeg, ffprobe):
        command.extend(("--add-binary", f"{executable}{os.pathsep}."))
    command.append(str(ROOT / "run_studio_qt.py"))
    return command


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _verify_directml_bundle(package, runtime):
    source = runtime / "onnxruntime" / "capi"
    target = package / "_internal" / "onnxruntime" / "capi"
    native = {file.name: _digest(file) for file in source.iterdir()
              if file.suffix.lower() in (".dll", ".pyd")}
    bundled = {file.name: _digest(file) for file in target.iterdir()
               if file.suffix.lower() in (".dll", ".pyd")}
    if bundled != native:
        raise RuntimeError("Packaged ONNX Runtime native files do not match the DirectML distribution.")
    internal = package / "_internal"
    for name in native:
        extras = [file for file in internal.glob(name) if file.parent != target]
        # PyInstaller may copy imported dependencies to the root. Keep them
        # beside their importing module and reject any mixed-ABI duplicate.
        for file in extras:
            if _digest(file) != native[name]:
                raise RuntimeError(f"Conflicting packaged ONNX Runtime library: {file}")
            file.unlink()


def _drop_conda_icu(package, python_prefix):
    packaged = package / "_internal" / "icuuc.dll"
    conda = python_prefix / "Library" / "bin" / "icuuc.dll"
    if (packaged.is_file() and not packaged.is_symlink() and (python_prefix / "conda-meta").is_dir()
            and conda.is_file() and _digest(packaged) == _digest(conda)):
        packaged.unlink()
        print("Removed Conda's ICU from the new Qt package so Qt can use the Windows system ICU.")


def _build_environment(stage, directml=None):
    bootstrap = stage / "bootstrap"
    bootstrap.mkdir(exist_ok=True)
    shutil.copyfile(ROOT / "studio_qt" / "__init__.py", bootstrap / "sitecustomize.py")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(filter(None, (
        str(bootstrap), str(directml) if directml else None, environment.get("PYTHONPATH"))))
    environment["PYINSTALLER_CONFIG_DIR"] = str(stage / "pyinstaller-cache")
    return environment


def main(argv=None):
    args = _parse_args(argv)
    if sys.platform != "win32":
        raise SystemExit("build_windows_qt.py requires Windows.")
    target = args.dist_dir.expanduser().resolve() / PACKAGE_NAME
    star_reduction = args.star_reduction.expanduser().resolve()
    ffmpeg = args.ffmpeg.expanduser().resolve()
    ffprobe = (args.ffprobe.expanduser() if args.ffprobe else ffmpeg.with_name("ffprobe.exe")).resolve()
    _validate(star_reduction, ffmpeg, ffprobe, target)
    directml = local_directml(ROOT)
    if args.check:
        print(f"Packaging inputs verified. Output: {target / (PACKAGE_NAME + '.exe')}")
        return 0

    target.parent.mkdir(parents=True, exist_ok=True)
    cache = args.build_cache.expanduser().resolve() if args.build_cache else None
    if cache is not None:
        if cache.is_relative_to(target) or target.is_relative_to(cache):
            raise ValueError("The build cache and installed package directory must be separate.")
        cache.mkdir(parents=True, exist_ok=True)
    stage_context = nullcontext(cache) if cache is not None else tempfile.TemporaryDirectory(
        prefix=".qt-build-", dir=target.parent)
    with stage_context as temporary:
        stage = Path(temporary)
        environment = _build_environment(stage, directml)
        command = _arguments(stage, APP_ICON_WINDOWS, star_reduction, ffmpeg, ffprobe, directml=bool(directml))
        if cache is not None:
            command.remove("--clean")
        subprocess.run(command, cwd=ROOT, env=environment, check=True)
        package = stage / "dist" / PACKAGE_NAME
        executable = package / f"{PACKAGE_NAME}.exe"
        if not executable.is_file():
            raise RuntimeError(f"PyInstaller did not produce the expected executable: {executable}")
        _drop_conda_icu(package, Path(sys.prefix))
        if directml:
            _verify_directml_bundle(package, directml)
        package.rename(target)
        # tempfile.TemporaryDirectory sets a restrictive owner-only DACL on
        # Python 3.12+; re-enable parent ACL inheritance for normal Explorer launch.
        subprocess.run(["icacls", str(target), "/inheritance:e", "/t", "/q"], check=False)
    print(target / f"{PACKAGE_NAME}.exe")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
