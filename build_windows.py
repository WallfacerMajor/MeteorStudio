"""Reproducible Windows packaging entry point for MeteorStudio."""

from __future__ import annotations

import shutil
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
HIDDEN_IMPORTS = (
    "background_tasks", "meteor_detection", "meteor_learning", "video_meteor", "video_intervals", "video_interval_workspace", "video_scan", "video_decode", "video_metrics", "video_interference", "video_candidate_scoring", "video_candidate_filmstrip", "video_preview_playback", "video_clip_export", "video_interval_smoke",
    "alignment_workspace", "ptgui_pipeline", "meteor_screening",
    "preview_viewer", "gui_interaction_smoke", "editable_composite_smoke",
    "project_import_smoke", "control_points_workspace", "control_points_smoke",
    "pretrained_detection", "metdetpy_inference", "screening_inference_backend",
    "screening_skyseg_process", "meteor_cli", "meteor_cli_common", "output_paths", "software_registry",
    "meteor_cli_color", "meteor_cli_photos", "meteor_cli_video", "meteor_cli_star",
    "meteor_cli_composite", "meteor_cli_alignment", "meteor_cli_screening", "meteor_cli_workflow", "meteor_cli_cache",
)
EXCLUDED_MODULES = (
    "torch", "torchvision", "transformers", "triton", "llvmlite", "numba",
    "onnx", "matplotlib", "timm", "tokenizers",
)


def pyinstaller_arguments(ffmpeg: str | None) -> list[str]:
    arguments = [
        sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
        "--windowed", "--name", "MeteorStudio",
        "--icon", str(ROOT / "build" / "app-icons" / "nightscape.ico"),
        "--manifest", str(ROOT / "windows.manifest"),
        "--collect-data", "setuptools._vendor.jaraco.text",
        "--collect-all", "ncnn",
        "--collect-all", "onnxruntime",
    ]
    for module in HIDDEN_IMPORTS:
        arguments.extend(("--hidden-import", module))
    for module in EXCLUDED_MODULES:
        arguments.extend(("--exclude-module", module))
    arguments.extend((
        "--add-data", "meteor_ranker.json;.",
        "--add-data", "candidate_dataset.npz;.",
        "--add-data", "model_assets;model_assets",
        "--add-data", "third_party_licenses;third_party_licenses",
        "--add-data", "docs/PRETRAINED_MODELS.md;docs",
        "--add-data", "docs/CLI.md;docs",
        "--add-data", "docs/workflows;docs/workflows",
        "--add-data", "metdetpy_inference.py;third_party_source",
        "--add-data", "experiments/star_reduction_compare/dist/StarReductionCompare;star_reduction",
    ))
    if ffmpeg:
        arguments.extend(("--add-binary", f"{ffmpeg};."))
        probe = Path(ffmpeg).with_name('ffprobe' + Path(ffmpeg).suffix)
        if not probe.is_file():
            found = shutil.which('ffprobe')
            probe = Path(found) if found else probe
        if probe.is_file():
            arguments.extend(("--add-binary", f"{probe};."))
    arguments.append("meteor_composer.py")
    return arguments


def dual_pyinstaller_arguments() -> list[str]:
    """Build GUI and console launchers into one shared _internal directory."""
    return [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean",
            str(ROOT / "MeteorStudio.spec")]


def main() -> int:
    if sys.platform != "win32":
        raise SystemExit("build_windows.py 只能在 Windows 上运行")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt", "pyinstaller"],
        cwd=ROOT, check=True,
    )
    ffmpeg = shutil.which("ffmpeg")
    from app_icon import build_icons
    build_icons(ROOT / "build" / "app-icons")
    from build_star_reduction import build
    build()
    if ffmpeg is None:
        print("警告：未找到 FFmpeg，视频导出将要求目标电脑自行安装 FFmpeg。")
    environment = dict(os.environ)
    if ffmpeg:
        environment["METEOR_FFMPEG_PATH"] = ffmpeg
    subprocess.run(dual_pyinstaller_arguments(), cwd=ROOT, env=environment, check=True)
    resource = ROOT / "dist" / "MeteorStudio" / "_internal" / "setuptools" / "_vendor" / "jaraco" / "text" / "Lorem ipsum.txt"
    if not resource.is_file():
        raise RuntimeError(f"打包缺少启动资源：{resource}")
    cli = ROOT / "dist" / "MeteorStudio" / "MeteorStudioCLI.exe"
    if not cli.is_file():
        raise RuntimeError(f"打包缺少命令行入口：{cli}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
