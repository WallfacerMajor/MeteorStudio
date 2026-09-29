#!/bin/zsh
set -euo pipefail

cd "${0:A:h}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "找不到 python3。推荐先执行：brew install python@3.12"
  exit 1
fi

venv_dir=".venv-build-macos"
python3 -m venv "$venv_dir"
python_bin="$venv_dir/bin/python"

"$python_bin" -m pip install --upgrade pip wheel
"$python_bin" -m pip install -r requirements.txt pyinstaller
"$python_bin" app_icon.py
"$python_bin" build_star_reduction.py

args=(
  --noconfirm
  --clean
  --windowed
  --name MeteorStudio
  --icon build/app-icons/nightscape.icns
  --collect-data setuptools._vendor.jaraco.text
  --collect-all ncnn
  --collect-all onnxruntime
  --osx-bundle-identifier com.wallfacemajor.meteorstudio
  --hidden-import background_tasks
  --hidden-import meteor_detection
  --hidden-import meteor_learning
  --hidden-import video_meteor
  --hidden-import alignment_workspace
  --hidden-import ptgui_pipeline
  --hidden-import meteor_screening
  --hidden-import preview_viewer
  --hidden-import gui_interaction_smoke
  --hidden-import editable_composite_smoke
  --hidden-import project_import_smoke
  --hidden-import control_points_workspace
  --hidden-import control_points_smoke
  --hidden-import pretrained_detection
  --hidden-import metdetpy_inference
  --exclude-module torch
  --exclude-module torchvision
  --exclude-module transformers
  --exclude-module triton
  --exclude-module llvmlite
  --exclude-module numba
  --exclude-module onnx
  --exclude-module matplotlib
  --exclude-module timm
  --exclude-module tokenizers
  --add-data "meteor_ranker.json:."
  --add-data "candidate_dataset.npz:."
  --add-data "model_assets:model_assets"
  --add-data "third_party_licenses:third_party_licenses"
  --add-data "docs/PRETRAINED_MODELS.md:docs"
  --add-data "metdetpy_inference.py:third_party_source"
  --add-data "experiments/star_reduction_compare/dist/StarReductionCompare:star_reduction"
)

if command -v ffmpeg >/dev/null 2>&1; then
  args+=(--add-binary "$(command -v ffmpeg):.")
else
  echo "警告：未找到 FFmpeg。图片功能可用，视频导出需要另行安装 FFmpeg。"
fi

"$python_bin" -m PyInstaller "${args[@]}" meteor_composer.py

if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - dist/MeteorStudio.app
fi

echo "完成：dist/MeteorStudio.app ($(uname -m))"
