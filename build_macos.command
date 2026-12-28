#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ "$(uname -s)" != Darwin ]]; then
  echo "请在 macOS 上构建 MeteorStudio.app。" >&2
  exit 1
fi

architecture="$(uname -m)"
if [[ -n "${METEOR_BUILD_PYTHON:-}" ]]; then
  python="$METEOR_BUILD_PYTHON"
elif command -v python3.12 >/dev/null 2>&1; then
  python="$(command -v python3.12)"
else
  echo "找不到 Python 3.12。请先安装，例如 brew install python@3.12。" >&2
  exit 1
fi

if [[ "$("$python" -c 'import platform, sys; print(f"{sys.version_info.major}.{sys.version_info.minor}", platform.machine())')" != "3.12 $architecture" ]]; then
  echo "请使用与构建终端架构 $architecture 一致的 Python 3.12。" >&2
  exit 1
fi

venv_dir=".venv-build-macos-$architecture"
"$python" -m venv "$venv_dir"
python_bin="$venv_dir/bin/python"
"$python_bin" -m pip install --only-binary=:all: -r requirements.txt 'PyInstaller>=6.22,<7'
"$python_bin" -m PyInstaller --noconfirm --clean MeteorStudio.spec

app="dist/MeteorStudio.app"
lipo -verify_arch "$architecture" "$app/Contents/MacOS/MeteorStudio"
lipo -verify_arch "$architecture" "$app/Contents/MacOS/MeteorStudioCLI"
codesign --verify --deep --strict "$app"
echo "完成：$app ($architecture)"
