#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")"

version="${1:-0.1.0}"
app_path="dist/MeteorStudio.app"
if [[ ! "$version" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ ]]; then
  echo "版本号仅可使用字母、数字、点、下划线和连接号。" >&2
  exit 1
fi

if [[ ! -d "$app_path" ]]; then
  echo "找不到 $app_path，请先运行 ./build_macos.command"
  exit 1
fi

architecture="$(lipo -archs "$app_path/Contents/MacOS/MeteorStudio")"
case "$architecture" in
  arm64|x86_64) ;;
  *) echo "无法确定 APP 的单一架构：$architecture" >&2; exit 1 ;;
esac
dmg_path="dist/MeteorStudio-${version}-${architecture}.dmg"

staging_dir="$(mktemp -d "${TMPDIR:-/tmp}/meteor-studio-dmg.XXXXXX")"
trap 'rm -rf "$staging_dir"' EXIT

ditto "$app_path" "$staging_dir/MeteorStudio.app"
ln -s /Applications "$staging_dir/Applications"
hdiutil create \
  -volname "MeteorStudio" \
  -srcfolder "$staging_dir" \
  -ov \
  -format UDZO \
  "$dmg_path"

echo "完成：$dmg_path"

