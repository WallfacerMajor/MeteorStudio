# macOS 构建与 DMG 制作

在 Mac 或 GitHub Actions 的 macOS 构建机上运行以下步骤，生成 Qt 工作台和配套 CLI。

## 1. 支持的架构

- Apple Silicon Mac 构建得到 `arm64` 应用。
- Intel Mac 构建得到 `x86_64` 应用。
- 使用原生终端和同架构 Python 3.12。Apple Silicon 构建请使用 `arm64` 终端与 Python。两个版本使用不同的虚拟环境，可分别构建和分发。

## 2. 安装基础环境

推荐先安装 Homebrew，然后执行：

```bash
brew install python@3.12 ffmpeg
```

外部组件可按需安装。

- PTGui Pro：通常位于 `/Applications/PTGui Pro.app`。
- Siril：通常位于 `/Applications/Siril.app`；也可以通过 Homebrew 安装提供 `siril-cli` 的版本。

MeteorStudio 会自动尝试：

- `/Applications/PTGui Pro.app/Contents/MacOS/PTGui Pro`
- `/Applications/Siril.app/Contents/MacOS/siril-cli`
- `PATH` 和 Homebrew 常见位置中的 `siril-cli`、`ffmpeg`、`ffprobe`。

找不到时可在「设置 → 组件」中手动选择。视频功能需要 FFmpeg 与 FFprobe，并要求 FFmpeg 支持 `libx264`。可通过 Homebrew 安装，也可从 [FFmpeg 下载页](https://ffmpeg.org/download.html#build-mac) 获取对应架构的可执行文件。使用星空对齐时需要按所选流程安装 Siril 和 PTGui。StarNet 供暗房星点分离按需使用。

## 3. 获取源码

```bash
git clone https://github.com/WallfacerMajor/MeteorStudio.git
cd MeteorStudio
```

## 4. 从源码启动或生成 APP

以下命令从源码启动 Qt 工作台。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
./run_macos.command
```

以下命令构建 APP。

```bash
chmod +x build_macos.command
./build_macos.command
```

脚本创建架构专用的 `.venv-build-macos-arm64` 或 `.venv-build-macos-x86_64`，安装对应架构的 wheel。桌面与命令行入口位于以下位置。

```text
dist/MeteorStudio.app
dist/MeteorStudio.app/Contents/MacOS/MeteorStudioCLI
```

可用 `METEOR_BUILD_PYTHON=/path/to/python3.12` 指定构建解释器。包内包含 Qt、图片编解码器、推理运行库、仓库已有模型和许可文件。FFmpeg、PTGui、Siril 和 StarNet 通过组件设置使用本机安装。独立的旧版 Tk 缩星工具可从 `experiments/star_reduction_compare/` 单独构建，Qt 暗房使用工作台的原生缩星功能。

## 5. 一键生成 DMG

```bash
chmod +x build_macos_dmg.command create_macos_dmg.command
./build_macos_dmg.command 0.1.0
```

结果示例：

```text
dist/MeteorStudio-0.1.0-arm64.dmg
```

也可以在 APP 已经存在时单独运行：

```bash
./create_macos_dmg.command 0.1.0
```

## 6. 本地构建的打开方式

脚本检查应用的临时签名。首次打开本机构建时：

1. 在 Finder 中右键 `MeteorStudio.app`，选择“打开”。
2. 再次确认“打开”。

如果应用是你本人从本仓库构建并确认可信，也可以执行：

```bash
xattr -dr com.apple.quarantine dist/MeteorStudio.app
open dist/MeteorStudio.app
```

不要对来源不明的应用移除隔离属性。

## 7. Developer ID 签名与公证

面向其他用户发布时，建议准备 Apple Developer Program 的 Developer ID Application 证书。

签名 APP：

```bash
codesign --deep --force --options runtime --timestamp \
  --sign "Developer ID Application: YOUR NAME (TEAMID)" \
  dist/MeteorStudio.app

codesign --verify --deep --strict --verbose=2 dist/MeteorStudio.app
spctl --assess --type execute --verbose=2 dist/MeteorStudio.app
```

保存公证凭据：

```bash
xcrun notarytool store-credentials "MeteorStudio-notary" \
  --apple-id "YOUR_APPLE_ID" \
  --team-id "TEAMID" \
  --password "APP_SPECIFIC_PASSWORD"
```

提交 APP 公证：

```bash
ditto -c -k --keepParent dist/MeteorStudio.app dist/MeteorStudio-notary.zip
xcrun notarytool submit dist/MeteorStudio-notary.zip \
  --keychain-profile "MeteorStudio-notary" --wait
xcrun stapler staple dist/MeteorStudio.app
```

完成后再运行 `create_macos_dmg.command`，并签名 DMG：

```bash
codesign --force --timestamp \
  --sign "Developer ID Application: YOUR NAME (TEAMID)" \
  dist/MeteorStudio-0.1.0-arm64.dmg
```

Apple 不允许在 Windows 上完成有效的 macOS Developer ID 签名和公证。

## 8. 构建验证

```bash
open dist/MeteorStudio.app
file dist/MeteorStudio.app/Contents/MacOS/MeteorStudio
codesign -dv --verbose=4 dist/MeteorStudio.app 2>&1 || true
```

测试脚本使用隔离的合成素材验证打包版。

```bash
python3.12 tools/smoke_release.py dist/MeteorStudio.app/Contents/MacOS/MeteorStudio \
  --cli dist/MeteorStudio.app/Contents/MacOS/MeteorStudioCLI --platform cocoa --external-video
```

脚本启动真实 Cocoa 窗口，切换工作区，导出并读回 16 位 TIFF。CLI 检查筛片模型、合成和 FFmpeg 兼容性。PTGui 授权与渲染、Siril 星点检测和真实相机素材仍需在装有对应组件的 Mac 上验证。

