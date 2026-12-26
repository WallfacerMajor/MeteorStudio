# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import os
import shutil
from PyInstaller.utils.hooks import collect_data_files, collect_all
import sys
sys.path.insert(0, SPECPATH)
from build_windows import HIDDEN_IMPORTS
from app_icon import build_icons
icon_dir = build_icons(Path(SPECPATH) / 'build' / 'app-icons')
star_root = Path(SPECPATH) / 'experiments' / 'star_reduction_compare'
star_binary = Path(os.environ.get('METEOR_STAR_COMPONENT_DIR', str(star_root / 'dist' / 'StarReductionCompare')))
if not star_binary.is_dir():
    raise RuntimeError('Build experiments/star_reduction_compare/StarReductionCompare.spec first')
star_data = [(str(star_binary), 'star_reduction')]
model_data, model_binaries, model_imports = [], [], []
for runtime in ('ncnn', 'onnxruntime'):
    data, binaries, imports = collect_all(runtime)
    model_data.extend(data)
    model_binaries.extend(binaries)
    model_imports.extend(imports)
model_data.extend([
    ('model_assets', 'model_assets'), ('third_party_licenses', 'third_party_licenses'),
    ('docs/PRETRAINED_MODELS.md', 'docs'), ('docs/CLI.md', 'docs'),
    ('docs/workflows', 'docs/workflows'),
    ('metdetpy_inference.py', 'third_party_source'),
])
ffmpeg = os.environ.get('METEOR_FFMPEG_PATH') or shutil.which('ffmpeg')
video_binaries = []
if ffmpeg:
    video_binaries.append((ffmpeg, '.'))
    ffprobe = str(Path(ffmpeg).with_name('ffprobe' + Path(ffmpeg).suffix))
    if Path(ffprobe).is_file():
        video_binaries.append((ffprobe, '.'))


a = Analysis(
    ['meteor_composer.py'],
    pathex=[],
    binaries=video_binaries + model_binaries,
    datas=[('meteor_ranker.json', '.'), ('candidate_dataset.npz', '.')]
          + collect_data_files('setuptools._vendor.jaraco.text') + star_data + model_data,
    hiddenimports=list(HIDDEN_IMPORTS) + model_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'transformers', 'triton', 'llvmlite', 'numba', 'onnx', 'matplotlib', 'timm', 'tokenizers'],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

# Both launchers have their own Python entry point but one collected _internal.
cli_a = Analysis(
    ['meteor_cli.py'],
    pathex=[],
    binaries=[],
    datas=[],
    hiddenimports=list(HIDDEN_IMPORTS) + ['ncnn', 'onnxruntime'] + model_imports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=['torch', 'torchvision', 'transformers', 'triton', 'llvmlite', 'numba',
              'onnx', 'matplotlib', 'timm', 'tokenizers'],
    noarchive=False,
    optimize=0,
)
cli_pyz = PYZ(cli_a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='MeteorStudio',
    icon=str(icon_dir / 'nightscape.ico'),
    manifest=str(Path(SPECPATH) / 'windows.manifest'),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
cli_exe = EXE(
    cli_pyz,
    cli_a.scripts,
    [],
    exclude_binaries=True,
    name='MeteorStudioCLI',
    icon=str(icon_dir / 'nightscape.ico'),
    manifest=str(Path(SPECPATH) / 'windows.manifest'),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    cli_exe,
    a.binaries,
    a.datas,
    cli_a.binaries,
    cli_a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='MeteorStudio',
)
