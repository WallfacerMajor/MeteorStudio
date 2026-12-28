# -*- mode: python ; coding: utf-8 -*-
"""Build the Qt workbench and headless CLI from the same native environment."""
import os
from pathlib import Path
import shutil
import sys

from PyInstaller.utils.hooks import collect_all, collect_data_files

root = Path(SPECPATH)
sys.path.insert(0, str(root))
from app_icon import build_icons
from build_windows_qt import EXCLUDED_MODULES, HIDDEN_IMPORTS, PROJECT_DATA
from meteor_cli import MODULES as CLI_MODULES

windows = sys.platform == 'win32'
macos = sys.platform == 'darwin'
icons = build_icons(root / 'build' / 'app-icons')
icon = icons / ('nightscape.icns' if macos else 'nightscape.ico')

project_data = [(str(root / source), destination) for source, destination in PROJECT_DATA]
runtime_data = collect_data_files('setuptools._vendor.jaraco.text')
runtime_binaries = []
runtime_imports = []
for runtime in ('ncnn', 'onnxruntime', 'imagecodecs'):
    data, binaries, imports = collect_all(runtime)
    runtime_data.extend(data)
    runtime_binaries.extend(binaries)
    runtime_imports.extend(imports)

if windows:
    # Preserve the independently licensed legacy companion on Windows.
    default_companion = root / 'experiments/star_reduction_compare/dist/StarReductionCompare'
    companion = Path(os.environ.get('METEOR_STAR_COMPONENT_DIR', str(default_companion)))
    if not (companion / 'StarReductionCompare.exe').is_file():
        raise RuntimeError('Build the StarReductionCompare companion first with build_star_reduction.py')
    project_data.append((str(companion), 'star_reduction'))
    ffmpeg = os.environ.get('METEOR_FFMPEG_PATH') or shutil.which('ffmpeg')
    if ffmpeg:
        runtime_binaries.append((ffmpeg, '.'))
        adjacent = Path(ffmpeg).with_name('ffprobe.exe')
        ffprobe = os.environ.get('METEOR_FFPROBE_PATH') or (
            str(adjacent) if adjacent.is_file() else shutil.which('ffprobe'))
        if ffprobe:
            runtime_binaries.append((ffprobe, '.'))

analysis = Analysis(
    [str(root / 'run_studio_qt.py')],
    pathex=[str(root)],
    binaries=runtime_binaries,
    datas=project_data + runtime_data,
    hiddenimports=[*HIDDEN_IMPORTS, *runtime_imports],
    excludes=list(EXCLUDED_MODULES),
)
cli_analysis = Analysis(
    [str(root / 'meteor_cli.py')],
    pathex=[str(root)],
    hiddenimports=[*CLI_MODULES, *runtime_imports],
    excludes=list(EXCLUDED_MODULES),
)

executable_options = dict(exclude_binaries=True, icon=str(icon), upx=False)
if windows:
    executable_options['manifest'] = str(root / 'windows.manifest')

gui = EXE(PYZ(analysis.pure), analysis.scripts, [], name='MeteorStudio', console=False,
          **executable_options)
cli = EXE(PYZ(cli_analysis.pure), cli_analysis.scripts, [], name='MeteorStudioCLI', console=True,
          **executable_options)
distribution = COLLECT(gui, cli, analysis.binaries, analysis.datas,
                       cli_analysis.binaries, cli_analysis.datas, name='MeteorStudio', upx=False)

if macos:
    app = BUNDLE(distribution, name='MeteorStudio.app', icon=str(icon),
                 bundle_identifier='com.wallfacemajor.meteorstudio',
                 info_plist={'NSHighResolutionCapable': True})
