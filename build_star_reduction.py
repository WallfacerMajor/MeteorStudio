"""Build the separately licensed laboratory companion on the current platform."""
from pathlib import Path
import shutil
import subprocess
import sys


def build(dist_path=None, work_path=None):
    root = Path(__file__).resolve().parent / 'experiments' / 'star_reduction_compare'
    dist_path = Path(dist_path).resolve() if dist_path is not None else None
    work_path = Path(work_path).resolve() if work_path is not None else None
    command = [sys.executable, '-m', 'PyInstaller', '--noconfirm']
    if dist_path is not None:
        command.extend(('--distpath', str(dist_path)))
    if work_path is not None:
        command.extend(('--workpath', str(work_path)))
    command.append('StarReductionCompare.spec')
    subprocess.run(command, cwd=root, check=True)
    source = (Path(dist_path) if dist_path is not None else root / 'dist') / 'StarReductionCompare' / 'source'
    source.mkdir(parents=True, exist_ok=True)
    for name in ('app.py', 'local_job.py', 'engine.py', 'smoke.py', 'pair_smoke.py', 'streaming_smoke.py', 'test_engine.py', 'StarReductionCompare.spec', 'COPYING', 'THIRD_PARTY.md', 'README.md'):
        shutil.copy2(root / name, source / name)
    shutil.copy2(root.parents[1] / 'runtime_log.py', source / 'runtime_log.py')
    shutil.copy2(root.parents[1] / 'runtime_log_ui.py', source / 'runtime_log_ui.py')


if __name__ == '__main__':
    build()
