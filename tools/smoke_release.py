"""Run the Qt entry and optional packaged CLI against isolated synthetic fixtures."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def _cli_json(cli, command, payload, root, environment):
    result = subprocess.run([str(cli), "run", command, "--json", json.dumps(payload)], env=environment,
                            cwd=root, capture_output=True, encoding="utf-8", timeout=120)
    if result.returncode:
        raise RuntimeError(f"{command} exited with {result.returncode}\n{result.stdout}\n{result.stderr}")
    return json.loads(result.stdout)["result"]


def _external_video(cli, checks, root, environment):
    for check in checks:
        if check["source"] not in {"system", "common"} or check["status"] not in {"passed", "unverified"}:
            raise RuntimeError(f"External video component could not be found: {check}")
    ffmpeg = shutil.which("ffmpeg", path=environment.get("PATH"))
    ffprobe = shutil.which("ffprobe", path=environment.get("PATH"))
    if not ffmpeg or not ffprobe:
        raise RuntimeError("The check requires FFmpeg and FFprobe on PATH")
    source_dir = root / "video-input"
    source_dir.mkdir()
    source = source_dir / "test.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=s=64x48:r=12",
                    "-frames:v", "12", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)],
                   cwd=root, env=environment, check=True, timeout=30)
    clip = _cli_json(cli, "video.clip", {"video_path": str(source), "output_dir": str(root / "clips"),
                     "ranges": [[2, 9]], "before_seconds": 0, "after_seconds": 0}, root, environment)
    video, = clip["video_paths"]
    probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name,width,height", "-of", "json", video], cwd=root,
                           env=environment, check=True, capture_output=True, encoding="utf-8", timeout=30)
    assert json.loads(probe.stdout)["streams"] == [{"codec_name": "h264", "width": 64, "height": 48}]
    print("External FFmpeg clip export passed (64x48 H.264).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gui", type=Path)
    parser.add_argument("--cli", type=Path)
    parser.add_argument("--platform", help="Expected Qt platform plugin, for example cocoa.")
    parser.add_argument("--external-video", action="store_true", help="Exercise the separately installed FFmpeg pair.")
    args = parser.parse_args()
    gui = args.gui.resolve(strict=True)
    cli = args.cli.resolve(strict=True) if args.cli else None
    with tempfile.TemporaryDirectory(prefix="meteor-release-smoke-") as temporary:
        root = Path(temporary)
        report = root / "gui.json"
        environment = os.environ.copy()
        environment.update(METEOR_QT_SMOKE_PROFILE="release", METEOR_QT_SMOKE_REPORT=str(report),
                           METEOR_QT_AUTOSAVE=str(root / "autosave.json"),
                           METEOR_QT_SETTINGS=str(root / "settings.ini"),
                           METEOR_RUNTIME_LOG=str(root / "runtime.log"))
        command = [sys.executable, str(gui)] if gui.suffix == ".py" else [str(gui)]
        result = subprocess.run(command, env=environment, cwd=root, timeout=120)
        if not report.is_file():
            raise RuntimeError(f"Qt smoke produced no report (exit {result.returncode})")
        smoke = json.loads(report.read_text(encoding="utf-8"))
        print(json.dumps(smoke, ensure_ascii=True), flush=True)
        result.check_returncode()
        if not smoke.get("passed") or (args.platform and smoke["native"]["platform"] != args.platform):
            raise RuntimeError("Qt startup, platform plugin, or TIFF export did not match expectations")

        if cli:
            diagnosis = _cli_json(cli, "components.inspect", {"check": True, "keys": ["screening", "composite", "video"]},
                                  root, environment)
            print(json.dumps(diagnosis, ensure_ascii=True), flush=True)
            checks = {row["key"]: row for row in diagnosis["components"]}
            if any(checks[key]["status"] != "passed" for key in ("screening", "composite")):
                raise RuntimeError("Packaged model or TIFF component check failed")
            if args.external_video:
                _external_video(cli, checks["video"]["checks"], root, environment)
            elif checks["video"]["status"] != "passed" or any(
                    check["source"] != "bundled" for check in checks["video"]["checks"]):
                raise RuntimeError("Packaged FFmpeg component check failed")


if __name__ == "__main__":
    main()
