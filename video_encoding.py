"""FFmpeg H.264 encoder settings and a real hardware availability probe."""
from __future__ import annotations

from functools import lru_cache
import subprocess
import sys


class VideoEncoderError(RuntimeError):
    """FFmpeg rejected or stopped encoding the submitted video."""


@lru_cache(maxsize=24)
def supports_nvenc(ffmpeg: str, width: int, height: int) -> bool:
    """Open a real H.264 session and encode at the padded output dimensions."""
    if sys.platform == "darwin" or not ffmpeg or width < 1 or height < 1:
        return False
    from video_meteor_core import ffmpeg_subprocess_options

    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi",
               "-i", f"testsrc=s={width}x{height}:r=1", "-frames:v", "1", "-vf",
               "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "h264_nvenc", "-preset", "p5",
               "-pix_fmt", "yuv420p", "-f", "h264", "-"]
    try:
        probe = subprocess.run(command, capture_output=True, timeout=12,
                               **ffmpeg_subprocess_options(ffmpeg))
        return probe.returncode == 0 and bool(probe.stdout)
    except (OSError, subprocess.TimeoutExpired):
        return False


def h264_arguments(quality: str, source_bitrate: int, nvenc: bool,
                   *, cpu_preset: str, fps: float | None = None) -> list[str]:
    if nvenc:
        arguments = ["-c:v", "h264_nvenc", "-preset", "p5", "-tune", "hq", "-rc", "vbr",
                     "-temporal-aq", "1"]
    else:
        arguments = ["-c:v", "libx264", "-preset", cpu_preset]
        if cpu_preset == "fast":
            arguments += ["-x264-params", "threads=4:lookahead-threads=2:rc-lookahead=20"]
    if fps is not None:
        gop = str(max(1, round(fps)))
        arguments += ["-profile:v", "main", "-bf", "0", "-refs", "1", "-g", gop]
        if not nvenc:
            arguments += ["-keyint_min", gop, "-sc_threshold", "0"]
    if quality == "平衡文件 CRF 18" or quality == "极高质量 CRF 12" or source_bitrate <= 0:
        value = "18" if quality == "平衡文件 CRF 18" else "12"
        arguments += (["-cq", value, "-b:v", "0"] if nvenc else ["-crf", value])
    else:
        target = max(2_000_000, source_bitrate)
        arguments += ["-b:v", str(target), "-maxrate", str(round(target * 1.18)),
                      "-bufsize", str(round(target * 2.0))]
    return arguments + ["-pix_fmt", "yuv420p"]
