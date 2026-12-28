"""Plan source-speed stream-copy cuts from presentation timestamps."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path
import subprocess


@dataclass(frozen=True)
class KeyframeCut:
    start: float
    end: float
    seek: float
    packets: int
    first_frame: int


def probe_json(ffprobe, source, *arguments):
    from video_meteor_core import ffmpeg_subprocess_options

    result = subprocess.run([ffprobe, "-v", "error", *arguments, "-of", "json", str(source)],
                            capture_output=True, timeout=45, **ffmpeg_subprocess_options(ffprobe))
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))
    return json.loads(result.stdout)


def _fingerprint(path: Path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=24)
def _streams(ffprobe, path, identity):
    return probe_json(ffprobe, path, "-show_streams")["streams"]


def source_streams(ffprobe, path):
    if not ffprobe:
        return []
    path = Path(path).resolve()
    return _streams(ffprobe, path, _fingerprint(path))


@lru_cache(maxsize=16)
def _sequential_timeline(ffprobe, source, identity, frame_count, fps):
    from video_meteor_core import ffmpeg_subprocess_options

    streams = _streams(ffprobe, source, identity)
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    nominal = Fraction(video.get("r_frame_rate", "0/1"))
    average = Fraction(video.get("avg_frame_rate", "0/1"))
    if (not nominal or nominal != average or abs(float(nominal) - fps) > 1e-5 or
            video.get("start_pts", 0) != 0 or video.get("disposition", {}).get("attached_pic")):
        return None
    steps = 1 / (Fraction(video["time_base"]) * nominal)
    if steps.denominator != 1:
        return None
    command = [ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts,flags",
               "-of", "csv=p=0", str(source)]
    result = subprocess.run(command, capture_output=True, timeout=25, **ffmpeg_subprocess_options(ffprobe))
    if result.returncode:
        return None
    timestamps = []
    keyframes = []
    discarded_preroll = 0
    for row in result.stdout.splitlines():
        if not row:
            continue
        timestamp, flags, *_ = row.split(b",")
        pts = int(timestamp)
        # An edited MP4 may have decoder preroll that is explicitly marked
        # discard and is outside the presentation timeline.
        if pts < 0 and b"D" in flags:
            discarded_preroll += 1
            continue
        if b"D" in flags:
            return None
        timestamps.append(pts)
        if b"K" in flags:
            keyframes.append(pts)
    timestamps.sort()
    if not timestamps or frame_count not in (len(timestamps), len(timestamps) + discarded_preroll) or any(
            pts != index * steps.numerator for index, pts in enumerate(timestamps)):
        return None
    return tuple(sorted(pts // steps.numerator for pts in keyframes))


def verified_sequential_keyframes(ffprobe, source, info) -> tuple[int, ...] | None:
    """Return keyframes for a verified CFR presentation timeline, or None."""
    if not ffprobe:
        return None
    source = Path(source).resolve()
    try:
        return _sequential_timeline(ffprobe, source, _fingerprint(source), info.frames, info.fps)
    except (OSError, ValueError, KeyError, ZeroDivisionError, subprocess.TimeoutExpired):
        return None


def supports_sequential_refinement(ffprobe, source, info):
    """Only replace legacy frame seeks when every packet has the expected CFR PTS."""
    return verified_sequential_keyframes(ffprobe, source, info) is not None


@lru_cache(maxsize=8)
def _keyframe_index(ffprobe, path, identity):
    from video_meteor_core import ffmpeg_subprocess_options

    streams = _streams(ffprobe, path, identity)
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), {})
    if video.get("codec_name") not in ("h264", "hevc"):
        raise ValueError("极速直切支持 H.264 和 HEVC 原片。请为这段视频选择逐帧精确导出。")
    if video.get("disposition", {}).get("attached_pic"):
        raise ValueError("这段视频的首个画面轨是封面，请选择逐帧精确导出。")
    time_base = Fraction(video["time_base"])
    # Demux packet headers once; FFprobe does not decode video frames.
    result = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0",
                             "-show_entries", "packet=pts,duration,flags",
                             "-of", "csv=p=0", str(path)], capture_output=True, timeout=45,
                            **ffmpeg_subprocess_options(ffprobe))
    if result.returncode:
        raise ValueError(result.stderr.decode("utf-8", errors="replace"))
    # A keyframe with leading pictures or display-order overlap is unsafe.
    # Retain only GOP boundaries that truly separate their presentation ranges.
    gops = []
    count = 0
    for row in result.stdout.splitlines():
        fields = row.split(b",")
        if len(fields) < 3:
            continue
        timestamp, duration, flags = fields[:3]
        if timestamp == b"N/A":
            raise ValueError("原片缺少用于极速直切的时间戳，请选择逐帧精确导出。")
        pts = int(timestamp)
        if b"K" in flags and b"D" not in flags:
            gops.append([count, pts, pts, pts, pts])
        if gops:
            current = gops[-1]
            current[2] = min(current[2], pts)
            current[3] = max(current[3], pts)
            current[4] = max(current[4], pts + int(duration if duration != b"N/A" else 0))
        count += 1
    if not gops or gops[0][2] != gops[0][1] or gops[0][0] != 0:
        raise ValueError("原片开头缺少可独立播放的关键帧，请选择逐帧精确导出。")
    origin = gops[0][1]
    boundaries = []
    preceding = origin - 1
    for packet, key, low, high, _ in gops:
        if low == key and preceding < key:
            boundaries.append((float((key - origin) * time_base), packet, float(key * time_base)))
        preceding = max(preceding, high)
    final_time = max(gop[4] for gop in gops)
    if final_time <= preceding:
        final_time = preceding + max(1, round(1 / (float(Fraction(video["avg_frame_rate"])) * time_base)))
    boundaries.append((float((final_time - origin) * time_base), count, float(final_time * time_base)))
    audio = tuple(stream.get("codec_name") for stream in streams if stream.get("codec_type") == "audio")
    return tuple(boundaries), audio


def plan_keyframe_cuts(ffprobe, source, ranges, fps, *, collection=False):
    if not ffprobe:
        raise ValueError("极速直切需要 FFprobe，可在「功能与组件」检查视频工具。")
    source = Path(source).resolve()
    boundaries, audio = _keyframe_index(ffprobe, source, _fingerprint(source))
    packet_boundaries = [row[1] for row in boundaries]
    aligned = []
    for start, end in ranges:
        first = max(0, min(len(boundaries) - 2, bisect_right(packet_boundaries, start) - 1))
        last = min(len(boundaries) - 1, max(first + 1, bisect_left(packet_boundaries, end)))
        if collection and aligned and first <= aligned[-1][1]:
            aligned[-1] = aligned[-1][0], max(aligned[-1][1], last)
        else:
            aligned.append((first, last))
    return (tuple(KeyframeCut(boundaries[first][0], boundaries[last][0], boundaries[first][2],
                              boundaries[last][1] - boundaries[first][1], boundaries[first][1])
                  for first, last in aligned), audio)
