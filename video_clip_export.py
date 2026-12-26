"""Frame-bounded source-speed clip and highlight-reel exports."""

from __future__ import annotations

import math
import subprocess
import tempfile
import uuid
from pathlib import Path
from threading import Event
from typing import Callable

from video_intervals import VideoInterval, validate_intervals
from video_meteor_core import (ENCODING_QUALITIES, VideoInfo, ffmpeg_executable,
                          ffmpeg_subprocess_flags)


def clip_ranges(intervals: list[VideoInterval], info: VideoInfo,
                before_seconds: float, after_seconds: float, merge_overlaps: bool = False) -> list[tuple[int, int]]:
    validate_intervals(intervals, info.frames)
    if not all(math.isfinite(value) and value >= 0 for value in (before_seconds, after_seconds)):
        raise ValueError("流星前后保留秒数必须为非负有限值")
    lead = round(before_seconds * info.fps)
    tail = round(after_seconds * info.fps)
    padded = sorted((max(0, item.start - lead), min(info.frames, item.end + tail))
                    for item in intervals if item.kind == "meteor")
    if not merge_overlaps:
        return padded
    merged: list[list[int]] = []
    for start, end in padded:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def selected_clip_ranges(raw_ranges: list[tuple[int, int]], info: VideoInfo,
                         before_seconds: float, after_seconds: float,
                         merge_nearby: bool = True, merge_gap_seconds: float = 1.0,
                         collection: bool = False) -> list[tuple[int, int]]:
    values = (before_seconds, after_seconds, merge_gap_seconds)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("保留秒数与合并间隔必须为非负有限值")
    if any(start < 0 or end > info.frames or start >= end for start, end in raw_ranges):
        raise ValueError("流星区间超出视频范围")
    original = sorted((int(start), int(end)) for start, end in raw_ranges)
    combined: list[list[int]] = []
    for start, end in original:
        if combined and (start <= combined[-1][1] or
                         merge_nearby and (start - combined[-1][1]) / info.fps < merge_gap_seconds):
            combined[-1][1] = max(end, combined[-1][1])
        else:
            combined.append([start, end])
    lead = round(before_seconds * info.fps)
    tail = round(after_seconds * info.fps)
    padded = [(max(0, start - lead), min(info.frames, end + tail)) for start, end in combined]
    if not collection:
        return padded
    unique: list[list[int]] = []
    for start, end in padded:
        if unique and start <= unique[-1][1]:
            unique[-1][1] = max(end, unique[-1][1])
        else:
            unique.append([start, end])
    return [(start, end) for start, end in unique]


def _run(command: list[str], progress: Callable[[float, str], None], percent: float, message: str,
         cancel_event: Event | None = None) -> None:
    process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               creationflags=ffmpeg_subprocess_flags())
    try:
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("任务已取消")
            try:
                _, error = process.communicate(timeout=.5)
                break
            except subprocess.TimeoutExpired:
                progress(percent, message)
    except BaseException:
        process.terminate()
        process.communicate()
        raise
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("任务已取消")
    if process.returncode:
        raise RuntimeError(error.decode("utf-8", errors="replace"))


def _encode_range(ffmpeg: str, source: Path, target: Path, info: VideoInfo,
                  start: int, end: int, quality: str, progress: Callable[[float, str], None],
                  percent: float, message: str, cancel_event: Event | None = None) -> None:
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-threads", "2", "-ss", f"{start / info.fps:.9f}",
               "-i", str(source), "-t", f"{(end-start) / info.fps:.9f}",
               "-map", "0:v:0", "-map", "0:a?", "-threads", "4", "-filter_threads", "2",
               "-c:v", "libx264", "-preset", "fast", "-x264-params", "threads=4:lookahead-threads=2:rc-lookahead=20"]
    if info.width % 2 or info.height % 2:
        command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
    if quality == "平衡文件 CRF 18":
        command += ["-crf", "18"]
    elif quality == "极高质量 CRF 12" or info.bitrate <= 0:
        command += ["-crf", "12"]
    else:
        bitrate = max(2_000_000, info.bitrate)
        command += ["-b:v", str(bitrate), "-maxrate", str(round(bitrate * 1.18)),
                    "-bufsize", str(round(bitrate * 2))]
    # AAC is accepted by MP4, including source videos with PCM audio.
    command += ["-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(target)]
    try:
        _run(command, progress, percent, message, cancel_event)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def export_ranges(source: Path, output_dir: Path, info: VideoInfo,
                  intervals: list[VideoInterval], progress: Callable[[float, str], None],
                  quality: str = ENCODING_QUALITIES[0], before_seconds: float = 2.0,
                  after_seconds: float = 2.0, collection: bool = False,
                  cancel_event: Event | None = None, source_ranges: list[tuple[int, int]] | None = None,
                  merge_nearby: bool = True, merge_gap_seconds: float = 1.0) -> list[Path]:
    ranges = (selected_clip_ranges(source_ranges, info, before_seconds, after_seconds,
                                   merge_nearby, merge_gap_seconds, collection)
              if source_ranges is not None else clip_ranges(intervals, info, before_seconds, after_seconds, collection))
    if not ranges:
        raise ValueError("还没有流星区间")
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("没有找到 FFmpeg")
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        if collection:
            with tempfile.TemporaryDirectory(prefix="meteor_segments_", dir=output_dir) as temporary:
                segments: list[Path] = []
                for index, (start, end) in enumerate(ranges, 1):
                    part = Path(temporary) / f"part_{index:05d}.mp4"
                    _encode_range(ffmpeg, source, part, info, start, end, quality, progress,
                                  (index-1)/len(ranges)*95, f"正在编码合集片段 {index}/{len(ranges)}", cancel_event)
                    segments.append(part)
                    progress(index/len(ranges)*95, f"已编码合集片段 {index}/{len(ranges)}")
                manifest = Path(temporary) / "segments.txt"
                manifest.write_text("".join(f"file '{part.name}'\n" for part in segments), encoding="utf-8")
                target = output_dir / f"{source.stem}_meteor_collection_{uuid.uuid4().hex[:8]}.mp4"
                temporary_target = Path(temporary) / "collection.mp4"
                _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                      "-i", str(manifest), "-c", "copy", "-movflags", "+faststart", str(temporary_target)],
                     progress, 96, "正在合并流星合集", cancel_event)
                temporary_target.rename(target)
                created.append(target)
        else:
            for index, (start, end) in enumerate(ranges, 1):
                target = output_dir / f"{source.stem}_meteor_{index:03d}_{start/info.fps:.3f}s_{uuid.uuid4().hex[:8]}.mp4"
                _encode_range(ffmpeg, source, target, info, start, end, quality, progress,
                              (index-1)/len(ranges)*100, f"正在导出流星片段 {index}/{len(ranges)}", cancel_event)
                created.append(target)
                progress(index/len(ranges)*100, f"已导出流星片段 {index}/{len(ranges)}")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    progress(100, f"已导出 {len(ranges)} 段流星")
    return created
