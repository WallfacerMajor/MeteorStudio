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
                               ffmpeg_subprocess_options, ffprobe_executable)
from video_encoding import VideoEncoderError, h264_arguments, output_size_filters, supports_nvenc
from video_keyframes import plan_keyframe_cuts, probe_json, source_streams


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
                         collection: bool = False, *, keep_separate: bool = False) -> list[tuple[int, int]]:
    values = (before_seconds, after_seconds, merge_gap_seconds)
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise ValueError("保留秒数与合并间隔必须为非负有限值")
    if any(start < 0 or end > info.frames or start >= end for start, end in raw_ranges):
        raise ValueError("流星区间超出视频范围")
    original = sorted((int(start), int(end)) for start, end in raw_ranges)
    combined: list[list[int]] = []
    for start, end in original:
        if not keep_separate and combined and (start <= combined[-1][1] or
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
                               **ffmpeg_subprocess_options(command[0]))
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
        raise VideoEncoderError(error.decode("utf-8", errors="replace"))


def _encode_range(ffmpeg: str, source: Path, target: Path, info: VideoInfo,
                  start: int, end: int, quality: str, progress: Callable[[float, str], None],
                  percent: float, message: str, cancel_event: Event | None = None, *,
                  nvenc=False, color_args=(), resolution=None, include_audio=True) -> None:
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-threads", "2", "-ss", f"{start / info.fps:.9f}",
               "-i", str(source), "-t", f"{(end-start) / info.fps:.9f}",
               "-map", "0:v:0", "-threads", "4", "-filter_threads", "2"]
    filters = output_size_filters(info.width, info.height, resolution)
    if filters:
        command += ["-vf", ",".join(filters)]
    command += h264_arguments(quality, info.bitrate, nvenc, cpu_preset="fast")
    # AAC is accepted by MP4, including source videos with PCM audio.
    command += ["-map", "0:a?", "-c:a", "aac", "-b:a", "256k"] if include_audio else ["-an"]
    command += [*color_args, "-movflags", "+faststart", str(target)]
    try:
        _run(command, progress, percent, message, cancel_event)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def _copy_range(ffmpeg, ffprobe, source, target, cut, audio, progress, percent, message, cancel_event):
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
               "-ss", f"{cut.seek:.9f}", "-seek_timestamp", "1", "-i", str(source),
               "-map", "0:v:0", "-c:v", "copy",
               "-t", f"{cut.end - cut.start:.9f}", "-frames:v", str(cut.packets)]
    command += ["-map", "0:a?"] if audio else ["-an"]
    for index, codec in enumerate(audio):
        command += [f"-c:a:{index}", "copy" if codec == "aac" else "aac"]
        if codec != "aac":
            command += [f"-b:a:{index}", "256k"]
    command += ["-movflags", "+faststart", str(target)]
    try:
        _run(command, progress, percent, message, cancel_event)
        streams = probe_json(ffprobe, target, "-select_streams", "v:0", "-show_streams").get("streams", [])
        if not streams or int(streams[0].get("nb_frames", 0)) != cut.packets or abs(
                float(streams[0].get("duration", 0)) - (cut.end - cut.start)) > 0.002:
            raise ValueError("直切结果与预览时间范围不符，请选择逐帧精确导出。")
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def export_ranges(source: Path, output_dir: Path, info: VideoInfo,
                  intervals: list[VideoInterval], progress: Callable[[float, str], None],
                  quality: str = ENCODING_QUALITIES[0], before_seconds: float = 2.0,
                  after_seconds: float = 2.0, collection: bool = False,
                  cancel_event: Event | None = None, source_ranges: list[tuple[int, int]] | None = None,
                  merge_nearby: bool = True, merge_gap_seconds: float = 1.0, *,
                  use_nvenc=False, keyframe_copy=False, expected_cuts=None, keep_separate=False,
                  resolution=None, include_audio=True, filenames=None) -> list[Path]:
    ranges = (selected_clip_ranges(source_ranges, info, before_seconds, after_seconds,
                                   merge_nearby, merge_gap_seconds, collection, keep_separate=keep_separate)
              if source_ranges is not None else clip_ranges(intervals, info, before_seconds, after_seconds, collection))
    if not ranges:
        raise ValueError("还没有流星区间")
    if keyframe_copy and resolution is not None:
        raise ValueError("调整分辨率需要逐帧精确导出")
    if filenames is not None and len(filenames) != (1 if collection else len(ranges)):
        raise ValueError("输出文件名数量与片段数量不符")
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise RuntimeError("没有找到 FFmpeg")
    ffprobe = ffprobe_executable()
    if keyframe_copy:
        cuts, audio = plan_keyframe_cuts(ffprobe, source, ranges, info.fps, collection=collection)
        if not include_audio:
            audio = ()
        if expected_cuts is not None and cuts != expected_cuts:
            raise ValueError("原片关键帧时间已变更，请重新打开导出预览。")
    else:
        cuts = ranges
    nvenc = use_nvenc and not keyframe_copy and supports_nvenc(ffmpeg, info.width, info.height)
    if use_nvenc and not keyframe_copy and not nvenc:
        progress(0, "硬件编码不可用，使用 CPU 编码")
    color_args = []
    if not keyframe_copy:
        try:
            video = next((stream for stream in source_streams(ffprobe, source)
                          if stream.get("codec_type") == "video"), {})
        except (ValueError, OSError, subprocess.TimeoutExpired):
            video = {}
        for field, flag in (("color_space", "-colorspace"), ("color_range", "-color_range"),
                            ("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc")):
            value = video.get(field)
            if value and value not in ("unknown", "reserved"):
                color_args += [flag, value]

    def emit(part, cut, percent, message):
        nonlocal nvenc
        if keyframe_copy:
            _copy_range(ffmpeg, ffprobe, source, part, cut, audio, progress, percent, message, cancel_event)
            return
        try:
            _encode_range(ffmpeg, source, part, info, *cut, quality, progress, percent, message,
                          cancel_event, nvenc=nvenc, color_args=color_args, resolution=resolution,
                          include_audio=include_audio)
        except VideoEncoderError:
            if not nvenc or (cancel_event is not None and cancel_event.is_set()):
                raise
            nvenc = False
            progress(percent, "硬件编码中断，按相同设置重新用 CPU 导出")
            _encode_range(ffmpeg, source, part, info, *cut, quality, progress, percent, message,
                          cancel_event, color_args=color_args, resolution=resolution, include_audio=include_audio)

    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []
    try:
        if collection:
            with tempfile.TemporaryDirectory(prefix="meteor_segments_", dir=output_dir) as temporary:
                segments: list[Path] = []
                for index, cut in enumerate(cuts, 1):
                    part = Path(temporary) / f"part_{index:05d}.mp4"
                    emit(part, cut, (index-1)/len(cuts)*95, f"正在导出合集片段 {index}/{len(cuts)}")
                    segments.append(part)
                    progress(index/len(cuts)*95, f"已导出合集片段 {index}/{len(cuts)}")
                manifest = Path(temporary) / "segments.txt"
                manifest.write_text("".join(f"file '{part.name}'\n" for part in segments), encoding="utf-8")
                name = filenames[0] if filenames is not None else f"{source.stem}_meteor_collection_{uuid.uuid4().hex[:8]}.mp4"
                target = output_dir / name
                temporary_target = Path(temporary) / "collection.mp4"
                _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0",
                      "-i", str(manifest), "-c", "copy", "-movflags", "+faststart", str(temporary_target)],
                     progress, 96, "正在合并流星合集", cancel_event)
                temporary_target.rename(target)
                created.append(target)
        else:
            for index, cut in enumerate(cuts, 1):
                start = cut.start if keyframe_copy else cut[0] / info.fps
                name = (filenames[index - 1] if filenames is not None else
                        f"{source.stem}_meteor_{index:03d}_{start:.3f}s_{uuid.uuid4().hex[:8]}.mp4")
                target = output_dir / name
                emit(target, cut, (index-1)/len(cuts)*100, f"正在导出流星片段 {index}/{len(cuts)}")
                created.append(target)
                progress(index/len(cuts)*100, f"已导出流星片段 {index}/{len(cuts)}")
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    progress(100, f"已导出 {len(cuts)} 段流星")
    return created
