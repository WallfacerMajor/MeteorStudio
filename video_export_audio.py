"""Attach original audio to an already-rendered preview or export video stream."""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile

import numpy as np

from video_export_summary import AUDIO_BITRATE, probe_video_export_source
from video_intervals import interval_output_frames, source_positions
from video_meteor_core import ffmpeg_executable, ffmpeg_subprocess_options


_SAMPLE_RATE = 48_000


def retime_audio_positions(intervals, info, transition_seconds=1.0, transition_curve="smooth"):
    """Map output frame times to continuous source frame times, including the end."""
    sampled = source_positions(intervals, info.frames, info.fps, transition_seconds, transition_curve)
    anchors = np.empty(len(sampled) + 1, dtype=np.float64)
    anchors[:-1], anchors[-1] = sampled, info.frames
    cursor = 0
    for item in intervals:
        count = interval_output_frames(item, info.fps, transition_seconds, transition_curve)
        if item.kind != "nonmeteor":
            # Video repeats complete frames in protected slow motion. Sound
            # advances through that same source span with continuous samples.
            anchors[cursor:cursor + count] = np.linspace(item.start, item.end, count, endpoint=False)
        cursor += count
    return anchors


def dynamic_audio_positions(info, background_speed):
    """Use the same source playback clock as the unpartitioned dynamic render."""
    speed = min(4., max(.05, float(background_speed)))
    count = math.floor((info.frames - 1) / speed) + 1
    positions = np.arange(count + 1, dtype=np.float64) * speed
    positions[-1] = min(info.frames, positions[-1])
    return positions


def _check_cancel(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("任务已取消")


def _terminate(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=2)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _complete(process, errors, cancel_event):
    while True:
        _check_cancel(cancel_event)
        try:
            status = process.wait(timeout=.2)
            break
        except subprocess.TimeoutExpired:
            continue
    if status:
        errors.seek(0)
        details = errors.read().decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"无法写入原声音轨：{details or status}")


def _run(command, cancel_event):
    with TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors,
                                   **ffmpeg_subprocess_options(command[0]))
        try:
            _complete(process, errors, cancel_event)
        finally:
            _terminate(process)


def _source_input(source, offset):
    return ["-ss", f"{offset:.9f}", "-i", str(source)] if offset > 0 else ["-i", str(source)]


def _mapped_pcm_chunks(path, channels, positions, source_fps, output_fps, samples, cancel_event):
    length = path.stat().st_size // (2 * channels)
    audio = np.memmap(path, dtype="<i2", mode="r", shape=(length, channels)) if length else None
    try:
        for start in range(0, samples, 32768):
            _check_cancel(cancel_event)
            output_samples = np.arange(start, min(samples, start + 32768), dtype=np.float64)
            output_frames = np.minimum(output_samples * (output_fps / _SAMPLE_RATE), len(positions) - 1)
            low = np.minimum(output_frames.astype(np.intp), len(positions) - 2)
            projected = (positions[low] + (positions[low + 1] - positions[low]) * (output_frames - low))
            source_samples = projected * (_SAMPLE_RATE / source_fps)
            first = source_samples.astype(np.intp)
            second = first + 1
            fraction = (source_samples - first)[:, None]
            pixels = np.zeros((len(first), channels), dtype=np.float32)
            if audio is not None:
                a = first < length
                b = second < length
                pixels[a] = audio[first[a]] * (1. - fraction[a])
                pixels[b] += audio[second[b]] * fraction[b]
            yield np.rint(pixels).astype("<i2").tobytes()
    finally:
        if audio is not None:
            # Windows keeps the scratch file open as long as the mapping lives.
            del audio


def _mux_mapped(ffmpeg, source, rendered, output, parent, offset, channels, duration, output_fps,
                info, positions, cancel_event, progress):
    pcm = parent / "original.pcm"
    decoded_seconds = max(0., float(positions[-1]) / info.fps)
    _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
          *_source_input(source, offset), "-map", "0:a:0", "-vn",
          "-af", f"aresample={_SAMPLE_RATE}:async=1:first_pts=0",
          "-t", f"{decoded_seconds:.9f}", "-ac", str(channels), "-f", "s16le", str(pcm)],
         cancel_event)
    samples = round(duration * _SAMPLE_RATE)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(rendered),
               "-f", "s16le", "-ar", str(_SAMPLE_RATE), "-ac", str(channels), "-i", "pipe:0",
               "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
               "-b:a", str(AUDIO_BITRATE), "-movflags", "+faststart", str(output)]
    with TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors,
                                   **ffmpeg_subprocess_options(ffmpeg))
        try:
            total = max(1, math.ceil(samples / 32768))
            for index, data in enumerate(_mapped_pcm_chunks(pcm, channels, positions, info.fps, output_fps,
                                                           samples, cancel_event)):
                try:
                    process.stdin.write(data)
                except BrokenPipeError:
                    break
                if progress is not None and (index % 10 == 0 or index + 1 == total):
                    progress((index + 1) / total * 95, "将原声对齐变速时间线")
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            _complete(process, errors, cancel_event)
        finally:
            _terminate(process)
            if not process.stdin.closed:
                try:
                    process.stdin.close()
                except BrokenPipeError:
                    pass


def mux_video_audio(source, completed_video, output_video, info, *, source_start=0, source_end=None,
                    positions=None, cancel_event=None, progress=None):
    """Remux a source excerpt or a mapped waveform while copying encoded video."""
    source, rendered, target = map(Path, (source, completed_video, output_video))
    _check_cancel(cancel_event)
    if source.resolve() in (rendered.resolve(), target.resolve()):
        raise ValueError("原片不可作为导出的写入位置")
    if target.exists() and target.resolve() != rendered.resolve():
        raise FileExistsError(target)
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        raise ValueError("原声导出需要 FFmpeg")
    media, video = probe_video_export_source(source), probe_video_export_source(rendered)
    if not media.get("has_audio"):
        raise ValueError("原片没有可读取的音轨")
    duration, fps = video.get("duration_seconds"), video.get("fps")
    if not duration or not fps:
        raise ValueError("无法读取成片时长与帧率，不能对齐原声")
    origin = (media.get("video_start_seconds") or 0.) - (media.get("container_start_seconds") or 0.)
    channels = media["audio_streams"][0].get("channels") or 2
    if progress is not None:
        progress(0, "读取原声音轨")
    with TemporaryDirectory(prefix=".audio-", dir=target.parent) as temporary:
        folder = Path(temporary)
        output = folder / "complete.mp4"
        if positions is not None:
            anchors = np.asarray(positions, dtype=np.float64)
            frames = video.get("frames") or round(duration * fps)
            if (anchors.ndim != 1 or len(anchors) != frames + 1 or not np.all(np.isfinite(anchors)) or
                    anchors[0] < 0 or anchors[-1] > info.frames or np.any(anchors[1:] < anchors[:-1])):
                raise ValueError("音频时间映射与成片帧数不一致")
            _mux_mapped(ffmpeg, source, rendered, output, folder, origin, channels, duration, fps,
                        info, anchors, cancel_event, progress)
        else:
            source_end = min(info.frames, source_start + math.ceil(duration * info.fps)) if source_end is None else source_end
            if not 0 <= source_start < source_end <= info.frames:
                raise ValueError("原声的源片起止范围无效")
            trim = (source_end - source_start) / info.fps
            seek = origin + source_start / info.fps
            audio_filter = (f"aresample={_SAMPLE_RATE}:async=1:first_pts=0,atrim=duration={trim:.9f},"
                            f"apad=whole_dur={duration:.9f},atrim=duration={duration:.9f}")
            _run([ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(rendered),
                  *_source_input(source, seek), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                  "-af", audio_filter, "-c:a", "aac", "-b:a", str(AUDIO_BITRATE),
                  "-movflags", "+faststart", str(output)], cancel_event)
        _check_cancel(cancel_event)
        result = probe_video_export_source(output)
        if result.get("has_audio") is not True or result.get("frames") != video.get("frames"):
            raise RuntimeError("原声写入后音轨或视频帧校验失败")
        _check_cancel(cancel_event)
        output.replace(target)
    if progress is not None:
        progress(100, "原声已与视频合并")
    return target
