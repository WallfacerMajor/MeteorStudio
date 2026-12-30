"""Plan video export figures and inspect finished files without decoding frames."""
from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
from math import floor, isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Lock


AUDIO_BITRATE = 256_000
_SAMPLE_CACHE = OrderedDict()
_SAMPLE_LOCK = Lock()


def _number(value, cast=float):
    try:
        number = cast(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if isfinite(number) and number > 0 else None


def _fraction(value):
    try:
        return _number(float(Fraction(value)))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError):
        return None


def _stream_duration(stream):
    duration = _number(stream.get("duration"))
    if duration is not None:
        return duration
    ticks, scale = _number(stream.get("duration_ts")), _fraction(stream.get("time_base"))
    return ticks * scale if ticks and scale else None


def _start_time(stream):
    try:
        value = float(stream.get("start_time"))
        return value if isfinite(value) else None
    except (ValueError, TypeError):
        return None


def probe_video_export_source(path) -> dict:
    """Read the container and stream headers once. Unknown fields stay absent."""
    from video_keyframes import probe_json
    from video_meteor_core import ffprobe_executable

    path = Path(path)
    result = {"size_bytes": path.stat().st_size, "has_audio": None}
    executable = ffprobe_executable()
    if not executable:
        return result
    try:
        data = probe_json(executable, path, "-show_streams", "-show_format")
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return result
    streams = data.get("streams", ())
    video = next((row for row in streams if row.get("codec_type") == "video" and
                  not row.get("disposition", {}).get("attached_pic")), {})
    container = data.get("format") or {}
    audio = [row for row in streams if row.get("codec_type") == "audio"]
    result.update(
        has_audio=bool(audio), duration_seconds=_stream_duration(video) or _number(container.get("duration")),
        width=_number(video.get("width"), int), height=_number(video.get("height"), int),
        fps=_fraction(video.get("avg_frame_rate")) or _fraction(video.get("r_frame_rate")),
        frames=_number(video.get("nb_frames"), int), video_codec=video.get("codec_name"),
        video_bitrate=_number(video.get("bit_rate"), int),
        video_start_seconds=_start_time(video), container_start_seconds=_start_time(container),
        audio_streams=[{"codec": stream.get("codec_name"), "channels": _number(stream.get("channels"), int),
                        "bitrate": _number(stream.get("bit_rate"), int),
                        "sample_rate": _number(stream.get("sample_rate"), int)}
                       for stream in audio],
    )
    return result


def _uniform(rows, key):
    if not rows:
        return None
    value = rows[0].get(key)
    return value if all(row.get(key) == value for row in rows) else None


def _total(rows, key):
    values = [row.get(key) for row in rows]
    return sum(values) if values and all(value is not None for value in values) else None


def _summary(rows, note):
    duration = _total(rows, "duration_seconds")
    bitrate = _uniform(rows, "video_bitrate")
    if bitrate is None and duration and all(row.get("video_bitrate") for row in rows):
        bitrate = round(sum(row["video_bitrate"] * row["duration_seconds"] for row in rows) / duration)
    return {
        "size_bytes": _total(rows, "size_bytes"), "duration_seconds": duration, "video_bitrate": bitrate,
        **{key: _uniform(rows, key) for key in ("width", "height", "fps", "video_codec", "encoder", "audio")},
        "segments": rows, "note": note,
    }


def _audio_caption(streams):
    if not streams:
        return "无音频"
    values = []
    for stream in streams:
        codec = (stream.get("codec") or "音频").upper()
        channels = stream.get("channels")
        values.append(f"{codec} · {channels} 声道" if channels else codec)
    return " / ".join(values)


def actual_video_outputs(paths) -> dict:
    """Probe each completed MP4 once and return per-file figures and totals."""
    rows = []
    for value in paths:
        path = Path(value)
        try:
            row = probe_video_export_source(path)
        except OSError:
            row = {"has_audio": None}
        caption = _audio_caption(row.get("audio_streams", [])) if row["has_audio"] is not None else None
        rows.append({**row, "name": path.name, "path": str(path), "audio": caption})
    note = ("根据成片文件读取" if all(row.get("video_codec") for row in rows)
            else "文件大小按成片读取，部分视频信息未能读取")
    return _summary(rows, note)


def _timelapse_same_frames(state, info):
    """Use marked activity as a projection until render extracts the layers."""
    rows = []
    for row in state["scan"].get("candidates", []):
        strokes = [stroke for stroke in row.get("strokes", []) if not stroke.get("erase")]
        if not row.get("accepted") or not (row.get("lines") or strokes):
            continue
        earliest = min([0, *(int(stroke.get("frame_offset", 0)) for stroke in strokes)])
        latest = max([0, *(int(stroke.get("frame_offset", 0)) for stroke in strokes)])
        start = max(0, row["frame"] + earliest)
        end = min(info.frames, max(row.get("last_frame", row["frame"]), row["frame"] + latest) + 1)
        if end > start:
            rows.append((row["frame"], start, end))
    if not rows:
        return None
    longest = max(end - start for _, start, end in rows)
    one_second = max(1, round(info.fps))
    if state.get("background") == "fixed":
        return longest + one_second
    wanted = state.get("base_frame")
    base = next((start for frame, start, _ in rows if frame == wanted), min(row[1] for row in rows))
    return min(info.frames, base + max(one_second, longest)) - max(0, base - round(.5 * info.fps))


def _planned_frames(snapshot, output_kind, info):
    plan = snapshot.get("output_plan") or {}
    if plan.get("output_frames"):
        return plan["output_frames"], ""
    state = snapshot["state"]
    if output_kind == "retime":
        from studio_qt.live_video_review import intervals_for_export
        from video_intervals import interval_output_frames

        transition = state["transition"] / 10
        curve = state.get("transition_curve", "smooth")
        frames = sum(interval_output_frames(item, info.fps, transition, curve)
                     for item in intervals_for_export(state, info))
        return frames, ""
    if output_kind == "dynamic":
        speed = min(4., max(.05, state["background_speed"] / 100))
        return floor((info.frames - 1) / speed) + 1, ""
    if output_kind == "same":
        return _timelapse_same_frames(state, info), "时长按已标记片段预计，实际以渲染取得的流星亮度层为准"
    return None, ""


def _planned_durations(snapshot, output_kind, options, info):
    if output_kind not in ("clips", "collection"):
        frames, note = _planned_frames(snapshot, output_kind, info)
        return [frames / info.fps if frames is not None else None], note
    if options.get("keyframe_copy"):
        cuts = options.get("keyframe_cuts") or {}
        if isinstance(cuts, dict):
            cuts = cuts.get(output_kind)
        if cuts:
            durations = [item.end - item.start for item in cuts]
            return ([sum(durations)] if output_kind == "collection" else durations,
                    "按已验证的原片关键帧切点计算时长")
    from video_export_names import video_output_clip_ranges

    ranges = video_output_clip_ranges(snapshot, output_kind, options)
    durations = [(end - start) / info.fps for start, end in ranges]
    return ([sum(durations)] if output_kind == "collection" and durations else durations, "")


def _encoded_audio(media, options, output_kind, copying):
    if not options.get("include_audio"):
        return "无音频", 0
    if media.get("has_audio") is None:
        return None, None
    streams = media.get("audio_streams", [])
    if not streams:
        return "无音频", 0
    if output_kind not in ("clips", "collection"):
        streams = streams[:1]
    bits = [stream.get("bitrate") if copying and stream.get("codec") == "aac" else AUDIO_BITRATE
            for stream in streams]
    caption = _audio_caption([{**stream, "codec": "aac"} for stream in streams])
    return caption, sum(bits) if all(value is not None for value in bits) else None


def estimate_video_export(snapshot, output_kind, options) -> dict:
    """Calculate figures for the chosen type without opening or decoding a file."""
    from video_encoding import output_dimensions
    from video_export_names import video_output_names
    from video_meteor_core import ENCODING_QUALITIES, VideoInfo

    info = VideoInfo(**snapshot["info"])
    media = snapshot.get("source_media") or {}
    copying = bool(options.get("keyframe_copy") and output_kind in ("clips", "collection") and
                   options.get("resolution") is None)
    durations, timing_note = _planned_durations(snapshot, output_kind, {**options, "keyframe_copy": copying}, info)
    names = video_output_names(snapshot, output_kind, options)
    quality = options.get("quality", snapshot["state"].get("quality", 0))
    if isinstance(quality, int):
        quality = ENCODING_QUALITIES[quality]
    if copying:
        width, height = info.width, info.height
        video_codec, bitrate = media.get("video_codec"), media.get("video_bitrate")
        rate_note = "源视频平均码率用于估算大小，实际大小取决于各段内容"
    else:
        width, height = output_dimensions(info.width, info.height, options.get("resolution"))
        video_codec = "h264"
        bitrate = max(2_000_000, info.bitrate) if quality == ENCODING_QUALITIES[0] and info.bitrate > 0 else None
        if bitrate:
            rate_note = "按编码目标码率估算大小，实际为可变码率"
        else:
            quality_index = ENCODING_QUALITIES.index(quality)
            bitrate = (options.get("sample_bitrates") or {}).get(quality_index)
            rate_note = ("根据短原片片段试编码估算，成片内容会改变码率和大小"
                         if bitrate else "自动码率，取样可估")
    audio, audio_bitrate = _encoded_audio(media, options, output_kind, copying)
    bitrate_total = bitrate + audio_bitrate if bitrate is not None and audio_bitrate is not None else None
    rows = []
    for name, duration in zip(names, durations):
        rows.append({"name": name, "duration_seconds": duration, "video_bitrate": bitrate,
                     "size_bytes": round(duration * bitrate_total / 8) if duration is not None and
                     bitrate_total is not None else None,
                     "width": width, "height": height, "fps": media.get("fps") or info.fps if copying else info.fps,
                     "video_codec": video_codec, "audio": audio,
                     "encoder": "直切" if copying else "NVENC" if options.get("nvenc") else "x264"})
    return _summary(rows, "。".join(part for part in (timing_note, rate_note) if part))


def _sample_windows(snapshot, output_kind, options, info):
    if output_kind in ("clips", "collection"):
        from video_export_names import video_output_clip_ranges

        ranges = video_output_clip_ranges(snapshot, output_kind, options)
    else:
        plan = snapshot.get("output_plan") or {}
        ranges = [(plan.get("source_start", 0), plan.get("source_end", info.frames))]
    width = max(1, min(48, round(info.fps * .8)))
    if len(ranges) == 1:
        start, end = ranges[0]
        windows = [(max(start, min(end - width, center - width // 2)), min(width, end - start))
                   for center in (start + round((end - start) * part) for part in (.18, .5, .82))]
    else:
        representatives = sorted({0, len(ranges) // 2, len(ranges) - 1}) if ranges else ()
        windows = [(start + max(0, (end - start - width) // 2), min(width, end - start))
                   for start, end in (ranges[index] for index in representatives)]
    return tuple(dict.fromkeys(windows))


def _run_sample(command, cancel_event):
    from video_meteor_core import ffmpeg_subprocess_options

    with TemporaryFile() as errors:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors,
                                   **ffmpeg_subprocess_options(command[0]))
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError("试编码已取消")
                try:
                    status = process.wait(timeout=.2)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if status:
                errors.seek(0)
                raise RuntimeError("短片段试编码失败：" + errors.read().decode("utf-8", errors="replace").strip())
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def sample_video_export_quality(snapshot, output_kind, options, *, cancel_event=None) -> dict:
    """Explicit short-frame sampling for the variable-rate quality choices."""
    from video_encoding import h264_arguments, output_dimensions, output_size_filters, supports_nvenc
    from video_meteor_core import ENCODING_QUALITIES, VideoInfo, ffmpeg_executable

    if options.get("keyframe_copy"):
        return {}
    source = Path(snapshot["source"]).resolve()
    stat = source.stat()
    info = VideoInfo(**snapshot["info"])
    resolution = options.get("resolution")
    windows = _sample_windows(snapshot, output_kind, options, info)
    ffmpeg = ffmpeg_executable()
    if not ffmpeg or not windows:
        raise ValueError("没有可用于试编码的原片区间")
    wanted_nvenc = bool(options.get("nvenc"))
    preset = "fast" if output_kind in ("clips", "collection") else "medium"
    key = (source, stat.st_size, stat.st_mtime_ns, windows, info.fps, info.width, info.height,
           info.bitrate, resolution, wanted_nvenc, preset, ffmpeg)
    with _SAMPLE_LOCK:
        if key in _SAMPLE_CACHE:
            _SAMPLE_CACHE.move_to_end(key)
            return dict(_SAMPLE_CACHE[key])
    dims = output_dimensions(info.width, info.height, resolution)
    if wanted_nvenc and not supports_nvenc(ffmpeg, *dims):
        raise RuntimeError("当前分辨率无法使用 NVENC 试编码，可关闭硬件编码后取样")
    filters = output_size_filters(info.width, info.height, resolution)
    result = {}
    with TemporaryDirectory(prefix="meteor-export-sample-") as directory:
        sample = Path(directory) / "sample.mp4"
        for index in (1, 2):
            bits, seconds = 0., 0.
            args = h264_arguments(ENCODING_QUALITIES[index], info.bitrate, wanted_nvenc,
                                  cpu_preset=preset, fps=info.fps)
            for start, frames in windows:
                command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                           "-ss", f"{start / info.fps:.9f}", "-i", str(source), "-map", "0:v:0",
                           "-frames:v", str(frames), "-an"]
                if filters:
                    command += ["-vf", ",".join(filters)]
                _run_sample([*command, *args, str(sample)], cancel_event)
                metrics = probe_video_export_source(sample)
                duration = metrics.get("duration_seconds")
                bitrate = metrics.get("video_bitrate")
                if duration and bitrate:
                    seconds += duration
                    bits += bitrate * duration
            if seconds:
                result[index] = round(bits / seconds)
    if info.bitrate <= 0 and 1 in result:
        result[0] = result[1]
    if not result:
        raise ValueError("试编码已完成，视频码率无法读取")
    with _SAMPLE_LOCK:
        _SAMPLE_CACHE[key] = dict(result)
        while len(_SAMPLE_CACHE) > 12:
            _SAMPLE_CACHE.popitem(last=False)
    return result
