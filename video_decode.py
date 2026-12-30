"""Bounded, frame-accurate grayscale decoding for video meteor scanning.

NVIDIA decoding is optional. Scaling always happens after downloading NV12 so
the CPU and GPU paths use the same FFmpeg scale/gray filters and pixels.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterator

import cv2
import numpy as np

from video_meteor_core import VideoInfo, ffmpeg_executable, ffmpeg_subprocess_options, ffprobe_executable


DecodeStatus = Callable[[str], None]


def _ffmpeg_command(ffmpeg: str, path: Path, width: int, height: int,
                    start_frame: int, end_frame: int | None, fps: float,
                    kind: str, *, seek_half_frame: bool = False) -> list[str]:
    command = [ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error']
    if kind == 'nvidia':
        command += ['-hwaccel', 'cuda', '-hwaccel_output_format', 'cuda',
                    '-filter_threads', '2']
    else:
        command += ['-threads', str(min(16, max(1, os.cpu_count() or 8))),
                    '-filter_threads', '2']
    if start_frame:
        # For CFR sources, seek between display timestamps. Rounding an exact
        # frame timestamp to FFmpeg's microseconds can otherwise skip it.
        seek = (start_frame - .5 if seek_half_frame else start_frame) / fps
        command += ['-ss', f'{seek:.9f}']
    command += ['-i', str(path), '-an', '-sn']
    filters = f'scale={width}:{height},format=gray'
    if kind == 'nvidia':
        filters = 'hwdownload,format=nv12,' + filters
    command += ['-vf', filters]
    if end_frame is not None:
        command += ['-frames:v', str(end_frame - start_frame)]
    command += ['-f', 'rawvideo', '-pix_fmt', 'gray', '-']
    return command


def _ffmpeg_frames(command: list[str], width: int, height: int,
                   cancel_event, *, verify_complete=None) -> Iterator[np.ndarray]:
    size = width * height
    with tempfile.TemporaryFile() as error_file:
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=error_file,
                                   bufsize=size * 3,
                                   **ffmpeg_subprocess_options(command[0]))
        done = threading.Event()
        watcher = None
        if cancel_event is not None:
            def watch_cancel():
                while not done.wait(0.1):
                    if cancel_event.is_set():
                        if process.poll() is None:
                            process.terminate()
                        return
            watcher = threading.Thread(target=watch_cancel, daemon=True)
            watcher.start()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise RuntimeError('扫描已取消')
                block = process.stdout.read(size)
                if not block:
                    break
                if len(block) != size:
                    raise RuntimeError('视频解码产生了不完整帧')
                # read() owns a new immutable bytes object for each frame. The
                # array keeps it alive while scan windows retain earlier frames;
                # copying it here only adds another full-frame allocation.
                yield np.frombuffer(block, dtype=np.uint8).reshape(height, width)
            code = process.wait()
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('扫描已取消')
            if code != 0:
                error_file.seek(0)
                raise RuntimeError(error_file.read().decode('utf-8', errors='replace')[-1000:])
            if verify_complete is not None:
                error_file.seek(0, os.SEEK_END)
                verify_complete(error_file.tell() == 0)
        finally:
            done.set()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()
            if watcher is not None:
                watcher.join(timeout=1)


def _capture_frames(path: Path, width: int, height: int,
                    start_frame: int, end_frame: int | None,
                    cancel_event) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f'无法打开视频：{path}')
    try:
        # Decode and discard instead of seeking; OpenCV seeking can land on a
        # different B frame than FFmpeg's normal display-order stream.
        index = 0
        while end_frame is None or index < end_frame:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('扫描已取消')
            ok, frame = capture.read()
            if not ok:
                break
            if index >= start_frame:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                yield cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
            index += 1
    finally:
        capture.release()


def iter_segment_frames(path: Path, info: VideoInfo, width: int, height: int,
                        start_frame: int = 0, end_frame: int | None = None,
                        mode: str = 'auto', cancel_event=None,
                        decode_status: DecodeStatus | None = None, *,
                        allow_fallback: bool = True, seek_half_frame: bool = False,
                        verify_complete=None) -> Iterator[np.ndarray]:
    """Yield display-order frames in the half-open ``[start_frame,end_frame)``.

    ``end_frame=None`` reads through EOF, which matters for MOV files whose
    metadata includes initial discard packets. A failed NVDEC stream resumes
    with software decoding at the next output frame. Hybrid callers can
    disable this restart when they already have a continuous CPU decoder.
    """
    path = Path(path)
    if start_frame < 0 or (end_frame is not None and end_frame < start_frame):
        raise ValueError('无效的解码帧范围')
    if end_frame == start_frame:
        return
    if not math.isfinite(info.fps) or info.fps <= 0:
        raise ValueError('无效的视频帧率')
    if mode not in ('auto', 'cpu', 'nvidia'):
        raise ValueError(f'无效的解码模式：{mode}')
    nvidia_unavailable = mode == 'nvidia' and sys.platform == 'darwin'
    if nvidia_unavailable and not allow_fallback:
        raise RuntimeError('macOS 不支持 NVIDIA 显卡解码')
    kind = 'nvidia' if mode == 'nvidia' and not nvidia_unavailable else 'cpu'
    status = 'cpu_fallback' if nvidia_unavailable else kind
    ffmpeg = ffmpeg_executable()
    if ffmpeg is None:
        if mode == 'nvidia' and not allow_fallback:
            raise RuntimeError('找不到用于显卡解码的 FFmpeg')
        if decode_status:
            decode_status('cpu_fallback' if mode == 'nvidia' else 'cpu')
        yield from _capture_frames(path, width, height, start_frame, end_frame, cancel_event)
        return
    delivered = 0
    verify_option = {"verify_complete": verify_complete} if verify_complete is not None else {}
    try:
        command = _ffmpeg_command(ffmpeg, path, width, height, start_frame,
                                  end_frame, info.fps, kind, seek_half_frame=seek_half_frame)
        for frame in _ffmpeg_frames(command, width, height, cancel_event, **verify_option):
            if delivered == 0 and decode_status:
                decode_status(status)
            delivered += 1
            yield frame
        if kind == 'nvidia' and delivered == 0 and info.frames > start_frame:
            raise RuntimeError('显卡解码未产生画面')
        return
    except (OSError, RuntimeError):
        if (kind != 'nvidia' or not allow_fallback or
                (cancel_event is not None and cancel_event.is_set())):
            raise
    if decode_status:
        decode_status('cpu_fallback')
    # Resume in the original output timeline, including when explicit NVIDIA
    # mode is used on video outside the hybrid CFR allowlist.
    command = _ffmpeg_command(ffmpeg, path, width, height, 0, end_frame,
                              info.fps, 'cpu')
    for index, frame in enumerate(_ffmpeg_frames(command, width, height, cancel_event, **verify_option)):
        if index >= start_frame + delivered:
            yield frame


def can_hybrid_decode(path: Path, info: VideoInfo) -> bool:
    """Conservatively identify a CFR H.264 file and usable NVIDIA decoder."""
    if sys.platform == 'darwin':
        return False
    ffmpeg = ffmpeg_executable()
    if ffmpeg is None:
        return False
    ffprobe = ffprobe_executable()
    if ffprobe is None:
        return False
    try:
        probe = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0',
                                '-show_entries',
                                'stream=codec_name,r_frame_rate,avg_frame_rate,nb_frames,start_time',
                                '-of', 'json', str(path)], capture_output=True, text=True,
                               timeout=12, check=True,
                               **ffmpeg_subprocess_options(ffprobe))
        stream = json.loads(probe.stdout)['streams'][0]
        rate = Fraction(stream['r_frame_rate'])
        average = Fraction(stream['avg_frame_rate'])
        if (stream['codec_name'] != 'h264' or rate != average or
                abs(float(rate) - info.fps) > 0.001 or
                int(stream.get('nb_frames') or 0) < 100 or
                not (-0.001 <= float(stream.get('start_time') or 0) <= 0.5)):
            return False
        test = _ffmpeg_command(ffmpeg, Path(path), 64, 36, 0, 1, info.fps, 'nvidia')
        check = subprocess.run(test, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, timeout=12,
                               **ffmpeg_subprocess_options(ffmpeg))
        return check.returncode == 0
    except (OSError, ValueError, ZeroDivisionError, KeyError, IndexError,
            subprocess.SubprocessError):
        return False
