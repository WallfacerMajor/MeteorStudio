"""Verify whether an existing editable live-video analysis can be reused."""
from __future__ import annotations

from collections import defaultdict, deque
import hashlib
from functools import lru_cache
from importlib.util import find_spec
import json
import marshal
import os
from pathlib import Path
import sys


_SCHEMA = 1
_DETECTION_MODULES = (
    "video_scan", "video_scan_hybrid", "video_decode", "video_continuous_track",
    "video_track_bridge", "video_interference", "video_metrics", "video_workflow",
    "video_candidate_scoring", "video_ground_review", "video_ground_mask",
    "video_review_windows", "video_timing_refine", "video_meteor_core",
    "sky_sequence", "night_sky", "pretrained_detection", "sky_onnx",
    "video_track_learning", "meteor_track_physics",
)


@lru_cache(maxsize=1)
def _algorithm_signature():
    digest = hashlib.sha256()
    for name in _DETECTION_MODULES:
        spec = find_spec(name)
        if spec is None or not hasattr(spec.loader, "get_code"):
            return None
        code = spec.loader.get_code(name)
        if code is None:
            return None
        digest.update(name.encode())
        # Marshal v2 does not encode process-dependent object reference sharing.
        digest.update(marshal.dumps(code, 2))
    return digest.hexdigest()


def _windows_change_time(stream):
    """Read the real Windows write/change stamp in addition to creation time."""
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class FileBasicInfo(ctypes.Structure):
        _fields_ = [(name, ctypes.c_longlong) for name in ("created", "accessed", "written", "changed")]
        _fields_ += [("attributes", wintypes.DWORD)]

    read_info = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    read_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    read_info.restype = wintypes.BOOL
    info = FileBasicInfo()
    if read_info(msvcrt.get_osfhandle(stream.fileno()), 0, ctypes.byref(info), ctypes.sizeof(info)):
        return info.changed or None
    return None


def _stamp(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _file_identity(path, cancelled):
    source = Path(path).resolve(strict=True)
    with source.open("rb") as stream:
        before = os.fstat(stream.fileno())
        changed = _windows_change_time(stream) if sys.platform == "win32" else before.st_ctime_ns
        if not before.st_ino or not changed:
            # Weak filesystems may not expose change time or an inode. A small
            # sample alone cannot certify that a same-path replacement is unchanged.
            digest = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                if cancelled():
                    raise RuntimeError("扫描已取消")
                digest.update(block)
            digest = digest.hexdigest()
        else:
            digest = hashlib.sha256()
            for offset in (0, before.st_size // 4, before.st_size // 2,
                           before.st_size * 3 // 4, max(0, before.st_size - 4096)):
                stream.seek(offset)
                digest.update(stream.read(4096))
            digest = digest.hexdigest()
        final = os.fstat(stream.fileno())
        if (_stamp(final) != _stamp(before) or _stamp(source.stat())[:4] != _stamp(before)[:4] or
                (sys.platform == "win32" and _windows_change_time(stream) != changed)):
            raise OSError("file changed while checking live scan identity")
    return str(source), _stamp(before), changed, digest


def scan_key(path, info, ignore, mode, mask, cancel=None):
    """Bind one finished scan to the source, its actual mask, and its inputs."""
    import cv2
    import numpy as np
    from pretrained_detection import _ASSETS, backend_signature
    from sky_onnx import model_identity
    from video_ground_mask import ground_exclusion_bitmap
    from video_meteor_core import ffmpeg_executable, ffprobe_executable
    from video_track_learning import load_model

    try:
        cancelled = cancel.is_set if cancel is not None else lambda: False
        if cancelled():
            raise RuntimeError("扫描已取消")
        algorithm = _algorithm_signature()
        if algorithm is None:
            return None
        bitmap = ground_exclusion_bitmap(mask, info.width, info.height)
        sky_model = model_identity()
        personal = load_model("live")
        def dependency(file):
            return _file_identity(file, cancelled) if file is not None and Path(file).is_file() else None

        weights = [dependency(_ASSETS / name) for name in
                   ("manifest.json", "skysegsmall_sim-opt-fp16.param", "skysegsmall_sim-opt-fp16.bin")]
        stamp = (_SCHEMA, algorithm, _file_identity(path, cancelled),
                 (info.width, info.height, info.fps, info.frames),
                 ignore, mode, hashlib.sha256(bitmap).hexdigest() if bitmap is not None else None,
                 backend_signature(), weights, dependency(sky_model[0]) if sky_model is not None else None,
                 [values.tolist() for values in personal[:3]] + [personal[3]] if personal is not None else None,
                 cv2.__version__, np.__version__, dependency(ffmpeg_executable()), dependency(ffprobe_executable()))
        return hashlib.sha256(json.dumps(stamp, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    except (OSError, TypeError, ValueError, ImportError, AttributeError, cv2.error):
        # A missing identity disables reuse, while leaving the existing scan available.
        return None


def reusable_scan(project, key):
    provenance = project.get("qt_scan_detection")
    return (key is not None and isinstance(provenance, dict) and provenance.get("key") == key and
            type(provenance.get("refined")) is bool and project.get("workflow") == "meteor_intervals" and
            isinstance(project.get("info"), dict) and isinstance(project.get("candidates"), list))


def preserve_reviewed_tracks(previous, detected):
    """Keep stable order and preserve judgments and timing for matching detections."""
    def identity(row):
        return (row.get("timing_refinement", {}).get("original_frame", row["frame"]),
                tuple(tuple(line) for line in row.get("lines", ())))

    by_identity = defaultdict(deque)
    for index, row in enumerate(detected):
        by_identity[identity(row)].append(index)
    rows, old_indexes, used = [], {}, set()
    for index, old in enumerate(previous):
        matching = by_identity.get(identity(old))
        match = matching.popleft() if matching else None
        explicit = old.get("decision", "auto") != "auto"
        if match is None and not explicit:
            continue
        if match is not None:
            used.add(match)
        row = old if explicit else detected[match]
        if not explicit:
            review_fields = ("public_track_review", "ground_auto_removed_restore")
            if old.get("timing_refinement"):
                review_fields += ("frame", "last_frame", "thumbnail_frame", "duration_s",
                                  "timing_refinement", "trajectory_group_id")
            row = {**row, **{name: old[name] for name in review_fields if name in old}}
            if row.get("ground_auto_removed_restore"):
                row["accepted"] = False
        old_indexes[index] = len(rows)
        rows.append(row)
    rows.extend(row for index, row in enumerate(detected) if index not in used)
    return rows, old_indexes
