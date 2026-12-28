"""Personal track feedback, stored and trained locally using explicit labels."""
from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sqlite3

import cv2
import numpy as np

from meteor_track_physics import CORRIDOR_FEATURES, measure_track


_VERSION = 1
_MODES = ("live", "timelapse")
_LABELS = {"meteor": 1, "not_meteor": 0}
_MIN_PER_CLASS = 8
_MIN_SOURCES = 3


def _database():
    from meteor_composer_core import user_model_file_path

    local_dir = os.environ.get("METEOR_TRACK_LEARNING_DIR")
    directory = Path(local_dir) if local_dir else user_model_file_path().parent
    return directory / "video_track_feedback.sqlite3"


def _connect(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    database = sqlite3.connect(path, timeout=10)
    with database:
        database.execute("""CREATE TABLE IF NOT EXISTS feedback_v1 (
                            mode TEXT, id TEXT, source_group TEXT, label INTEGER,
                            features TEXT, PRIMARY KEY (mode, id))""")
        database.execute("""CREATE TABLE IF NOT EXISTS coordinates_v1 (
                            mode TEXT, id TEXT, first_frame INTEGER, last_frame INTEGER,
                            endpoints TEXT, manual INTEGER, PRIMARY KEY (mode, id))""")
        database.execute("CREATE TABLE IF NOT EXISTS models_v1 (mode TEXT PRIMARY KEY, model TEXT)")
    return database


def _mode(mode):
    if mode not in _MODES:
        raise ValueError("视频类型应为 live 或 timelapse")
    return mode


def validate_track(line):
    shape = np.asarray(line, dtype=np.float32)
    if shape.shape != (4,) or not np.isfinite(shape).all() or np.any((shape < 0.) | (shape > 1.)):
        raise ValueError("请提供一条具体轨迹的归一化 [x1, y1, x2, y2]")
    if np.linalg.norm(shape[:2] - shape[2:]) <= .002:
        raise ValueError("请画出流星轨迹的两个不同端点")
    return tuple(sorted((tuple(line[:2]), tuple(line[2:]))))


def _source_id(path):
    """Fingerprint byte-identical copies without rereading hours-long files."""
    path = Path(path)
    block = 65536
    size = path.stat().st_size
    digest = sha256(str(size).encode("ascii"))
    last = max(0, size - block)
    with path.open("rb") as source:
        for offset in sorted({last * part // 6 for part in range(7)}):
            source.seek(offset)
            digest.update(source.read(block))
    return digest.hexdigest()


def source_track_features(path, line, frame, last_frame, mode, clean_path=None):
    """Read only the reviewed geometric corridor and its short time window."""
    from video_meteor_core import probe_video, _resize_proxy, _mean_video_frames

    validate_track(line)
    _mode(mode)
    info = probe_video(Path(path))
    if frame < 0 or frame >= info.frames or not frame <= last_frame < info.frames:
        raise ValueError("轨迹帧号超出视频范围")
    if mode == "live":
        from video_ground_review import measure_live_track

        evidence = measure_live_track(Path(path), line, frame, last_frame, info)
        if not evidence or "vector" not in evidence:
            raise ValueError("实拍轨迹需要可读的短时间窗口和足够长的可见线段")
        return evidence
    first, last = max(0, frame - 1), min(info.frames - 1, frame + 1)
    scale = min(1., 960. / max(info.width, info.height))
    current_index = frame - first
    size = max(320, round(info.width * scale)), max(240, round(info.height * scale))
    capture = cv2.VideoCapture(str(path))
    try:
        if first:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
        frames = []
        for _ in range(first, last + 1):
            ok, image = capture.read()
            if not ok:
                break
            frames.append(_resize_proxy(image, size))
    finally:
        capture.release()
    if current_index >= len(frames) or len(frames) < 2:
        raise ValueError("视频无法读取所选轨迹和相邻帧")
    if clean_path is None:
        reference = _mean_video_frames(frames[0], frames[-1]) if frame > first else frames[-1]
    else:
        clean = cv2.VideoCapture(str(clean_path))
        try:
            if frame:
                clean.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, image = clean.read()
        finally:
            clean.release()
        if not ok:
            raise ValueError("无法读取干净参考视频中的轨迹帧")
        reference = _resize_proxy(image, size)
    frames = [frames[current_index - 1] if current_index else reference, frames[current_index],
              frames[current_index + 1] if current_index + 1 < len(frames) else reference]
    evidence = measure_track(frames, line, reference, current_index=1)
    if evidence is None:
        raise ValueError("轨迹的可见长度不足，无法提取学习样本")
    return evidence


def _features(evidence):
    values = np.asarray(evidence.get("vector", []) if evidence else [], dtype=np.float32)
    if values.shape != (CORRIDOR_FEATURES,) or not np.isfinite(values).all():
        raise ValueError("轨迹缺少可用的时空特征")
    return values


def record_label(path, mode, frame, line, label, *, last_frame=None, evidence=None, clean_path=None,
                 manual=False):
    """Record a verified user action, never an export/auto decision."""
    _mode(mode)
    if label not in _LABELS or (manual and label != "meteor"):
        raise ValueError("只接受明确标记为流星或非流星的具体轨迹")
    geometry = validate_track(line)
    source = _source_id(path)
    frame = int(frame)
    if evidence is None:
        evidence = source_track_features(path, line, frame,
                                         frame if last_frame is None else int(last_frame), mode, clean_path)
    features = _features(evidence)
    key = sha256(json.dumps([source, frame, [[round(float(v), 5) for v in point]
                                            for point in geometry]]).encode("utf-8")).hexdigest()
    with closing(_connect(_database())) as database:
        with database:
            database.execute("INSERT OR REPLACE INTO feedback_v1 VALUES (?, ?, ?, ?, ?)",
                             (mode, key, source, _LABELS[label], json.dumps(features.tolist())))
            database.execute("INSERT OR REPLACE INTO coordinates_v1 VALUES (?, ?, ?, ?, ?, ?)",
                             (mode, key, frame, frame if last_frame is None else int(last_frame),
                              json.dumps(geometry), int(bool(manual))))
    return {"id": key, "label": label, **feedback_status(mode)}


def feedback_status(mode):
    _mode(mode)
    path = _database()
    counts = {}
    source_count = 0
    model = None
    if path.is_file():
        with closing(_connect(path)) as database:
            counts = dict(database.execute("SELECT label, COUNT(*) FROM feedback_v1 WHERE mode=? GROUP BY label",
                                           (mode,)))
            source_count = database.execute("SELECT COUNT(DISTINCT source_group) FROM feedback_v1 WHERE mode=?",
                                            (mode,)).fetchone()[0]
            class_sources = dict(database.execute(
                "SELECT label, COUNT(DISTINCT source_group) FROM feedback_v1 WHERE mode=? GROUP BY label", (mode,)))
            model = database.execute("SELECT model FROM models_v1 WHERE mode=?", (mode,)).fetchone()
    else:
        class_sources = {}
    return {"mode": mode, "positive": counts.get(1, 0), "negative": counts.get(0, 0),
            "sources": source_count, "trained": bool(model),
            "eligible": (all(counts.get(label, 0) >= _MIN_PER_CLASS and class_sources.get(label, 0) >= 2
                             for label in _LABELS.values()) and source_count >= _MIN_SOURCES)}


def _sigmoid(values):
    return 1. / (1. + np.exp(-np.clip(values, -30., 30.)))


def _fit(x, y):
    center = x.mean(axis=0)
    scale = np.maximum(x.std(axis=0), .17)
    values = np.clip((x - center) / scale, -4., 4.)
    counts = np.bincount(y, minlength=2)
    weights = len(y) / (2. * counts[y])
    w, bias = np.zeros(x.shape[1], dtype=np.float64), 0.
    learning_rate = .9 / max(1., float(np.mean(np.sum(values**2, axis=1))) * .25)
    for _ in range(110):
        error = (_sigmoid(values @ w + bias) - y) * weights
        w -= learning_rate * (values.T @ error / len(y) + .075 * w)
        bias -= learning_rate * error.mean()
    return center, scale, w, bias


def _predict(model, features):
    center, scale, weights, bias = model
    return _sigmoid(np.clip((features - center) / scale, -4., 4.) @ weights + bias)


def train_feedback(mode):
    """Train and install one video-mode classifier after held-out source checks."""
    _mode(mode)
    status = feedback_status(mode)
    if not status["eligible"]:
        raise ValueError(f"至少需要 {_MIN_PER_CLASS} 条流星与 {_MIN_PER_CLASS} 条非流星，覆盖至少"
                         f" {_MIN_SOURCES} 个来源视频，每个类别至少来自两个视频")
    with closing(_connect(_database())) as database:
        rows = database.execute("SELECT source_group, label, features FROM feedback_v1 WHERE mode=? ORDER BY id",
                                (mode,)).fetchall()
        groups, labels, features = zip(*rows)
        groups, labels = np.asarray(groups), np.asarray(labels, dtype=np.int32)
        features = np.asarray([json.loads(feature) for feature in features], dtype=np.float64)
        predictions = np.zeros(len(rows))
        for source in np.unique(groups):
            test = groups == source
            predictions[test] = _predict(_fit(features[~test], labels[~test]), features[test])
        recall = float(np.mean(predictions[labels == 1] >= .5))
        specificity = float(np.mean(predictions[labels == 0] < .5))
        metrics = {"recall": round(recall, 4), "specificity": round(specificity, 4),
                   "balanced_accuracy": round((recall + specificity) / 2, 4)}
        if recall < .75 or specificity < .50 or (recall + specificity) / 2 < .65:
            return {**status, "installed": False, "validation": metrics}
        center, scale, weights, bias = _fit(features, labels)
        data = {"version": _VERSION, "center": center.tolist(), "scale": scale.tolist(),
                "weights": weights.tolist(), "bias": float(bias), "validation": metrics}
        with database:
            database.execute("INSERT OR REPLACE INTO models_v1 VALUES (?, ?)", (mode, json.dumps(data)))
    return {**status, "trained": True, "installed": True, "validation": metrics}


def load_model(mode):
    """Missing, incompatible or unreadable personal data gives neutral scoring."""
    path = _database()
    if not path.is_file():
        return None
    try:
        with closing(sqlite3.connect(path, timeout=1)) as database:
            row = database.execute("SELECT model FROM models_v1 WHERE mode=?", (_mode(mode),)).fetchone()
        if row is None:
            return None
        data = json.loads(row[0])
        if data["version"] != _VERSION:
            return None
        arrays = tuple(np.asarray(data[key], dtype=np.float32) for key in ("center", "scale", "weights"))
        if any(values.shape != (CORRIDOR_FEATURES,) or not np.isfinite(values).all() for values in arrays):
            return None
        if np.any(arrays[1] <= 0.) or not math.isfinite(data["bias"]):
            return None
        return (*arrays, float(data["bias"]))
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        return None


def personal_probability(model, evidence):
    if model is None:
        return None
    try:
        return float(_predict(model, _features(evidence)))
    except ValueError:
        return None
