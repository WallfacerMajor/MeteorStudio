"""Project display metadata shared by media paths in the Qt workbench."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


FLAG_LABELS = {"none": "无旗标", "flagged": "选用", "rejected": "拒绝"}
FLAG_SHORTCUTS = {"none": "U", "flagged": "P", "rejected": "X"}
COLOR_LABELS = {"none": "无色", "red": "红色", "yellow": "黄色", "green": "绿色", "blue": "蓝色", "purple": "紫色"}
COLOR_SHORTCUTS = {"red": "6", "yellow": "7", "green": "8", "blue": "9"}
LABEL_COLORS = {"red": "#ff6472", "yellow": "#f4cd5a", "green": "#61d592", "blue": "#62b7ff", "purple": "#c991ff"}


@lru_cache(maxsize=16384)
def asset_path_key(path: str) -> str:
    source = Path(path).expanduser()
    try:
        source = source.resolve()
    except (OSError, RuntimeError):
        source = source.absolute()
    return "media:" + os.path.normcase(str(source))


def normalize_annotation(data) -> dict:
    data = data if isinstance(data, dict) else {}
    name, note = data.get("name"), data.get("note")
    flag, rating, color = data.get("flag"), data.get("rating"), data.get("color")
    name = name.strip() if isinstance(name, str) else ""
    note = note.strip() if isinstance(note, str) else ""
    label = data.get("label")
    if not isinstance(label, str):
        label = " · ".join(" ".join(value.split()) for value in (name, note) if value)
    return {"name": name, "note": note, "label": label.strip(),
            "flag": flag if isinstance(flag, str) and flag in FLAG_LABELS else "none",
            "rating": rating if type(rating) is int and 0 <= rating <= 5 else 0,
            "color": color if isinstance(color, str) and color in COLOR_LABELS else "none"}


def has_annotation(data: dict) -> bool:
    return bool(data["name"] or data["note"] or data["label"] or data["flag"] != "none" or
                data["rating"] or data["color"] != "none")


def project_annotations(data) -> dict:
    if not isinstance(data, dict):
        return {}
    annotations = {}
    for key, record in data.items():
        if isinstance(key, str) and key:
            cleaned = normalize_annotation(record)
            if has_annotation(cleaned):
                annotations[key] = cleaned
    return annotations
