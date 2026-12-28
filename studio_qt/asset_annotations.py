"""Project display metadata shared by media paths in the Qt workbench."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


FLAG_LABELS = {"none": "无旗标", "flagged": "标记", "rejected": "拒绝"}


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
    flag, rating = data.get("flag"), data.get("rating")
    return {"name": name.strip() if isinstance(name, str) else "",
            "note": note.strip() if isinstance(note, str) else "",
            "flag": flag if isinstance(flag, str) and flag in FLAG_LABELS else "none",
            "rating": rating if type(rating) is int and 0 <= rating <= 5 else 0}


def has_annotation(data: dict) -> bool:
    return bool(data["name"] or data["note"] or data["flag"] != "none" or data["rating"])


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
