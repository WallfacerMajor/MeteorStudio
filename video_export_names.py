"""Output filenames and source clip ranges shared by preview and export."""
from __future__ import annotations

from pathlib import Path

from video_meteor_core import VideoInfo


def video_output_clip_ranges(snapshot, output_kind, options):
    from studio_qt.live_video_review import source_ranges
    from video_clip_export import selected_clip_ranges

    info = VideoInfo(**snapshot["info"])
    state = snapshot["state"]
    selected = snapshot.get("clip_ranges")
    collection = output_kind == "collection"
    if selected is not None:
        return selected_clip_ranges(
            selected, info, options.get("clip_before", 0.), options.get("clip_after", 0.),
            merge_nearby=False, collection=collection, keep_separate=not collection)
    return selected_clip_ranges(
        source_ranges(state, info), info, options.get("clip_before", state["before"]),
        options.get("clip_after", state["after"]), state["merge_nearby"], state["merge_gap"], collection)


def video_export_filenames(stem, count):
    stem = str(stem).strip()
    if stem.lower().endswith(".mp4"):
        stem = stem[:-4]
    reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                *(f"LPT{i}" for i in range(1, 10))}
    if (not stem or stem[-1] in ". " or stem.split(".")[0].strip().upper() in reserved or
            any(ord(character) < 32 or character in '<>:"/\\|?*' for character in stem)):
        raise ValueError("请输入有效的文件名，不能含路径、末尾句点或系统保留名称")
    if count == 1:
        return [f"{stem}.mp4"]
    return [f"{stem}_{index:03d}.mp4" for index in range(1, count + 1)]


def video_output_names(snapshot, output_kind, options):
    name = options.get("output_name", Path(snapshot["source"]).stem)
    count = len(video_output_clip_ranges(snapshot, output_kind, options)) if output_kind == "clips" else 1
    return video_export_filenames(name, count)
