"""Copy selected original photos and write review evidence without Tk or feedback writes."""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Callable

from screening_selection import confirmed_track_item


def export_selected_originals(
    run_dir: Path,
    selected: list[tuple[Path, dict, str, str]],
    report_header: dict,
    *,
    feedback_path: Path | None = None,
    algorithm_version: str | None = None,
    fallback_preview_size: tuple[int, int] | None = None,
    progress: Callable[[float, str], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> dict | None:
    """Preserve input bytes and candidate provenance in a fresh output directory."""
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise ValueError("输出目录尚未创建")
    sizes = []
    for path, *_ in selected:
        try:
            sizes.append(int(path.stat().st_size))
        except OSError:
            sizes.append(0)
    total = sum(sizes)
    copied = 0
    report = []
    tracks = []
    if progress:
        progress(0, f"准备复制 {len(selected)} 张原始文件，共 {total / (1 << 30):.2f} GiB；不会重新分析或解码")
    for index, (source_path, item_data, decision, decision_source) in enumerate(selected, 1):
        if cancelled and cancelled():
            return None
        destination = run_dir / source_path.name
        if destination.exists() or destination.resolve() == source_path.resolve():
            raise ValueError(f"输出文件已存在：{destination}")
        shutil.copy2(source_path, destination)
        copied += sizes[index - 1]
        track = confirmed_track_item(source_path, destination.name, item_data, fallback_preview_size)
        if track is not None:
            tracks.append(track)
        report.append({**item_data, "copied_to": str(destination),
                       "decision": decision, "decision_source": decision_source})
        if progress:
            progress(index / max(1, len(selected)) * 100,
                     f"正在复制原图 {index}/{len(selected)} · {copied / (1 << 30):.2f}/{total / (1 << 30):.2f} GiB：{source_path.name}")
    tracks_path = run_dir / "confirmed_meteor_tracks.json"
    tracks_path.write_text(json.dumps({"format": "meteor-confirmed-tracks-v1",
        **({"algorithm_version": algorithm_version} if algorithm_version else {}),
        "coordinate_space": "normalized_source_image", "items": tracks},
        ensure_ascii=False, indent=2), encoding="utf-8")
    payload = {**report_header,
               "candidate_feedback_file": str(feedback_path) if feedback_path else None,
               "confirmed_meteor_tracks_file": str(tracks_path),
               "confirmed_meteor_track_count": sum(len(item["tracks"]) for item in tracks),
               "items": report}
    report_path = run_dir / "screening_report.json"
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"report_path": str(report_path), "tracks_path": str(tracks_path),
            "source_paths": [str(path) for path, *_ in selected],
            "copied_paths": [item["copied_to"] for item in report],
            "confirmed_track_count": payload["confirmed_meteor_track_count"]}
