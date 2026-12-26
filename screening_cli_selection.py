"""Revisitable headless review and export of original screening photos."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path


def _source_key(value: str) -> str:
    return os.path.normcase(os.path.abspath(os.path.normpath(value)))


def _review_input(result_file: Path):
    from meteor_screening_core import screening_result_from_json
    if not result_file.is_file():
        raise ValueError(f"筛选结果不存在：{result_file}")
    data = json.loads(result_file.read_text(encoding="utf-8"))
    if data.get("format") not in {"meteor-cli-candidate-probe-v1",
                                  "meteor-screening-results-v1",
                                  "meteor-screening-review-v1"}:
        raise ValueError("不支持的筛选结果格式")
    results = [screening_result_from_json(item) for item in data["results"]]
    paths = {_source_key(item.path): item.path for item in results}
    if len(paths) != len(results):
        raise ValueError("筛选结果含重复照片路径")
    return data, results, paths


def _normalise_keys(values: dict, paths: dict[str, str], label: str) -> dict:
    if not isinstance(values, dict):
        raise ValueError(f"{label} 必须是按照片路径索引的对象")
    normalized = {}
    for raw, value in values.items():
        canonical = paths.get(_source_key(raw)) if isinstance(raw, str) else None
        if canonical is None or canonical in normalized:
            raise ValueError(f"{label} 必须按已知且不重复的照片路径填写")
        normalized[canonical] = value
    return normalized


def select(payload: dict) -> dict:
    from meteor_cli_common import new_output_dir
    from screening_selection import (add_manual_track, candidate_feedback_records, review_candidate_labels,
                                     retained_results, sync_photo_decision_from_candidates)
    from screening_handoff import build_screening_handoff

    result_file = Path(payload["result_path"]).expanduser().resolve()
    data, results, paths = _review_input(result_file)
    decisions = dict(data.get("decisions") or {})
    sources = dict(data.get("decision_sources") or {})
    changes = _normalise_keys(payload.get("decisions") or {}, paths, "decisions")
    if any(
            value not in {"accept", "reject"} for value in changes.values()):
        raise ValueError("decisions 必须按已知照片路径填写 accept/reject")
    for path, value in changes.items():
        decisions[path], sources[path] = value, "manual"
    labels = _normalise_keys(payload.get("candidate_labels") or {}, paths, "candidate_labels")
    manual_tracks = _normalise_keys(payload.get("manual_tracks") or {}, paths, "manual_tracks")
    for result in results:
        entries = labels.get(result.path, {})
        if not isinstance(entries, dict):
            raise ValueError("候选判断必须是按序号索引的对象")
        for key, label in entries.items():
            if not isinstance(key, str) or not key.isdigit():
                raise ValueError("候选序号无效")
            review_candidate_labels(result, [int(key)], label, decisions, sources)
        added = manual_tracks.get(result.path, [])
        if not isinstance(added, list):
            raise ValueError("manual_tracks 中每张照片必须对应轨迹列表")
        for row in added:
            if not isinstance(row, dict) or set(row) != {"start", "end"}:
                raise ValueError("手动轨迹需要 start/end")
            points = []
            for key in ("start", "end"):
                point = row[key]
                if not isinstance(point, list) or len(point) != 2 or any(
                        isinstance(value, bool) or not isinstance(value, (int, float)) or
                        not 0 <= value <= 1 for value in point):
                    raise ValueError("手动轨迹坐标必须是归一化 [x,y]")
                points.append((round(point[0] * (result.analysis_width - 1)),
                               round(point[1] * (result.analysis_height - 1))))
            if min(result.analysis_width, result.analysis_height) <= 1:
                raise ValueError("缺少手动轨迹的分析尺寸")
            if points[0] == points[1]:
                raise ValueError("手动轨迹折算后起点和终点重合")
            add_manual_track(result, points[0], points[1], decisions, sources)
        sync_photo_decision_from_candidates(result, decisions, sources)
    cutoff = payload.get("score_cutoff", 58)
    if isinstance(cutoff, bool) or not isinstance(cutoff, int) or not 0 <= cutoff <= 100:
        raise ValueError("score_cutoff 必须在 0–100 之间")
    selected = retained_results(results, decisions, cutoff)
    folder = new_output_dir(payload["output_dir"],
                            [result_file, *(Path(item.path) for item in results)], "照片选择")
    reviewed = folder / "screening_review.json"
    reviewed.write_text(json.dumps({"format": "meteor-screening-review-v1",
        "source_dir": data.get("source_dir"), "results": [asdict(item) for item in results],
        "decisions": decisions, "decision_sources": sources,
        "score_cutoff": cutoff}, ensure_ascii=False, indent=2), encoding="utf-8")
    handoff = build_screening_handoff(results, decisions, sources, cutoff)
    destination = folder / "screening_handoff.json"
    destination.write_text(json.dumps(handoff, ensure_ascii=False, indent=2), encoding="utf-8")
    feedback = candidate_feedback_records(results, [item.path for item in results])
    feedback_path = folder / "screening_feedback.json" if feedback else None
    if feedback_path is not None:
        feedback_path.write_text(json.dumps(feedback, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_dir": str(folder), "result_path": str(destination),
            "review_path": str(reviewed),
            "feedback_path": str(feedback_path) if feedback_path else None,
            "source_paths": handoff["source_paths"],
            "selected": len(selected),
            "confirmed_tracks": sum(len(item["tracks"]) for item in handoff["confirmed_tracks"]["items"])}


def export_selected(payload: dict) -> dict:
    """Explicitly copy approved original bytes after a completed review."""
    from meteor_cli_common import new_output_dir
    from meteor_screening_core import SCREENING_ALGORITHM_VERSION
    from screening_export import export_selected_originals
    from screening_selection import retained_results
    from screening_handoff import build_screening_handoff

    review_file = Path(payload["review_path"]).expanduser().resolve()
    data, results, _paths = _review_input(review_file)
    if data["format"] != "meteor-screening-review-v1":
        raise ValueError("photo.export_selected 需要 photo.select 的 review_path")
    decisions = data.get("decisions") or {}
    sources = data.get("decision_sources") or {}
    cutoff = int(data["score_cutoff"])
    selected = retained_results(results, decisions, cutoff)
    folder = new_output_dir(payload["output_dir"],
                            [review_file, *(Path(item.path) for item in results)], "照片导出")
    selection = [(Path(item.path), asdict(item), decisions.get(item.path, "accept"),
                  sources.get(item.path, "automatic")) for item in selected]
    feedback_path = review_file.parent / "screening_feedback.json"
    if not feedback_path.is_file():
        feedback_path = None
    report = export_selected_originals(folder, selection, {
        "source_folder": data.get("source_dir"), "internal_score_cutoff": cutoff,
        "selected_count": len(selection),
        "candidate_feedback_count": sum(c.label in {"meteor", "not_meteor"}
                                        for r in results for c in r.candidates),
        "learning_rule": "Only explicitly labeled candidates train the AI; image keep/reject decisions never do.",
    }, feedback_path=feedback_path, algorithm_version=SCREENING_ALGORITHM_VERSION)
    handoff = build_screening_handoff(results, decisions, sources, cutoff)
    handoff_path = folder / "screening_handoff.json"
    handoff_path.write_text(json.dumps(handoff, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_dir": str(folder), "result_path": str(handoff_path),
            "review_path": str(review_file), "report_path": report["report_path"],
            "tracks_path": report["tracks_path"], "source_paths": handoff["source_paths"],
            "copied_paths": report["copied_paths"], "selected": len(selection),
            "confirmed_tracks": report["confirmed_track_count"]}
