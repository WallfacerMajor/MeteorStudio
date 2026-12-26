"""Tk-free screening decisions, group selection and confirmed track records."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import math
from pathlib import Path
from typing import Mapping


def score_cutoff(sensitivity: int) -> int:
    return max(5, min(95, 100 - int(sensitivity)))


def label_candidates(result, indices, label: str) -> None:
    """Record only explicit trajectory judgments; photo keep is separate."""
    if label not in {"meteor", "not_meteor", ""}:
        raise ValueError("候选标签无效")
    for index in indices:
        if not isinstance(index, int) or not 0 <= index < len(result.candidates):
            raise ValueError("候选序号无效")
        result.candidates[index].label = label


def sync_photo_decision_from_candidates(result, decisions: dict[str, str],
                                        decision_sources: dict[str, str]) -> None:
    """Update only candidate-derived photo decisions, preserving explicit photo review."""
    if decision_sources.get(result.path) == "manual":
        return
    labels = [candidate.label for candidate in result.candidates]
    if "meteor" in labels:
        decisions[result.path], decision_sources[result.path] = "accept", "candidate"
    elif labels and all(label == "not_meteor" for label in labels):
        decisions[result.path], decision_sources[result.path] = "reject", "candidate"
    elif decision_sources.get(result.path) == "candidate":
        decisions.pop(result.path, None)
        decision_sources.pop(result.path, None)


def review_candidate_labels(result, indices, label: str,
                            decisions: dict[str, str],
                            decision_sources: dict[str, str]) -> None:
    """One reusable candidate judgment for a single or selected group of tracks."""
    label_candidates(result, indices, label)
    sync_photo_decision_from_candidates(result, decisions, decision_sources)


def add_manual_track(result, start: tuple[int, int], end: tuple[int, int],
                     decisions: dict[str, str], decision_sources: dict[str, str],
                     *, minimum_length: float = 0) -> int | None:
    """Add an explicit true meteor at analysis-pixel coordinates."""
    if start == end:
        raise ValueError("手动轨迹起点和终点重合")
    if math.hypot(end[0] - start[0], end[1] - start[1]) < minimum_length:
        return None
    from meteor_screening_core import ScreeningCandidate
    result.candidates.append(ScreeningCandidate(
        start, end, 100, legacy_score=100.0, label="meteor", manual=True))
    result.score = max(result.score, 100)
    sync_photo_decision_from_candidates(result, decisions, decision_sources)
    return len(result.candidates) - 1


def remove_candidates(result, indices: set[int], decisions: dict[str, str],
                      decision_sources: dict[str, str]) -> int:
    valid = {index for index in indices if 0 <= index < len(result.candidates)}
    if not valid:
        return 0
    result.candidates[:] = [candidate for index, candidate in enumerate(result.candidates)
                           if index not in valid]
    result.score = max((candidate.score for candidate in result.candidates), default=0)
    sync_photo_decision_from_candidates(result, decisions, decision_sources)
    return len(valid)


def candidate_feedback_records(results: list, paths: list[str]) -> list[dict]:
    """Serialize only explicit candidate labels in the desktop feedback schema."""
    positions = {result.path: index for index, result in enumerate(results)}
    records = []
    for result in results:
        index = positions[result.path]
        neighbors = [str(paths[other]) for other in range(max(0, index - 3),
            min(len(paths), index + 4)) if other != index]
        for candidate_index, candidate in enumerate(result.candidates):
            if candidate.label not in {"meteor", "not_meteor"}:
                continue
            identity = (f"{result.path}|{candidate.start[0]},{candidate.start[1]}|"
                        f"{candidate.end[0]},{candidate.end[1]}")
            records.append({
                "id": identity, "source_path": result.path,
                "neighbor_paths": neighbors, "candidate_index": candidate_index,
                "start": list(candidate.classification_start or candidate.start),
                "end": list(candidate.classification_end or candidate.end),
                "classification_start": (list(candidate.classification_start)
                                         if candidate.classification_start is not None else None),
                "classification_end": (list(candidate.classification_end)
                                       if candidate.classification_end is not None else None),
                "label": 1 if candidate.label == "meteor" else 0,
                "legacy": (float(candidate.features[0]) if candidate.features
                           else float(candidate.legacy_score) / 100.0),
                "features": candidate.features, "manual": bool(candidate.manual),
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            })
    return records


def keeps_photo(result, decisions: Mapping[str, str], cutoff: int) -> bool:
    manual = decisions.get(result.path)
    return manual == "accept" if manual else result.score >= cutoff


def iter_selections(results, decisions: Mapping[str, str], cutoff: int):
    """One frozen cutoff feeds summary, handoff and export workflows."""
    for item in results:
        yield item, keeps_photo(item, decisions, cutoff)


def decision_label(result, decisions: Mapping[str, str], sources: Mapping[str, str],
                   cutoff: int) -> str:
    manual = decisions.get(result.path)
    if sources.get(result.path) == "candidate":
        return "候选保留" if manual == "accept" else "候选排除"
    if manual == "accept":
        return "人工保留"
    if manual == "reject":
        return "人工排除"
    return "自动保留" if result.score >= cutoff else "自动排除"


def retained_results(results, decisions: Mapping[str, str], cutoff: int):
    return [item for item, keep in iter_selections(results, decisions, cutoff) if keep]


@dataclass(frozen=True)
class SelectionSummary:
    kept: int
    manual: int
    linked: int
    exact: int


def selection_summary(results, decisions: Mapping[str, str],
                      sources: Mapping[str, str], cutoff: int) -> SelectionSummary:
    kept = sum(keep for _item, keep in iter_selections(results, decisions, cutoff))
    manual = sum(sources.get(path, "manual") == "manual" for path in decisions)
    linked = sum(sources.get(path) == "candidate" for path in decisions)
    exact = sum(candidate.label in {"meteor", "not_meteor"}
                for item in results for candidate in item.candidates)
    return SelectionSummary(kept, manual, linked, exact)


def confirmed_track_item(
    source_path: Path, exported_name: str, result_data: dict,
    preview_size: tuple[int, int] | None = None,
) -> dict | None:
    """Build the existing normalized sidecar schema from plain candidate dicts."""
    confirmed = [candidate for candidate in result_data.get("candidates", [])
                 if candidate.get("label") == "meteor"]
    if not confirmed:
        return None
    width = int(result_data.get("analysis_width", 0))
    height = int(result_data.get("analysis_height", 0))
    if (width <= 1 or height <= 1) and preview_size is not None:
        width, height = map(int, preview_size)
    if width <= 1 or height <= 1:
        return None
    tracks = []
    for candidate in confirmed:
        start = [int(value) for value in candidate["start"]]
        end = [int(value) for value in candidate["end"]]
        tracks.append({
            "start": start, "end": end,
            "start_normalized": [start[0] / (width - 1), start[1] / (height - 1)],
            "end_normalized": [end[0] / (width - 1), end[1] / (height - 1)],
            "score": int(candidate.get("score", 100)),
            "manual": bool(candidate.get("manual", False)), "locked": True,
        })
    return {"source_path": str(source_path), "source_name": source_path.name,
            "exported_name": exported_name,
            "analysis_size": {"width": width, "height": height}, "tracks": tracks}
