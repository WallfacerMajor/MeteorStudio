"""Exact, read-only screening selection passed between workspaces."""

from dataclasses import asdict
import os
from pathlib import Path
from screening_selection import confirmed_track_item, iter_selections


def build_screening_handoff(results, decisions, decision_sources, score_cutoff):
    """Retain photo decisions and every candidate's explicit review provenance."""
    selected = []
    reviews = {}
    tracks = []
    for result, keep in iter_selections(results, decisions, score_cutoff):
        decision = decisions.get(result.path)
        path = os.path.abspath(result.path)
        reviews[path] = {
            "decision": "accept" if keep else "reject",
            "decision_source": decision_sources.get(result.path, "automatic") if decision else "automatic",
            "candidates": [asdict(candidate) for candidate in result.candidates],
            "analysis_width": result.analysis_width,
            "analysis_height": result.analysis_height,
        }
        if not keep:
            continue
        selected.append(path)
        # The review already owns a plain candidate snapshot. Reuse it for the
        # normalized track record instead of deep-copying the whole result.
        item = confirmed_track_item(Path(path), Path(path).name, reviews[path])
        if item is not None:
            tracks.append(item)
    return {
        "format": "meteor-screening-handoff-v1",
        "source_paths": selected,
        "reviews": reviews,
        "confirmed_tracks": {
            "format": "meteor-confirmed-tracks-v1",
            "coordinate_space": "normalized_source_image",
            "items": tracks,
        },
    }
