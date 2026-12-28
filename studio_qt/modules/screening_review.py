"""Human review records and conservative correspondence between scan stages."""
from __future__ import annotations

from dataclasses import dataclass
from math import hypot
from uuid import uuid4

from meteor_screening_core import ScreeningCandidate, ScreeningResult, screening_result_from_json


@dataclass(frozen=True)
class TrackGeometry:
    start: tuple[float, float]
    end: tuple[float, float]
    aspect: float

    @classmethod
    def from_candidate(cls, track, width, height):
        x, y = max(1, width - 1), max(1, height - 1)
        return cls((track.start[0] / x, track.start[1] / y),
                   (track.end[0] / x, track.end[1] / y), x / y)

    def endpoints(self, width, height):
        return tuple((round(x * max(1, width - 1)), round(y * max(1, height - 1)))
                     for x, y in (self.start, self.end))

    def matches(self, other):
        if abs(self.aspect / other.aspect - 1) > .02:
            return False
        # Measure pixel-equivalent distances on the reference aspect ratio so
        # horizontal and vertical errors receive the same weight.
        def point(value):
            return value[0] * self.aspect, value[1]
        a, b = map(point, (self.start, self.end))
        c, d = map(point, (other.start, other.end))
        def distance(x, y):
            return hypot(x[0] - y[0], x[1] - y[1])
        if max(distance(a, d), distance(b, c)) < max(distance(a, c), distance(b, d)):
            c, d = d, c
        ax, ay = b[0] - a[0], b[1] - a[1]
        bx, by = d[0] - c[0], d[1] - c[1]
        length, other_length = hypot(ax, ay), hypot(bx, by)
        if not length or not other_length:
            return False
        dot = (ax * bx + ay * by) / (length * other_length)
        if dot < .996:  # About five degrees.
            return False
        t0 = ((c[0] - a[0]) * ax + (c[1] - a[1]) * ay) / length
        t1 = ((d[0] - a[0]) * ax + (d[1] - a[1]) * ay) / length
        overlap = min(length, t1) - max(0, t0)
        tolerance = .0021 * max(1, self.aspect)
        return (overlap >= .88 * max(length, other_length)
                and max(distance(a, c), distance(b, d)) <= tolerance)


@dataclass(frozen=True)
class TrackDecision:
    identity: str
    geometry: TrackGeometry
    label: str
    manual: bool
    score: int
    size: tuple[int, int]
    removed: bool = False

    @classmethod
    def create(cls, track, width, height):
        return cls(uuid4().hex, TrackGeometry.from_candidate(track, width, height),
                   track.label, track.manual, track.score, (width, height))

    @classmethod
    def from_json(cls, payload):
        geometry = payload["geometry"]
        return cls(str(payload["identity"]),
                   TrackGeometry(tuple(geometry["start"]), tuple(geometry["end"]), geometry["aspect"]),
                   str(payload["label"]), bool(payload["manual"]), int(payload["score"]), tuple(payload["size"]),
                   bool(payload.get("removed", False)))


@dataclass(frozen=True)
class PhotoReview:
    decision: str = ""
    tracks: tuple[TrackDecision, ...] = ()


def apply_review(raw: dict, review: PhotoReview):
    """Return a disposable display result and review IDs in its candidate order."""
    result: ScreeningResult = screening_result_from_json(raw)
    if not (result.analysis_width and result.analysis_height) and review.tracks:
        result.analysis_width, result.analysis_height = review.tracks[0].size
    width, height = result.analysis_width, result.analysis_height
    rows = [TrackGeometry.from_candidate(track, width, height) for track in result.candidates]
    matches = [[index for index, target in enumerate(rows) if record.geometry.matches(target)]
               for record in review.tracks]
    claims = {index: sum(index in possible for possible in matches) for index in range(len(rows))}
    identities = [None] * len(rows)
    removed = set()
    for record, possible in zip(review.tracks, matches):
        if record.removed:
            if len(possible) == 1 and claims[possible[0]] == 1:
                removed.add(possible[0])
            continue
        if len(possible) == 1 and claims[possible[0]] == 1:
            index = possible[0]
            candidate = result.candidates[index]
            candidate.label = record.label
            if record.manual:
                candidate.start, candidate.end = record.geometry.endpoints(width, height)
                candidate.manual = True
                candidate.score = record.score
                candidate.features = []
                candidate.classification_start = candidate.classification_end = None
            identities[index] = record.identity
        else:
            start, end = record.geometry.endpoints(width, height)
            result.candidates.append(ScreeningCandidate(
                start, end, record.score, label=record.label, manual=record.manual,
                temporal_status="" if record.manual else "human_review_unmatched"))
            identities.append(record.identity)
        if record.manual:
            result.score = max(result.score, record.score)
    if removed:
        result.candidates = [track for index, track in enumerate(result.candidates) if index not in removed]
        identities = [identity for index, identity in enumerate(identities) if index not in removed]
        result.score = max((track.score for track in result.candidates), default=0)
    return result, identities
