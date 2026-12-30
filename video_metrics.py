"""One-pass video candidate measurements and review ordering.

``detected_brightness`` is source signal contrast. ``VideoEvent.brightness`` is
the existing user effect multiplier and is intentionally never read or changed.
"""
from __future__ import annotations

import math
from typing import Any


def _get(obj: Any, name: str, default=None):
    return obj.get(name, default) if isinstance(obj, dict) else getattr(obj, name, default)


def _set(obj: Any, name: str, value) -> None:
    if isinstance(obj, dict):
        obj[name] = value
    else:
        setattr(obj, name, value)


def _number(value, default=0.) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def visual_impact(event, info) -> float | None:
    """Relative display strength based on available source measurements."""
    width = _number(_get(info, 'width'))
    height = _number(_get(info, 'height'))
    brightness = _number(_get(event, 'detected_brightness'), None)
    area = _number(_get(event, 'bright_area_px'), None)
    lifecycle = _get(event, 'track_lifecycle')
    length = _number(_get(event, 'length_px'), None)
    if isinstance(lifecycle, dict):
        travel = _number(lifecycle.get('displacement_px'), None)
        analysis_width = _number(lifecycle.get('analysis_width'), min(960., width))
        if travel is not None and analysis_width > 0:
            length = travel * width / analysis_width
    scales = [(brightness, 45., .4)]
    if width > 0 and height > 0:
        scales.extend(((area, width*height*.000035, .35), (length, width*.045, .25)))
    measured = [(value/(value+scale), weight) for value, scale, weight in scales
                if value is not None and value >= 0]
    if measured:
        return round(100*sum(value*weight for value, weight in measured) /
                     sum(weight for _, weight in measured), 2)
    return None


def merge_event_measurements(first, second, width: int, height: int) -> None:
    """Accumulate geometry and source measurements from both linked fragments."""
    parts = list(dict.fromkeys(tuple(line) for event in (first, second)
                              for line in (_get(event, '_metric_lines') or event.lines)))
    ax, ay, bx, by = max(parts, key=lambda line: math.hypot((line[2]-line[0])*width,
                                                            (line[3]-line[1])*height))
    endpoints = [tuple(line[offset:offset+2]) for line in parts for offset in (0, 2)]

    def projection(point):
        return point[0]*(bx-ax)*width**2 + point[1]*(by-ay)*height**2

    outer = (*min(endpoints, key=projection), *max(endpoints, key=projection))
    first.lines = [list(line) for line in dict.fromkeys((outer, *parts))]
    first._metric_lines = [list(line) for line in parts]

    signal = max((first, second), key=lambda event: (
        _number(_get(event, 'detected_brightness'), -1), event.score))
    area = max((first, second), key=lambda event: _number(_get(event, 'bright_area_px'), -1))
    peak = area if _number(_get(area, 'bright_area_px')) > 2*max(1., _number(_get(signal, 'bright_area_px'))) else signal
    first.thumbnail_frame = _get(peak, 'thumbnail_frame', peak.frame)
    for attribute in ('detected_brightness', 'bright_area_px'):
        values = [_number(_get(event, attribute), None) for event in (first, second)]
        _set(first, attribute, max((value for value in values if value is not None), default=None))

    def motion_key(event):
        evidence = _get(event, 'source_motion_evidence') or {}
        return (bool(evidence.get('verified')), _number(evidence.get('flight_frames')),
                _number(evidence.get('direction')), _number(evidence.get('travel_px')))

    source = max((first, second), key=motion_key)
    evidence = _get(source, 'source_motion_evidence')
    if evidence:
        first.source_motion_evidence = dict(evidence)
    for attribute in ('ridge_ratio', 'axis_support', 'axis_direction', 'axis_strength',
                      'temporal_concentration', 'axis_synchronous_cover'):
        values = [_number(_get(event, attribute), None) for event in (first, second)]
        measured = [value for value in values if value is not None]
        if measured:
            _set(first, attribute, max(measured))
    first.score = max(first.score, second.score)
    first.last_frame = max(first.last_frame, second.last_frame)
    first.duration_s = first.length_px = first.review_priority = first.visual_impact = None
    first.review_reason = ''


def trajectory_length_px(lines, width: int, height: int) -> float | None:
    """Axis span of all same-trajectory fragments in original image pixels."""
    points = []
    longest = (0., 0., 0.)
    for line in lines or ():
        if len(line) < 4:
            continue
        x1, y1, x2, y2 = (float(line[0])*(width-1), float(line[1])*(height-1),
                          float(line[2])*(width-1), float(line[3])*(height-1))
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            continue
        dx, dy = x2-x1, y2-y1
        length = math.hypot(dx, dy)
        if length > longest[0]:
            longest = (length, dx, dy)
        points.extend(((x1, y1), (x2, y2)))
    if not points:
        return None
    if longest[0] <= 0:
        return 0.
    ux, uy = longest[1]/longest[0], longest[2]/longest[0]
    projections = [x*ux+y*uy for x, y in points]
    return round(max(longest[0], max(projections)-min(projections)), 2)


def _review_priority(event) -> tuple[float, str]:
    category = str(_get(event, 'category', 'suspected'))
    score = max(0., min(100., _number(_get(event, 'score'))))
    direction = max(0., min(1., _number(_get(event, 'axis_direction'))))
    support = max(0., min(1., _number(_get(event, 'axis_support'))))
    strength = max(0., _number(_get(event, 'axis_strength')))
    ridge = max(0., _number(_get(event, 'ridge_ratio')))
    synchronous = max(0., min(1., _number(_get(event, 'axis_synchronous_cover'))))
    length = max(0., _number(_get(event, 'length_px')))
    brightness = max(0., _number(_get(event, 'detected_brightness')))
    duration = max(0., _number(_get(event, 'duration_s')))

    priority = 18. + .1*score
    priority += 20.*max(0., min(1., (direction-.55)/.45))*support
    priority += 12.*max(0., min(1., (ridge-1.1)/2.4))
    priority += 9.*min(1., strength/30.)
    priority += 7.*min(1., brightness/65.)
    priority += 5.*min(1., length/160.)
    priority += 5.*max(0., 1.-duration/2.5)
    priority -= 10.*max(0., (synchronous-.75)/.25)*max(0., min(1., (2.2-ridge)))
    priority += {'meteor': 10., 'suspected': 4., 'ground': -22.,
                 'aircraft': -26., 'satellite': -26., 'flash': -24.}.get(category, 0.)
    reason = str(_get(event, 'reason', '') or '')
    if category not in ('meteor', 'suspected'):
        explanation = reason or '已标为干扰，保留供人工复核'
    elif direction >= .9 and support >= .6 and ridge >= 1.6:
        explanation = '线迹单向推进，横向对比清楚'
    elif direction >= .9 and support >= .6:
        explanation = '微弱但沿线连贯，建议优先复核'
    elif ridge >= 2.2 and duration <= 1.:
        explanation = '短时细线迹，局部对比明显'
    else:
        explanation = reason or '线迹证据较弱，建议复核'
    return round(max(0., min(100., priority)), 2), explanation


def infer_event_metrics(event, info, *, scanned: bool = False):
    """Fill missing metrics in place for a new scan or a saved legacy project.

    Legacy brightness cannot be recovered without decoding, so it remains
    ``None``. No source media is opened here.
    """
    fps = _number(_get(info, 'fps'))
    width, height = int(_number(_get(info, 'width'))), int(_number(_get(info, 'height')))
    if _get(event, 'duration_s') is None:
        frame = _number(_get(event, 'frame'))
        last = max(frame, _number(_get(event, 'last_frame', frame), frame))
        _set(event, 'duration_s', round((last-frame+1)/fps, 4) if fps > 0 else None)
    if _get(event, 'length_px') is None:
        lines = _get(event, '_metric_lines') or _get(event, 'lines')
        _set(event, 'length_px', trajectory_length_px(lines, width, height)
             if width > 1 and height > 1 else None)
    if _get(event, 'detected_brightness') is None:
        _set(event, 'detected_brightness', None)
    if _get(event, 'visual_impact') is None:
        _set(event, 'visual_impact', visual_impact(event, info))
    if scanned and (_get(event, 'review_priority') is None or not _get(event, 'review_reason')):
        priority, reason = _review_priority(event)
        if _get(event, 'review_priority') is None:
            _set(event, 'review_priority', priority)
        if not _get(event, 'review_reason'):
            _set(event, 'review_reason', reason)
    elif not scanned:
        if _get(event, 'review_priority') is None:
            _set(event, 'review_priority', None)
        if not _get(event, 'review_reason'):
            _set(event, 'review_reason', _get(event, 'reason') or None)
    return event


def _same_trajectory(first, second, width: int, height: int, *, overlap_only=False) -> bool:
    lines_a, lines_b = _get(first, 'lines'), _get(second, 'lines')
    if not lines_a or not lines_b:
        return False
    ax1, ay1, ax2, ay2 = lines_a[0]
    bx1, by1, bx2, by2 = lines_b[0]
    a = ((ax1*width, ay1*height), (ax2*width, ay2*height))
    b = ((bx1*width, by1*height), (bx2*width, by2*height))
    adx, ady = a[1][0]-a[0][0], a[1][1]-a[0][1]
    bdx, bdy = b[1][0]-b[0][0], b[1][1]-b[0][1]
    alen, blen = math.hypot(adx, ady), math.hypot(bdx, bdy)
    if min(alen, blen) < 6*width/960:
        return False
    ux, uy = adx/alen, ady/alen
    angle = abs(math.atan2(adx*bdy-ady*bdx, adx*bdx+ady*bdy))
    if min(angle, math.pi-angle) > math.radians(10 if overlap_only else 15):
        return False
    center_a = ((a[0][0]+a[1][0])/2, (a[0][1]+a[1][1])/2)
    center_b = ((b[0][0]+b[1][0])/2, (b[0][1]+b[1][1])/2)
    offset = (center_b[0]-center_a[0], center_b[1]-center_a[1])
    if abs(offset[0]*uy-offset[1]*ux) > (4 if overlap_only else 8)*width/960:
        return False
    pa = sorted((a[0][0]*ux+a[0][1]*uy, a[1][0]*ux+a[1][1]*uy))
    pb = sorted((b[0][0]*ux+b[0][1]*uy, b[1][0]*ux+b[1][1]*uy))
    overlap = min(pa[1], pb[1])-max(pa[0], pb[0])
    if overlap_only:
        return overlap >= min(alen, blen)*.55
    endpoint_gap = min(math.dist(left, right) for left in a for right in b)
    return (overlap >= min(alen, blen)*.3 or
            (endpoint_gap <= 20*width/960 and overlap >= -12*width/960))


def shared_head_match(first, second, width: int) -> bool | None:
    """Compare actual simultaneous heads in a common analysis coordinate system."""
    def positions(event):
        lifecycle = _get(event, 'track_lifecycle') or {}
        scale = 960. / max(1., _number(lifecycle.get('analysis_width'), width))
        return {int(frame): (float(x) * scale, float(y) * scale)
                for frame, x, y in lifecycle.get('head_observations') or ()}

    left, right = positions(first), positions(second)
    frames = left.keys() & right.keys()
    if len(frames) < 3:
        return None
    differences = sorted(math.dist(left[frame], right[frame]) for frame in frames)
    return differences[math.ceil(.8 * len(differences)) - 1] <= 1.25


def distinct_trajectory(first, second, width: int, height: int) -> bool:
    """Veto identity when measured heads or fitted paths resolve two trajectories."""
    witnessed = shared_head_match(first, second, width)
    if witnessed is not None:
        return not witnessed
    lines_a, lines_b = _get(first, 'lines'), _get(second, 'lines')
    if not lines_a or not lines_b:
        return False
    aspect = 960. * height / max(1., width)
    def fitted(lines):
        return max((tuple(line[:4]) for line in lines if len(line) >= 4), default=None,
                   key=lambda line: math.hypot((line[2] - line[0]) * 960., (line[3] - line[1]) * aspect))

    points_a, points_b = fitted(lines_a), fitted(lines_b)
    if points_a is None or points_b is None:
        return False
    ax, ay, bx, by = (value * scale for value, scale in zip(points_a, (960., aspect, 960., aspect)))
    cx, cy, dx, dy = (value * scale for value, scale in zip(points_b, (960., aspect, 960., aspect)))
    av, bv = (bx - ax, by - ay), (dx - cx, dy - cy)
    length_a, length_b = math.hypot(*av), math.hypot(*bv)
    if min(length_a, length_b) < 3.:
        return False
    ax_unit, ay_unit = av[0] / length_a, av[1] / length_a
    angle_sine = abs(ax_unit * bv[1] - ay_unit * bv[0]) / length_b
    if angle_sine > .22:
        return True
    middle_cross = abs(((cx + dx) / 2 - ax) * ay_unit - ((cy + dy) / 2 - ay) * ax_unit)
    return middle_cross > 2.25 + angle_sine * length_b * .3


def resolved_trajectory_ids(rows: list[dict], width: int = 960, height: int = 540) -> dict[int, tuple[str, int]]:
    """Split geometrically incompatible members of legacy automatic groups on read."""
    groups: dict[str, list[list[int]]] = {}
    resolved = {}
    for index, row in enumerate(rows):
        group_id = row.get('trajectory_group_id')
        if not group_id:
            continue
        label = str(group_id)
        clusters = groups.setdefault(label, [])
        match = next((cluster for cluster in clusters
                      if not label.startswith('r39:') or
                      not any(distinct_trajectory(rows[peer], row, width, height) for peer in cluster)), None)
        if match is None:
            match = []
            clusters.append(match)
        match.append(index)
        resolved[index] = (label, match[0])
    return resolved


def overlapping_trajectory(first, second, width: int, height: int) -> bool:
    """Require a shared flight interval and a substantial common line segment."""
    def interval(event):
        track = _get(event, 'track_lifecycle') or {}
        start = _number(track.get('flight_start_frame', _get(event, 'frame')))
        end = _number(track.get('flight_end_frame', _get(event, 'last_frame', start)), start)
        return start, max(start, end)

    a, b = interval(first), interval(second)
    overlap = min(a[1], b[1])-max(a[0], b[0])+1
    min_span = min(a[1]-a[0]+1, b[1]-b[0]+1)
    return (overlap >= .6*min_span and not distinct_trajectory(first, second, width, height) and
            _same_trajectory(first, second, width, height, overlap_only=True))


def lower_duplicate_review_priority(events, info) -> None:
    """Rank repeated fragments later without changing any detection decision."""
    fps = _number(_get(info, 'fps'))
    width = int(_number(_get(info, 'width')))
    height = int(_number(_get(info, 'height')))
    if fps <= 0 or width <= 1 or height <= 1:
        return
    order = sorted((index for index, event in enumerate(events)
                    if (_get(event, 'category') in ('meteor', 'suspected') and
                        _get(event, 'lines') and
                        _get(event, 'review_priority') is not None)),
                   key=lambda index: _number(_get(events[index], 'frame')))
    parent = {index: index for index in order}

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for position, first_index in enumerate(order):
        first = events[first_index]
        frame = _number(_get(first, 'frame'))
        for next_position in range(position+1, len(order)):
            second_index = order[next_position]
            second = events[second_index]
            if _number(_get(second, 'frame'))-frame > fps:
                break
            if (not distinct_trajectory(first, second, width, height) and
                    _same_trajectory(first, second, width, height)):
                parent[root(second_index)] = root(first_index)
    groups = {}
    for index in order:
        groups.setdefault(root(index), []).append(index)
    for group in groups.values():
        if len(group) < 2:
            continue
        best = max(group, key=lambda index: (_number(_get(events[index], 'review_priority')),
                                             _number(_get(events[index], 'score')),
                                             -_number(_get(events[index], 'frame'))))
        for index in group:
            if index == best:
                continue
            event = events[index]
            current = _number(_get(event, 'review_priority'))
            _set(event, 'review_priority', round(max(0., current-14.), 2))
            _set(event, 'review_reason', '与邻近候选属于同一轨迹片段，复核顺序后移')
