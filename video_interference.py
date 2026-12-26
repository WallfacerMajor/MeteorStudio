"""Optional event-level review of long-lived moving lights and sweeping glare."""
from __future__ import annotations

import copy
import math
from typing import Sequence


def _geometry(event, width: int, height: int):
    x1, y1, x2, y2 = event.lines[0]
    x1, x2 = x1 * width, x2 * width
    y1, y2 = y1 * height, y2 * height
    return ((x1 + x2) / 2, (y1 + y2) / 2,
            math.hypot(x2 - x1, y2 - y1), math.atan2(y2 - y1, x2 - x1) % math.pi)


def _segments(events: Sequence, fps: float, width: int, height: int):
    """Connect nearby detections over short temporal gaps, including excluded ones."""
    nodes = [(index, event.frame / fps, *_geometry(event, width, height))
             for index, event in enumerate(events) if getattr(event, 'lines', None)]
    nodes.sort(key=lambda row: row[1])
    parent = list(range(len(nodes)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, node in enumerate(nodes):
        for next_index in range(index + 1, len(nodes)):
            other = nodes[next_index]
            gap = other[1] - node[1]
            if gap > 2.5:
                break
            if gap < .25:
                continue
            max_x = width * (.018 + .025 * gap)
            max_y = height * (.018 + .025 * gap)
            if abs(other[2] - node[2]) <= max_x and abs(other[3] - node[3]) <= max_y:
                parent[root(next_index)] = root(index)
    groups: dict[int, list[tuple]] = {}
    for index, node in enumerate(nodes):
        groups.setdefault(root(index), []).append(node)
    return list(groups.values())


def _persistent_light(group: list[tuple], width: int, height: int) -> bool:
    if len(group) < 4:
        return False
    seconds = {int(node[1]) for node in group}
    span = max(node[1] for node in group) - min(node[1] for node in group)
    if len(seconds) < 4 or span < 4.0:
        return False
    xs = [node[2] for node in group]
    ys = [node[3] for node in group]
    extent_x, extent_y = max(xs) - min(xs), max(ys) - min(ys)
    if extent_y > height * .13 or extent_x > width * .32:
        return False
    time_bins: dict[int, list[tuple]] = {}
    for node in group:
        time_bins.setdefault(int(node[1]), []).append(node)
    centers = [(sum(node[2] for node in nodes) / len(nodes),
                sum(node[3] for node in nodes) / len(nodes))
               for _, nodes in sorted(time_bins.items())]
    edge = max(1, len(centers) // 4)
    dx = sum(point[0] for point in centers[-edge:]) / edge - sum(point[0] for point in centers[:edge]) / edge
    dy = sum(point[1] for point in centers[-edge:]) / edge - sum(point[1] for point in centers[:edge]) / edge
    slow_horizontal = (extent_x >= width * .02 and abs(dx) >= width * .012
                       and abs(dx) >= abs(dy) * 1.2)
    directions = {round(node[5] / (math.pi / 9)) for node in group}
    dense_glare = (len(group) >= 8 and span >= 5 and extent_x >= width * .012
                   and (abs(dx) >= width * .008 or len(directions) >= 3))
    return slow_horizontal or dense_glare


def classify_moving_interference(events: Sequence, fps: float, width: int, height: int) -> list:
    """Return event copies with sustained light interference marked ``ground``.

    The event graph uses all detections as evidence, including prior exclusions.
    A one-off prominent trail crossing that graph retains its meteor label.
    """
    if fps <= 0 or width <= 0 or height <= 0:
        raise ValueError('视频尺寸和帧率必须大于零')
    result = [copy.copy(event) for event in events]
    for group in _segments(result, fps, width, height):
        if not _persistent_light(group, width, height):
            continue
        for index, _time, _x, _y, length, _angle in group:
            event = result[index]
            if getattr(event, 'category', '') in ('ground', 'flash', 'aircraft', 'satellite'):
                continue
            duration = (getattr(event, 'last_frame', event.frame) - event.frame + 1) / fps
            if length >= max(25., height * .04) and duration <= .5:
                continue
            event.category = 'ground'
            event.reason = '多秒持续出没的移动光团或扫光，请复核'
            event.accepted = False
    return result
