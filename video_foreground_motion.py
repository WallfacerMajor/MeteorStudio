"""Check whether a moving bright head is attached to nearby source texture."""
from __future__ import annotations

import math

import cv2
import numpy as np


def shares_foreground_motion(heads, patches, background, allowed, fps) -> bool:
    """Reject only when nearby material moves with the putative head.

    The head and wake are omitted from the optical-flow fit. A moving texture
    that keeps its offset over several source instants supplies attachment
    evidence even when an exclusion mask leaves just one trackable edge.
    """
    if len(heads) < 4 or len(patches) != len(heads):
        return False
    max_gap = max(2, round(fps * .24))
    preceding_motion = _foreground_before_head(heads[0], patches[0], background, allowed)
    outer = _motion_pairs(heads, patches, allowed, max_gap, limit=10,
                          flexible=preceding_motion, inner_test=False)
    strong_pairs = sum(len(points) >= 3 and max(math.dist(a, b) for a in points for b in points) >= 9.
                       for _, _, points in outer)
    if strong_pairs >= 2 and sum(bool(points) for _, _, points in outer) >= max(2, math.ceil(.38*len(outer))):
        return True
    if _persistent_offset(outer, max(2, round(fps*.12)), required=3):
        return True
    midpoint = (heads[0].frame + heads[-1].frame) / 2
    late_pairs = sum(first >= midpoint and bool(points) for first, _, points in outer)
    if preceding_motion and late_pairs >= 2 and strong_pairs >= 1:
        return True

    # The sky can be visible above a mask with little remaining material in
    # the wider ring. Nearer texture is usable only when it is attached early,
    # before a genuine head normally acquires a broader flare.
    start, end = heads[0].frame, heads[-1].frame
    early_limit = start + .36*(end-start)
    inner = _motion_pairs(heads, patches, allowed, max_gap, limit=17,
                          flexible=False, inner_test=True)
    if _persistent_offset(inner, max(4, round(fps*.18)), required=4, early_limit=early_limit):
        return True
    # Close to an exclusion edge, the LK window can straddle missing pixels
    # and lose a genuine match. Compare the same visible, textured source
    # pixels before and after translation, with no fit across the missing side.
    if _masked_attachment(heads, patches, allowed, max_gap, early_limit, fps):
        return True
    return _clipped_transport(heads, patches, allowed, fps)


def _motion_pairs(heads, patches, allowed, max_gap, *, limit, flexible, inner_test):
    samples = np.linspace(0, len(heads)-2, min(limit, len(heads)-1), dtype=int)
    pairs = []
    for first in samples:
        early = heads[first]
        trials = []
        for last in range(first+1, len(heads)):
            late = heads[last]
            if late.frame - early.frame > max_gap:
                break
            travel = math.dist(early.point, late.point)
            if 2.5 <= travel <= 19.:
                trials.append((abs(travel - 5.), last))
        if not trials:
            continue
        selected = sorted(trials)[:2]
        if inner_test and len(trials) > 2:
            selected = list(dict.fromkeys([trials[0], *selected]))[:3]
        best, stop = [], early.frame
        for _, last in selected:
            late = heads[last]
            offsets = _neighbor_motion(early, late, patches[first], patches[last], allowed,
                                       flexible=flexible, inner_test=inner_test)
            if len(offsets) > len(best):
                best, stop = offsets, late.frame
            if len(best) >= 3:
                break
        pairs.append((early.frame, stop, best))
    return pairs


def _persistent_offset(anchors, minimum_span, *, required, early_limit=None):
    for frame, _, offsets in anchors:
        if early_limit is not None and frame > early_limit:
            break
        for point in offsets:
            seen = [(first, last) for first, last, references in anchors
                    if any(math.dist(point, value) <= 3.6 for value in references)]
            if len(seen) >= required and max(last for _, last in seen) - seen[0][0] >= minimum_span:
                return True
    return False


def _overlap(first, second):
    a_y, a_x = first.context_bounds
    b_y, b_x = second.context_bounds
    return (max(a_x.start, b_x.start), max(a_y.start, b_y.start),
            min(a_x.stop, b_x.stop), min(a_y.stop, b_y.stop))


def _source_pixels(patch, left, top, right, bottom, mask):
    box_y, box_x = patch.context_bounds
    pixels = patch.context[top-box_y.start:bottom-box_y.start, left-box_x.start:right-box_x.start]
    return cv2.GaussianBlur(cv2.bitwise_and(pixels, mask), (3, 3), 0)


def _masked_attachment(heads, patches, allowed, max_gap, early_limit, fps):
    first_head = heads[0]
    region = allowed[max(0, round(first_head.y)-16):round(first_head.y)+17,
                     max(0, round(first_head.x)-16):round(first_head.x)+17]
    if np.all(region):
        return False
    anchors = []
    early_end = first_head.frame + .57*(heads[-1].frame-first_head.frame)
    eligible = [i for i, head in enumerate(heads[:-1]) if head.frame <= early_end]
    samples = np.linspace(0, len(eligible)-1, min(14, len(eligible)), dtype=int)
    for first in samples:
        early = heads[first]
        for last in range(first+1, len(heads)):
            late = heads[last]
            if late.frame-early.frame > max_gap:
                break
            if 3.5 <= math.dist(early.point, late.point) <= 13.:
                offsets = _masked_translation(early, late, patches[first], patches[last], allowed)
                anchors.append((early.frame, late.frame, offsets))
                break
    return _persistent_offset(anchors, max(5, round(.24*fps)), required=5, early_limit=early_limit)


def _masked_translation(early, late, first, second, allowed):
    left, top, right, bottom = _overlap(first, second)
    if right-left < 18 or bottom-top < 18:
        return []
    mask = allowed[top:bottom, left:right]
    valid = cv2.erode(mask, np.ones((7, 7), np.uint8))
    a = _source_pixels(first, left, top, right, bottom, mask).astype(np.float32)
    b = _source_pixels(second, left, top, right, bottom, mask).astype(np.float32)
    vx, vy = late.x-early.x, late.y-early.y
    yy, xx = np.ogrid[top:bottom, left:right]
    dx, dy = xx-early.x, yy-early.y
    radius = dx*dx+dy*dy
    off_axis = np.abs(dx*vy-dy*vx) > 4.2*math.hypot(vx, vy)
    stationary_error = cv2.blur(cv2.absdiff(a, b), (5, 5))
    variance = cv2.blur(a*a, (5, 5))-np.square(cv2.blur(a, (5, 5)))
    eligible = (valid != 0) & (radius >= 7**2) & (radius <= 27**2) & off_axis
    eligible &= (stationary_error >= 8.) & (variance >= 25.)
    if not np.any(eligible):
        return []
    size = right-left, bottom-top
    advantage = np.zeros_like(a)
    for ox, oy in ((0., 0.), (.8, 0.), (-.8, 0.), (0., .8), (0., -.8)):
        translation = np.asarray(((1., 0., -vx+ox), (0., 1., -vy+oy)), np.float32)
        shifted = cv2.warpAffine(b, translation, size)
        shifted_valid = cv2.warpAffine(valid, translation, size)
        moving_error = cv2.blur(cv2.absdiff(a, shifted), (5, 5))
        improves = eligible & (shifted_valid == 255) & (moving_error <= .63*stationary_error)
        np.maximum(advantage, np.where(improves, stationary_error-moving_error, 0.), out=advantage)
    if np.count_nonzero(advantage >= 8.) < 12:
        return []
    offsets = []
    for _ in range(3):
        _, peak, _, (x, y) = cv2.minMaxLoc(advantage)
        if peak < 14.:
            break
        offsets.append((x+left-early.x, y+top-early.y))
        cv2.circle(advantage, (x, y), 4, 0., -1)
    return offsets


def _clipped_transport(heads, patches, allowed, fps):
    if len(heads) < max(8, round(.32*fps)):
        return False
    vx, vy = heads[-1].x-heads[0].x, heads[-1].y-heads[0].y
    length = math.hypot(vx, vy)
    if not length:
        return False
    first, last = heads[0].frame, heads[-1].frame
    early = heads[0]
    x, y = round(early.x), round(early.y)
    neighborhood = allowed[max(0, y-8):y+9, max(0, x-8):x+9]
    if np.all(neighborhood):
        return False
    broad_frames = []
    attached_frames = []
    compact = 0
    for head, patch in zip(heads, patches):
        broad, attached, compact_head = _clipped_component(head, patch, allowed, vx/length, vy/length)
        if broad:
            broad_frames.append(head.frame)
        if attached:
            attached_frames.append(head.frame)
        compact += compact_head
    # An advancing silhouette can remain connected to the mask edge even
    # after its tip has moved away. A real head can graze the edge or develop
    # a broad flare late, so require an attached early body, sustained width,
    # and little support for a separate compact head.
    return (len(broad_frames) > .5*len(heads) and len(attached_frames) >= max(3, .25*len(heads))
            and compact < .30*len(heads)
            and attached_frames[0] <= first+.5*(last-first)
            and broad_frames[0] <= first+.4*(last-first)
            and broad_frames[-1]-broad_frames[0] >= .43*(last-first))


def _clipped_component(head, patch, allowed, ux, uy):
    region_y, region_x = patch.bounds
    local_y = slice(max(region_y.start, round(head.y)-11), min(region_y.stop, round(head.y)+12))
    local_x = slice(max(region_x.start, round(head.x)-11), min(region_x.stop, round(head.x)+12))
    local_mask = allowed[local_y, local_x]
    pixels = patch.residual[local_y.start-region_y.start:local_y.stop-region_y.start,
                            local_x.start-region_x.start:local_x.stop-region_x.start]
    yy, xx = np.ogrid[local_y.start:local_y.stop, local_x.start:local_x.stop]
    dx, dy = xx-head.x, yy-head.y
    radius = dx*dx+dy*dy
    core = radius <= 2.5**2
    visible_core = pixels[core & (local_mask != 0)]
    if not visible_core.size:
        return False, False, False
    peak = float(np.percentile(visible_core, 90))
    positive = (pixels >= max(14., .42*peak)) & (local_mask != 0) & (radius < 11**2)
    _, labels = cv2.connectedComponents(positive.astype(np.uint8), connectivity=8)
    components = np.unique(labels[core & (labels > 0)])
    body = np.isin(labels, components)
    if not np.any(body):
        return False, False, False
    transverse = (dx*uy-dy*ux)[body]
    width = float(np.ptp(transverse))
    inset = cv2.erode(local_mask, np.ones((3, 3), np.uint8))
    edge = body & (inset == 0)
    edge_width = max(float(np.ptp(xx.ravel()[np.any(edge, axis=0)])),
                     float(np.ptp(yy.ravel()[np.any(edge, axis=1)]))) if np.any(edge) else 0.
    area = np.count_nonzero(body)
    along_edge = edge_width >= 6. and np.count_nonzero(edge) >= 6 and area >= 24
    broad = (width >= 5.5 and area >= 24) or along_edge
    attached = broad and np.count_nonzero(edge) >= 3 and edge_width >= 2.
    compact = width <= 3.5 and peak >= 21. and area <= 16
    return broad, attached, compact


def near_exclusion(head, allowed):
    x, y = round(head.x), round(head.y)
    local = allowed[max(0, y-5):y+6, max(0, x-5):x+6]
    return np.count_nonzero(local == 0) >= .12*local.size


def reverses_near_exclusion(prior, moving, recent, allowed, fps):
    """Find a continuous feature retracing its path after a nearby turn."""
    if len(moving) < 4:
        return False
    endpoint, restart = prior[-1], moving[0]
    break_frames = restart.frame-endpoint.frame
    if not 1 <= break_frames <= max(3, round(.17*fps)):
        return False
    if math.dist(endpoint.point, restart.point) > 3.3 or not near_exclusion(restart, allowed):
        return False
    samples = moving[:6]
    focal = np.asarray(endpoint.point)
    inbound = np.asarray(prior[0].point)-focal
    outbound = np.asarray(samples[-1].point)-np.asarray(restart.point)
    incoming_length = np.linalg.norm(inbound)
    outgoing_length = np.linalg.norm(outbound)
    if incoming_length < 8. or outgoing_length < 5.:
        return False
    axis = inbound/incoming_length
    if np.dot(axis, outbound) < .88*outgoing_length:
        return False
    positions = np.asarray([head.point for head in samples])-focal
    lateral = np.abs(positions @ np.asarray((-axis[1], axis[0])))
    along = positions @ axis
    if np.count_nonzero((lateral <= 3.) & (along >= -2.) & (along <= incoming_length+2.)) < 4:
        return False
    speeds = incoming_length/max(1, endpoint.frame-prior[0].frame), outgoing_length/(samples[-1].frame-restart.frame)
    if max(speeds) > 2.3*min(speeds):
        return False
    x, y = np.rint((focal+restart.point)/2).astype(int)
    bounds = np.s_[max(0, y-3):y+4, max(0, x-3):x+4]
    visible = allowed[bounds] != 0
    signal = [float(np.percentile(image[bounds][visible], 90)) for frame, image in recent
              if endpoint.frame <= frame <= restart.frame]
    # There must be visible material throughout the turn. Two independent
    # point sources separated by even a dark frame do not establish a return.
    return len(signal) == break_frames+1 and min(signal) >= .67*max(signal) and max(signal)-min(signal) <= 55.


def _foreground_before_head(head, patch, background, allowed):
    if len(background) < 3:
        return False
    region = patch.context_bounds
    local_allowed = allowed[region]
    yy, xx = np.ogrid[region[0].start:region[0].stop, region[1].start:region[1].stop]
    radius = np.square(xx-head.x) + np.square(yy-head.y)
    valid = (cv2.erode(local_allowed, np.ones((3, 3), np.uint8)) > 0)
    surround = valid & (radius >= 9**2) & (radius <= 29**2)
    count = np.count_nonzero(surround)
    if count < 70:
        return False
    earlier, later = (cv2.GaussianBlur(cv2.bitwise_and(image[region], local_allowed), (3, 3), 0)
                      for image in (background[0], background[-1]))
    change = cv2.absdiff(earlier, later)[surround]
    return np.count_nonzero(change >= 9) >= max(14, .036 * count) and np.max(change) >= 22


def _neighbor_motion(early, late, first, second, allowed, *, flexible, inner_test):
    left, top, right, bottom = _overlap(first, second)
    if right - left < 18 or bottom - top < 18:
        return []
    mask = allowed[top:bottom, left:right]
    # Only the support used to establish attachment is inset from the mask
    # boundary. This neither expands the exclusion nor modifies a head sample.
    valid = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0

    a = _source_pixels(first, left, top, right, bottom, mask)
    b = _source_pixels(second, left, top, right, bottom, mask)
    vx, vy = late.x-early.x, late.y-early.y
    distance = math.hypot(vx, vy)
    head = np.asarray((early.x-left, early.y-top), dtype=np.float32)
    yy, xx = np.ogrid[:a.shape[0], :a.shape[1]]
    dx, dy = xx-head[0], yy-head[1]
    cross = (dx*vy-dy*vx)/distance
    radius = dx*dx + dy*dy
    near = (radius >= 7**2) & (radius <= 29**2)
    distance_from_axis = 4.2 if inner_test else 6. if flexible else 9.
    surround = valid & near & (np.abs(cross) > distance_from_axis)
    corners = cv2.goodFeaturesToTrack(a, 32, .035, 4, mask=surround.astype(np.uint8), blockSize=5)
    if corners is None:
        return []
    expected = np.asarray((vx, vy), dtype=np.float32)
    guess = np.ascontiguousarray(corners + expected)
    options = dict(winSize=(11, 11), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .03),
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW, minEigThreshold=.001)
    moved, first_status, _ = cv2.calcOpticalFlowPyrLK(a, b, corners, guess, **options)
    returned, second_status, _ = cv2.calcOpticalFlowPyrLK(b, a, moved, corners.copy(), **options)
    good = (first_status[:, 0].astype(bool) & second_status[:, 0].astype(bool) &
            (np.linalg.norm(returned[:, 0] - corners[:, 0], axis=1) <= .8))
    old, new = corners[:, 0][good], moved[:, 0][good]
    flow = new-old
    error = np.linalg.norm(flow-expected, axis=1)
    lateral = np.abs(vx*flow[:, 1]-vy*flow[:, 0])/distance
    if flexible:
        consistent = (error <= max(1.8, distance * .65)) & (lateral <= max(1.3, distance * .54))
    else:
        consistent = (error <= max(1.18, distance * .34)) & (lateral <= max(.85, distance * .28))

    attached = []
    for origin, target in zip(old[consistent], new[consistent]):
        x, y = np.rint(target).astype(int)
        if not (0 <= x < b.shape[1] and 0 <= y < b.shape[0] and valid[y, x]):
            continue
        initial = cv2.getRectSubPix(a, (5, 5), tuple(origin)).astype(np.float32)
        stationary = cv2.getRectSubPix(b, (5, 5), tuple(origin)).astype(np.float32)
        matched = cv2.getRectSubPix(b, (5, 5), tuple(target)).astype(np.float32)
        delta = stationary - initial
        error_fixed = float(np.abs(delta).mean())
        error_moving = float(np.abs(matched-initial).mean())
        if (error_fixed >= 6. and error_moving <= .70*error_fixed and
                np.max(np.abs(delta)) >= 8. and initial.std() >= 4.):
            attached.append(tuple(float(value) for value in origin-head))
    return attached
