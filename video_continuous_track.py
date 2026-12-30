"""Streaming measurements of moving heads and the stationary light they leave."""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from video_foreground_motion import near_exclusion, reverses_near_exclusion, shares_foreground_motion
from video_meteor_core import VideoEvent, VideoInfo


@dataclass
class _Head:
    frame: int
    x: float
    y: float
    contrast: int
    compact: bool
    weak: bool = False

    @property
    def point(self) -> tuple[float, float]:
        return self.x, self.y


@dataclass
class _Patch:
    bounds: tuple[slice, slice]
    residual: np.ndarray
    source_core: np.ndarray
    context_bounds: tuple[slice, slice]
    context: np.ndarray


@dataclass
class _Measure:
    frame: int
    brightness: float
    area: int
    flux: float


@dataclass
class _Flight:
    heads: list[_Head]
    background: tuple[np.ndarray, ...]
    samples: list[_Patch] = field(default_factory=list)
    too_long: bool = False
    held_frames: set[int] = field(default_factory=set)
    foreground_turn: bool = False

    @property
    def latest(self) -> _Head:
        return self.heads[-1]

    def velocity(self) -> tuple[float, float]:
        first = self.heads[max(0, len(self.heads) - 6)]
        count = max(1, self.latest.frame - first.frame)
        return ((self.latest.x - first.x) / count, (self.latest.y - first.y) / count)


@dataclass
class _Afterglow:
    event: VideoEvent
    bounds: tuple[slice, slice]
    background: np.ndarray
    core: np.ndarray
    flanks: np.ndarray
    threshold: float
    min_area: int
    latest: int
    support: int = 0
    previous_core: np.ndarray | None = None
    turn_deadline: int = -1
    turn_heads: tuple[_Head, ...] = ()


class ContinuousTrackScanner:
    """Track in decode order, with a short frame history and bounded active tracks.

    A short past-frame difference detects changing heads without smearing them
    into one-second streaks. Photometry uses a separate pre-flight background,
    allowing the flare and static afterglow to survive after that difference
    goes dark.
    """

    def __init__(self, info: VideoInfo, ignored_rows: int, excluded_mask=None):
        self.info = info
        self.ignored_rows = ignored_rows
        self.excluded_mask = excluded_mask
        self.lag = max(1, round(info.fps * .12))
        self.gap = max(2, round(info.fps * .092))
        self.max_flight = max(12, round(info.fps * 5))
        self.max_afterglow = max(12, round(info.fps * 8))
        self.min_glow_frames = max(3, round(info.fps * .10))
        self.recent = deque(maxlen=max(12, self.lag * 4 + 6))
        self.flights: list[_Flight] = []
        self.glows: list[_Afterglow] = []
        self.events: list[VideoEvent] = []
        self._identity = object()
        self.allowed: np.ndarray | None = None
        self.frame = -1

    def feed(self, frame: int, image: np.ndarray) -> None:
        self.frame = frame
        if self.allowed is None:
            self.allowed = np.full(image.shape, 255, np.uint8)
            if self.excluded_mask is not None:
                self.allowed[self.excluded_mask > 0] = 0
            if self.ignored_rows:
                self.allowed[-self.ignored_rows:] = 0
        if self.excluded_mask is not None or self.ignored_rows:
            # Never let excluded intensity enter background history, recovery
            # filters, or source measurements. Decoder frames stay untouched.
            image = cv2.bitwise_and(image, self.allowed)
        if not self.recent:
            self.recent.append((frame, image))
            return
        previous = self.recent[-1][1]
        older = self.recent[max(0, len(self.recent) - self.lag)][1]
        heads = self._heads(frame, image, older)
        self.recent.append((frame, image))
        used_heads = self._associate(heads)
        for flight in self.flights:
            if flight.latest.frame < frame:
                held = self._hold_position(flight, heads, used_heads)
                if not held:
                    recovered = self._recover_head(flight, image, previous, heads)
                    if recovered is not None:
                        flight.heads.append(recovered)
            if flight.latest.frame == frame:
                if frame - flight.heads[0].frame > self.max_flight:
                    flight.too_long = True
                    flight.heads = flight.heads[-6:]
                    flight.samples.clear()
                    flight.held_frames.clear()
                if len(flight.heads) == 4 and not flight.samples and not flight.too_long:
                    before = dict(self.recent)
                    self._recover_onset(flight, before)
                    for head in flight.heads:
                        flight.samples.append(self._photometry_patch(flight, head, before[head.frame]))
                elif len(flight.heads) > 4 and not flight.too_long:
                    flight.samples.append(self._photometry_patch(flight, flight.latest, image))
        continuing = []
        for flight in self.flights:
            if frame - flight.latest.frame > self.gap:
                self._close_flight(flight)
            else:
                continuing.append(flight)
        self.flights = continuing
        starts = sorted((head for index, head in enumerate(heads)
                         if index not in used_heads), key=lambda head: (-head.contrast, not head.compact))
        past = list(self.recent)[:-1]
        end = max(1, len(past) - self.lag + 1)
        background = tuple(value for _, value in past[max(0, end - 3):end])
        weak_active = sum(flight.heads[0].weak for flight in self.flights)
        strong_active = len(self.flights) - weak_active
        strong = [head for head in starts if not head.weak][:max(0, 32 - strong_active)]
        weak = [head for head in starts if head.weak][:max(0, 20 - weak_active)]
        self.flights.extend(_Flight([head], background) for head in [*strong, *weak])
        self._screen_turns()
        self._advance_glows(image)

    def _heads(self, frame: int, image: np.ndarray, older: np.ndarray) -> list[_Head]:
        delta = cv2.subtract(image, older)
        cv2.bitwise_and(delta, self.allowed, dst=delta)
        if cv2.minMaxLoc(delta)[1] < 13:
            return []
        smoothed = cv2.GaussianBlur(delta, (3, 3), 0)
        cv2.bitwise_and(smoothed, self.allowed, dst=smoothed)
        binary = cv2.compare(smoothed, 9, cv2.CMP_GE)
        if cv2.countNonZero(binary) > binary.size * .075:
            return []
        heads = self._components(frame, smoothed, binary, threshold=13, weak=False)

        # A short narrow streak can lose most of its peak in the 3x3 smoothing.
        # Find compact connected source pixels on the faint ridge as well.
        weak = cv2.bitwise_and(cv2.compare(delta, 13, cv2.CMP_GE),
                               cv2.inRange(smoothed, 7, 12))
        occupied = cv2.dilate(cv2.compare(smoothed, 13, cv2.CMP_GE), np.ones((5, 5), np.uint8))
        cv2.bitwise_and(weak, cv2.bitwise_not(occupied), dst=weak)
        heads.extend(self._components(frame, delta, weak, threshold=13, weak=True))
        return [head for head in heads if self.allowed[round(head.y), round(head.x)]]

    def _components(self, frame, residual, binary, threshold, weak):
        if not cv2.countNonZero(binary):
            return []
        _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        seed = (residual >= threshold) & (binary > 0)
        if not np.any(seed):
            return []
        peaks = np.zeros(len(stats), dtype=np.uint8)
        np.maximum.at(peaks, labels[seed], residual[seed])
        area = stats[:, cv2.CC_STAT_AREA]
        keep = (peaks >= threshold) & (area >= (3 if weak else 4))
        if weak:
            keep &= (area <= 24) & (np.maximum(stats[:, 2], stats[:, 3]) <= 10)
        components = np.flatnonzero(keep)
        limit = 40 if weak else 80
        if len(components) > limit:
            components = components[np.argpartition(peaks[components], -limit)[-limit:]]
        heads = []
        for component in components:
            x, y, w, h, _ = stats[component]
            local = residual[y:y+h, x:x+w]
            own_pixels = labels[y:y+h, x:x+w] == component
            point = self._head_position(local, own_pixels, x, y, frame, threshold=threshold)
            if point is not None:
                point.weak = weak
                heads.append(point)
        return heads

    @staticmethod
    def _head_position(delta, mask, x, y, frame, threshold):
        _, contrast, _, _ = cv2.minMaxLoc(delta, mask=mask.astype(np.uint8))
        if contrast < threshold:
            return None
        yy, xx = np.nonzero(mask & (delta >= max(9, contrast * .55)))
        if len(xx) < 3:
            return None
        weights = (delta[yy, xx].astype(np.float64) - contrast * .45) ** 2
        total = weights.sum()
        center_x = float(np.dot(xx, weights) / total + x)
        center_y = float(np.dot(yy, weights) / total + y)
        compact = (np.ptp(xx) <= 12 and np.ptp(yy) <= 12)
        return _Head(frame, center_x, center_y, int(contrast), compact)

    def _associate(self, heads: list[_Head]) -> set[int]:
        if not heads:
            return set()
        cells = defaultdict(list)
        cell_size = max(12, math.ceil(590. / self.info.fps))
        for index, head in enumerate(heads):
            cells[int(head.x // cell_size), int(head.y // cell_size)].append(index)
        pairs = []
        for fi, flight in enumerate(self.flights):
            last = flight.latest
            dt = self.frame - last.frame
            if dt > self.gap + 1:
                continue
            vx, vy = flight.velocity()
            speed = math.hypot(vx, vy)
            px, py = last.x + vx * dt, last.y + vy * dt
            cell_x, cell_y = int(px // cell_size), int(py // cell_size)
            neighbors = (index for y in range(cell_y - 1, cell_y + 2)
                         for x in range(cell_x - 1, cell_x + 2)
                         for index in cells.get((x, y), ()))
            for hi in neighbors:
                head = heads[hi]
                dx, dy = head.x - last.x, head.y - last.y
                distance = math.hypot(dx, dy)
                if (len(flight.heads) >= 3 and dt <= self.gap and
                        head.contrast >= .4 * last.contrast and
                        distance <= max(1.8, min(2.5, speed * .44))):
                    pairs.append((.29 + .04 * distance, fi, hi, False))
                if len(flight.heads) == 1:
                    if (dt > self.gap or not .8 <= distance <= cell_size * dt or
                            dt > 1 and len(flight.held_frames) < dt - 1):
                        continue
                    cost = .48 + .03 * distance / dt + .035 * (dt - 1)
                elif speed > .2:
                    cross = abs(dx * vy - dy * vx) / speed
                    along = (dx * vx + dy * vy) / speed
                    error = math.hypot(head.x - px, head.y - py)
                    leash = max(2.8, speed * .62 + (dt - 1) * 1.15)
                    if cross > max(2.8, speed * .4) or error > leash or along < max(.6, speed * .39 * dt):
                        continue
                    cost = .45 * error / leash + .035 * (dt - 1)
                else:
                    continue
                pairs.append((cost, fi, hi, True))
        active = set()
        used = set()
        for _, fi, hi, advances in sorted(pairs):
            if fi in active or hi in used:
                continue
            if advances:
                self.flights[fi].heads.append(heads[hi])
            else:
                self.flights[fi].held_frames.add(self.frame)
            active.add(fi)
            used.add(hi)
        return used

    def _hold_position(self, flight: _Flight, heads: list[_Head], used: set[int]) -> bool:
        # A source may repeat pictures. Reserve a tentative position while
        # waiting for evidence of a direction, without treating it as motion.
        if self.frame in flight.held_frames:
            return True
        if len(flight.heads) >= 3:
            return False
        latest = flight.latest
        if self.frame - latest.frame > self.gap:
            return False
        for index, head in enumerate(heads):
            if index in used or head.contrast < .4 * latest.contrast:
                continue
            if math.dist(head.point, latest.point) <= 1.8:
                used.add(index)
                flight.held_frames.add(self.frame)
                return True
        return False

    def _recover_onset(self, flight: _Flight, recent: dict[int, np.ndarray]) -> None:
        first = flight.heads[0]
        vx, vy = flight.velocity()
        speed = math.hypot(vx, vy)
        # Recover a faint observation only on the fitted backward projection.
        # It must be a local source excess, separate from the first strong head.
        if first.contrast >= 43 or speed < 1.2:
            return
        earlier = []
        for step in range(1, min(3, self.lag)):
            frame = first.frame - step
            if frame not in recent:
                break
            image = recent[frame]
            height, width = image.shape
            px, py = first.x - step * vx, first.y - step * vy
            left, top = max(0, round(px) - 4), max(0, round(py) - 4)
            right, bottom = min(width, round(px) + 5), min(height, round(py) + 5)
            if left >= right or top >= bottom:
                break
            bounds = np.s_[top:bottom, left:right]
            yy, xx = np.ogrid[top:bottom, left:right]
            advancing = (first.x - xx) * vx + (first.y - yy) * vy
            allowed = ((np.square(xx-px) + np.square(yy-py) <= 2.7**2) &
                       (advancing >= speed * speed * (step - .48)) &
                       (self.allowed[bounds] > 0))
            residual = cv2.subtract(image[bounds], _baseline(flight.background, bounds))
            cv2.bitwise_and(residual, self.allowed[bounds], dst=residual)
            residual = cv2.GaussianBlur(residual, (3, 3), 0)
            head = self._head_position(residual, allowed, left, top, frame, threshold=12)
            if head is None or not self.allowed[round(head.y), round(head.x)]:
                break
            earlier.insert(0, head)
        flight.heads[:0] = earlier

    def _recover_head(self, flight: _Flight, image: np.ndarray,
                      previous: np.ndarray, heads: list[_Head]) -> _Head | None:
        # Around a validated prediction, successive frames can still show a new
        # advancing front even when the longer difference contains a fading flare.
        if len(flight.heads) < 4 or flight.too_long:
            return None
        dt = self.frame - flight.latest.frame
        if dt > self.gap:
            return None
        vx, vy = flight.velocity()
        speed = math.hypot(vx, vy)
        if speed <= .7:
            return None
        px, py = flight.latest.x + vx * dt, flight.latest.y + vy * dt
        height, width = image.shape
        radius = max(3, min(10, math.ceil(speed * .7 + dt * 1.5)))
        x, y = max(0, round(px) - radius), max(0, round(py) - radius)
        r, b = min(width, round(px) + radius + 1), min(height, round(py) + radius + 1)
        if x >= r or y >= b:
            return None
        # A compact peak assigned to another trajectory keeps its identity.
        if any(math.hypot(h.x - px, h.y - py) < 2.5 for h in heads):
            return None
        bounds = np.s_[y:b, x:r]
        yy, xx = np.ogrid[y:b, x:r]
        longitudinal = ((xx - flight.latest.x) * vx + (yy - flight.latest.y) * vy) / speed
        transverse = ((xx - px) * vy - (yy - py) * vx) / speed
        predicted = ((longitudinal >= max(.9, speed * .36 * dt)) &
                     (np.abs(transverse) <= max(2.8, speed * .45)) &
                     (self.allowed[bounds] != 0))
        increase = cv2.subtract(image[bounds], previous[bounds])
        cv2.bitwise_and(increase, self.allowed[bounds], dst=increase)
        increase = cv2.GaussianBlur(increase, (3, 3), 0)
        head = self._head_position(increase, predicted, x, y, self.frame, threshold=14)
        if head is None:
            return None
        background = _baseline(flight.background, bounds)
        signal = cv2.subtract(image[bounds], background)
        hx, hy = round(head.x) - x, round(head.y) - y
        if not self.allowed[round(head.y), round(head.x)] or signal[hy, hx] < 18:
            return None
        return head

    def _photometry_patch(self, flight: _Flight, head: _Head, image: np.ndarray) -> _Patch:
        height, width = image.shape
        x, y = round(head.x), round(head.y)
        radius = max(18, round(width * .05))
        bounds = np.s_[max(0, y-radius):min(height, y+radius+1),
                       max(0, x-radius):min(width, x+radius+1)]
        residual = cv2.subtract(image[bounds], _baseline(flight.background, bounds))
        local_allowed = self.allowed[bounds]
        cv2.bitwise_and(residual, local_allowed, dst=residual)
        context_bounds = np.s_[max(0, y-36):min(height, y+37),
                               max(0, x-36):min(width, x+37)]
        top, left = context_bounds[0].start, context_bounds[1].start
        context = cv2.bitwise_and(image[context_bounds], self.allowed[context_bounds])
        source_core = context[max(0, y-7)-top:min(height, y+8)-top,
                              max(0, x-7)-left:min(width, x+8)-left]
        return _Patch(bounds, residual, source_core, context_bounds, context)

    def _head_ridge(self, head: _Head, patch: _Patch) -> tuple[float, float]:
        bounds, signal = patch.bounds, patch.residual
        cx, cy = round(head.x) - bounds[1].start, round(head.y) - bounds[0].start
        left, top = max(0, cx-7), max(0, cy-7)
        right, bottom = min(signal.shape[1], cx+8), min(signal.shape[0], cy+8)
        local = signal[top:bottom, left:right]
        allowed = self.allowed[bounds][top:bottom, left:right] > 0
        yy, xx = np.ogrid[top:bottom, left:right]
        radius_sq = (yy-cy)**2 + (xx-cx)**2
        central = (radius_sq <= 5) & allowed
        surround = (radius_sq >= 21) & (radius_sq <= 48) & allowed
        if not central.any() or not surround.any():
            return 0., 0.
        core = local[central]
        flanks = local[surround]
        ridge = float((np.percentile(core, 75) + 1.) / (np.percentile(flanks, 85) + 5.))
        # A receding or advancing edge can appear narrow in a time difference
        # while lying on the boundary of a wide plateau in the current frame.
        source_excess = float(np.percentile(patch.source_core[central], 90) -
                              np.percentile(patch.source_core[surround], 85))
        return ridge, source_excess

    def _thin_head(self, head: _Head, patch: _Patch) -> bool:
        bounds, signal = patch.bounds, patch.residual
        cx, cy = round(head.x) - bounds[1].start, round(head.y) - bounds[0].start
        left, top = max(0, cx-7), max(0, cy-7)
        right, bottom = min(signal.shape[1], cx+8), min(signal.shape[0], cy+8)
        local = signal[top:bottom, left:right]
        allowed = self.allowed[bounds][top:bottom, left:right] > 0
        yy, xx = np.ogrid[top:bottom, left:right]
        radius_sq = (yy-cy)**2 + (xx-cx)**2
        core = local[(radius_sq <= 10) & allowed]
        flanks = local[(radius_sq >= 21) & (radius_sq <= 48) & allowed]
        if len(core) < 3 or not len(flanks):
            return False
        third_peak = int(np.partition(core, -3)[-3])
        flank = float(np.percentile(flanks, 92))
        return third_peak >= max(13., 2.4 * flank + 8.)

    def _measure(self, head: _Head, patch: _Patch) -> _Measure:
        bounds, residual = patch.bounds, patch.residual
        cx, cy = round(head.x) - bounds[1].start, round(head.y) - bounds[0].start
        head_box = np.s_[max(0, cy-2):cy+3, max(0, cx-2):cx+3]
        core = residual[head_box][self.allowed[bounds][head_box] > 0]
        brightness = float(np.percentile(core, 90)) if core.size else 0.
        threshold = max(13., brightness * .23)
        binary = cv2.compare(residual, round(threshold), cv2.CMP_GE)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        area = 0
        strength = 0.
        if count > 1:
            nearby = labels[max(0, cy-3):cy+4, max(0, cx-3):cx+4]
            components = np.unique(nearby)
            components = components[components > 0]
            if len(components):
                dominant = int(components[np.argmax(stats[components, cv2.CC_STAT_AREA])])
                area = int(stats[dominant, cv2.CC_STAT_AREA])
                component = labels == dominant
                values = residual[component]
                strength = float(np.sum(values, dtype=np.int64) - threshold * area)
        return _Measure(head.frame, brightness, area, strength)

    def _close_flight(self, flight: _Flight) -> None:
        heads = flight.heads
        if flight.too_long or flight.foreground_turn or len(heads) < 4:
            return
        start, end = heads[0].frame, heads[-1].frame
        held = sorted(frame for frame in flight.held_frames if start < frame < end)
        coverage = (len(heads) + len(held)) / (end - start + 1)
        if coverage < .68:
            return
        points = np.asarray([h.point for h in heads], dtype=np.float32)
        vx, vy, cx, cy = cv2.fitLine(points, cv2.DIST_L1, 0., .01, .01).ravel()
        axis = np.array([vx, vy])
        if np.dot(points[-1] - points[0], axis) < 0:
            axis *= -1.
        center = np.array([cx, cy])
        normal = np.array([-axis[1], axis[0]])
        along = (points - center) @ axis
        cross = (points - center) @ normal
        displacement = float(along[-1] - along[0])
        fit_error = float(np.quantile(np.abs(cross), .8))
        distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
        direction = float(displacement / max(1., distance.sum()))
        compact_count = sum(head.compact for head in heads)
        height, width = self.allowed.shape
        minimum_span = max(7., width * (.01 if len(heads) == 4 else .013))
        compact_fraction = compact_count / len(heads)
        if (displacement < minimum_span or direction < .86 or
                fit_error > max(1.8, displacement * .027) or compact_count < 4):
            return
        rate = np.diff(along) / np.diff([head.frame for head in heads])
        speed = float(np.median(rate))
        speed_stability = float(np.clip(1. - np.median(np.abs(rate - speed)) / max(.5, speed), 0., 1.))
        # A slowly wandering fixed light can produce a thin moving centroid.
        speed_floor = width * (.06 if end - start > self.info.fps * 2.5 else .022)
        if speed * self.info.fps < speed_floor or speed_stability < .52:
            return
        ends = np.stack((center + along[0] * axis, center + along[-1] * axis))
        normalized = np.clip(ends / (max(1, width-1), max(1, height-1)), 0., 1.).ravel().tolist()
        samples = list(zip(heads, flight.samples))
        ridges = [self._head_ridge(head, patch) for head, patch in samples]
        narrow = sum(ridge >= 3.8 and excess >= 8. for ridge, excess in ridges)
        weak_but_consistent = (len(heads) >= 7 and coverage >= .84 and fit_error <= .65 and
                               sum(ridge >= 2.2 and excess >= 8. for ridge, excess in ridges) >= 5)
        short_clean_move = (coverage >= .84 and direction >= .96 and fit_error <= .7
                            and speed_stability >= .73 and
                            sum(excess >= 8. and self._thin_head(head, patch)
                                for (head, patch), (_, excess) in zip(samples, ridges))
                            >= max(4, math.ceil(.84 * len(heads))))
        if narrow < 3 and not weak_but_consistent and not short_clean_move:
            # The edge of a broad moving light can have a compact temporal
            # difference. Require a local head above the source flanks.
            return
        if shares_foreground_motion(heads, flight.samples, flight.background, self.allowed, self.info.fps):
            return
        measurements = [self._measure(head, patch) for head, patch in samples]
        brightest = max(measurements, key=lambda row: (row.brightness, row.flux))
        largest = max(measurements, key=lambda row: (row.area, row.brightness))
        peak = max(measurements, key=lambda row: row.flux)
        flare_frame = next((row.frame for row in measurements
                            if largest.area >= 180 and row.area >= .62 * largest.area and
                            row.brightness >= .89 * brightest.brightness and row.flux >= .58 * peak.flux), None)
        shape = float(np.clip(.7 * direction + .3 * compact_fraction, 0., 1.))
        event = VideoEvent(frame=start, score=70, lines=[normalized], accepted=True)
        event.category = 'meteor'
        event.reason = '源帧中连续单向推进的头部'
        event.last_frame = end
        event.thumbnail_frame = peak.frame
        event.detected_brightness = round(brightest.brightness, 2)
        event.bright_area_px = round(largest.area * self.info.width / width * self.info.height / height, 2)
        event.source_motion_evidence = {
            'verified': True, 'flight_frames': end - start + 1,
            'direction': round(direction, 4), 'fit_error_px': round(fit_error, 3),
            'travel_px': round(displacement, 3), 'displacement_px': round(displacement, 3),
            'coverage': round(coverage, 4),
        }
        from meteor_track_physics import fit_point_psf

        # Fit raw residuals at the individual frame heads. The velocity
        # comes from the temporal observations, independent of local shape.
        sample_ranks = sorted(range(len(measurements)),
                              key=lambda index: measurements[index].brightness, reverse=True)[:6]
        psfs = []
        for index in sample_ranks:
            head, patch = samples[index]
            left, top = patch.bounds[1].start, patch.bounds[0].start
            x, y = round(head.x) - left, round(head.y) - top
            core = patch.residual[max(0, y-8):y+9, max(0, x-8):x+9]
            earlier = heads[max(0, index - 2)]
            later = heads[min(len(heads) - 1, index + 2)]
            fit = fit_point_psf(core, velocity=(later.x - earlier.x, later.y - earlier.y))
            if fit:
                psfs.append(fit)
        if psfs:
            event.track_evidence = [{
                key: round(float(np.median(values)), 3)
                for key in ("psf_fwhm_px", "psf_cross_fwhm_px", "psf_elongation", "psf_axis_match")
                if (values := [fit[key] for fit in psfs if key in fit])
            }]
        event._scan_tracker = self._identity
        event.track_lifecycle = {
            'flight_start_frame': start, 'flight_end_frame': end,
            'peak_frame': peak.frame, 'bright_area_frame': largest.frame,
            'peak_brightness_frame': brightest.frame, 'peak_flux_frame': peak.frame,
            'flare_onset_frame': flare_frame, 'afterglow_end_frame': None,
            'afterglow_right_censored': False,
            'support_frames': len(heads), 'coverage': round(coverage, 4),
            'travel_px': round(displacement, 3), 'displacement_px': round(displacement, 3),
            'direction': round(direction, 4), 'fit_error_px': round(fit_error, 3),
            'analysis_width': width, 'analysis_height': height,
            'speed_stability': round(speed_stability, 4), 'shape_coherence': round(shape, 4),
            'head_observations': [[h.frame, round(h.x, 2), round(h.y, 2)] for h in heads],
            'brightness_observations': [[row.frame, round(row.brightness, 2)] for row in measurements],
        }
        if held:
            event.track_lifecycle['held_frames'] = held
        # Use the narrow trajectory and a local flank rather than its flare's
        # full halo. That keeps unrelated ground changes out of the tail.
        pad = 21
        top, left = np.maximum(0, np.floor(ends.min(axis=0) - pad)).astype(int)[::-1]
        bottom, right = np.minimum((width, height), np.ceil(ends.max(axis=0) + pad + 1)).astype(int)[::-1]
        bounds = np.s_[top:bottom, left:right]
        yy, xx = np.ogrid[top:bottom, left:right]
        along_roi = (xx - center[0]) * axis[0] + (yy - center[1]) * axis[1]
        cross_roi = np.abs((xx - center[0]) * normal[0] + (yy - center[1]) * normal[1])
        span = ((along_roi >= along[0] - 2.) & (along_roi <= along[-1] + 4.) &
                (self.allowed[bounds] > 0))
        core = span & (cross_roi <= 4.)
        flanks = span & (cross_roi > 9.) & (cross_roi <= 16.)
        minimum_area = max(5, round(min(13., math.sqrt(largest.area) * .35)))
        glow = _Afterglow(event, bounds, _baseline(flight.background, bounds),
                          core, flanks, max(12., min(22., brightest.brightness * .1)), minimum_area, end)
        if near_exclusion(heads[-1], self.allowed):
            glow.turn_deadline = end + max(9, round(self.info.fps*.42))
            glow.turn_heads = tuple(heads)
        for frame, picture in self.recent:
            if end < frame < self.frame:
                self._observe_glow(glow, frame, picture)
        self.glows.append(glow)

    def _screen_turns(self) -> None:
        if not self.glows:
            return
        active = []
        for glow in self.glows:
            if glow.turn_deadline < 0:
                active.append(glow)
                continue
            turned = next((flight for flight in self.flights if not flight.foreground_turn
                           and reverses_near_exclusion(glow.turn_heads, flight.heads, self.recent,
                                                       self.allowed, self.info.fps)), None)
            if turned is not None:
                turned.foreground_turn = True
                continue
            if self.frame >= glow.turn_deadline:
                glow.turn_deadline = -1
                glow.turn_heads = ()
            active.append(glow)
        self.glows = active

    def _observe_glow(self, glow: _Afterglow, frame: int, image: np.ndarray) -> None:
        if frame - glow.latest > self.gap + 1:
            return
        signal = cv2.subtract(image[glow.bounds], glow.background)
        flank = signal[glow.flanks]
        threshold = glow.threshold + (float(np.percentile(flank, 78)) if flank.size else 0.)
        identified = (signal >= threshold) & glow.core
        if np.count_nonzero(identified) < glow.min_area or signal[identified].max() < threshold * 1.42:
            return
        previous = glow.previous_core
        if previous is not None and np.count_nonzero(previous & identified) < max(3, glow.min_area // 2):
            return
        glow.previous_core = identified
        glow.latest = frame
        glow.support += 1

    def _advance_glows(self, image: np.ndarray) -> None:
        fading = []
        for glow in self.glows:
            end = glow.event.track_lifecycle['flight_end_frame']
            expired = self.frame - end >= self.max_afterglow
            if self.frame > end:
                self._observe_glow(glow, self.frame, image)
            if glow.turn_deadline < 0 and (self.frame - glow.latest > self.gap or expired):
                self._finish_glow(glow, censored=expired and glow.latest == self.frame)
            else:
                fading.append(glow)
        self.glows = fading

    def _finish_glow(self, glow: _Afterglow, censored: bool) -> None:
        if glow.support >= self.min_glow_frames:
            glow.event.last_frame = glow.latest
            glow.event.track_lifecycle['afterglow_end_frame'] = glow.latest
            glow.event.track_lifecycle['afterglow_right_censored'] = censored
        self.events.append(glow.event)

    def finish(self) -> list[VideoEvent]:
        """Close the stream and mark a glow still visible at its final frame."""
        self._screen_turns()
        for flight in self.flights:
            self._close_flight(flight)
        for glow in self.glows:
            end = glow.event.track_lifecycle['flight_end_frame']
            if self.frame > end and glow.latest < self.frame:
                self._observe_glow(glow, self.frame, self.recent[-1][1])
            self._finish_glow(glow, censored=glow.latest == self.frame)
        self.flights.clear()
        self.glows.clear()
        return self.events


def _baseline(frames: tuple[np.ndarray, ...], bounds) -> np.ndarray:
    if len(frames) < 3:
        return frames[0][bounds]
    a, b, c = (frame[bounds] for frame in frames)
    return cv2.max(cv2.min(a, b), cv2.min(cv2.max(a, b), c))


def deduplicate_tracks(continuous: list[VideoEvent]) -> list[VideoEvent]:
    """Coalesce the same witnessed trajectory across decoder pre-roll."""
    ordered = sorted(continuous, key=lambda e:(e.frame, -e.last_frame))
    merged: list[VideoEvent] = []
    active: list[int] = []
    for event in ordered:
        heads = event.track_lifecycle['head_observations']
        current = {row[0]: row[1:] for row in heads}
        active = [index for index in active
                  if merged[index].track_lifecycle['flight_end_frame'] >= event.frame]
        duplicate = None
        for index in active:
            peer = merged[index]
            tracker = getattr(event, '_scan_tracker', None)
            if tracker is not None and tracker is getattr(peer, '_scan_tracker', None):
                continue
            past = peer.track_lifecycle['head_observations']
            overlap = [math.dist(row[1:], current[row[0]]) for row in past if row[0] in current]
            if len(overlap) >= 3 and np.quantile(overlap, .8) <= 1.25:
                duplicate = index
                break
        if duplicate is None:
            active.append(len(merged))
            merged.append(event)
        else:
            earlier = merged[duplicate]
            if (len(heads), event.last_frame - event.frame) > (
                    len(earlier.track_lifecycle['head_observations']),
                    earlier.last_frame - earlier.frame):
                merged[duplicate] = event

    return merged
