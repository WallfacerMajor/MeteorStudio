"""Schedule two source-ordered decode and tracking streams with checked seams."""
from __future__ import annotations

from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, fields, is_dataclass
from hashlib import sha256
from threading import Event
from time import monotonic

import numpy as np

from video_ground_mask import VideoGroundSamples


_MIN_REMAINING_SECONDS = 30
_SEEK_SECONDS = .75


class _Cancel:
    def __init__(self, *events):
        self.events = tuple(event for event in events if event is not None)

    def is_set(self):
        return any(event.is_set() for event in self.events)


@dataclass
class _Handoff:
    donor: _Lane
    helper: _Lane
    ready: dict[int, Event]
    stopped: Event
    cut: int | None = None
    accepted: bool = False
    reason: str | None = None
    attempted: list[int] = field(default_factory=list)

    def reject(self, reason):
        self.reason = reason
        self.stopped.set()


class _Lane:
    def __init__(self, mode, start, end, *, tracker, decode, consume, cancel, scene):
        self.mode, self.start, self.end = mode, start, end
        self.tracker, self.decode, self.consume, self.cancel = tracker, decode, consume, cancel
        self.scene = VideoGroundSamples() if scene else None
        self.cursor = start
        self.owned_candidates = 0
        self.reader = None
        self.error = None
        self.label = "等待显卡解码" if mode == "nvidia" else "CPU 解码"
        self.tail = deque(maxlen=5)
        self.pre_roll_tail = deque(maxlen=5)
        self.proofs = {}
        self.handoff = None
        self.helping = None
        self.scene_parts = [(start, self.scene)] if self.scene else []
        self.began = self.ended = None

    @property
    def horizon(self):
        tracker = self.tracker
        return tracker.max_flight + tracker.max_afterglow + tracker.lag + 4

    @property
    def rate(self):
        if self.began is None:
            return 0.
        elapsed = (self.ended or monotonic()) - self.began
        return (self.cursor - self.start) / max(.001, elapsed)

    def _set_label(self, kind):
        self.label = {"cpu": "CPU 解码", "nvidia": "显卡解码", "cpu_fallback": "CPU 解码"}.get(kind, kind)

    def _owned(self, end, handoff=True):
        cursor = self.cursor
        while end is None or cursor < end:
            if self.cancel.is_set():
                raise RuntimeError("扫描已取消")
            plan = self.handoff if handoff else None
            if (plan is not None and not plan.stopped.is_set() and cursor in plan.ready
                    and self._check_handoff(plan, cursor)):
                break
            if self.helping is not None and cursor in self.helping.ready:
                self._prove(cursor)
            image = next(self.reader, None)
            if image is None:
                break
            yield image
            cursor += 1
            self.cursor = cursor

    def _check_handoff(self, plan, cut):
        plan.attempted.append(cut)
        if not plan.ready[cut].wait(.25):
            reason = "接管解码尚未完成预卷"
        elif plan.helper.error is not None or cut not in plan.helper.proofs:
            plan.reject("接管解码失败")
            return False
        else:
            proof, _ = plan.helper.proofs[cut]
            local = _tracker_proof(self.tracker)
            if self.tracker.frame != cut - 1 or local[0] is None or proof[0] != local[0]:
                reason = "接管接缝帧或预卷历史不一致"
            elif proof[1] != local[1]:
                reason = "接缝的活动飞行或余晖状态不一致"
            else:
                plan.cut = cut
                plan.accepted = True
                return True
        if cut == next(reversed(plan.ready)):
            plan.reject(reason)
        return False

    def _prove(self, cut):
        self.proofs[cut] = (_tracker_proof(self.tracker), len(self.tracker.events))
        if self.scene is not None and cut != self.start:
            self.scene = VideoGroundSamples()
            self.scene_parts.append((cut, self.scene))
        self.helping.ready[cut].set()

    def run(self, *, bounded_reader=False, prove_seam=False):
        self.began = monotonic()
        decode_start = max(0, self.start - self.horizon)
        try:
            self.reader = self.decode(decode_start, self.end if bounded_reader else None,
                                      self.mode, self.cancel, self._set_label, precise=prove_seam)
            for index in range(decode_start, self.start):
                if self.cancel.is_set():
                    raise RuntimeError("扫描已取消")
                image = next(self.reader, None)
                if image is None:
                    raise RuntimeError("解码未返回完整接缝预卷")
                self.pre_roll_tail.append(image)
                self.tracker.feed(index, image)
            self.advance(self.end)
            if self.end is not None and self.cursor != self.end and not (self.handoff and self.handoff.accepted):
                raise RuntimeError("解码未返回完整片段")
            if prove_seam and self.end is None and self.cursor != self.tracker.info.frames:
                raise RuntimeError("接管末段帧数与视频时长不符")
        except Exception as error:
            self.error = error
        finally:
            self.ended = monotonic()
            if self.helping is not None:
                for ready in self.helping.ready.values():
                    ready.set()

    def advance(self, end, *, report=None, handoff=True):
        candidate_count = self.owned_candidates

        def update(_count, candidates):
            self.owned_candidates = candidate_count + candidates
            if report is not None:
                report()

        def observe(image):
            self.scene.observe(image)

        self.consume(self._owned(end, handoff), self.cursor, update, self.tracker,
                     self.tail, observe if self.scene else None, self.cancel)

    def close(self):
        close = getattr(self.reader, "close", None)
        if close is not None:
            close()


def _tracker_proof(tracker):
    arrays = {}

    def token(value):
        if isinstance(value, np.ndarray):
            key = id(value)
            if key not in arrays:
                digest = sha256(np.ascontiguousarray(value)).digest()
                arrays[key] = value.dtype.str, value.shape, digest
            return arrays[key]
        if is_dataclass(value):
            return type(value), tuple(token(getattr(value, field.name)) for field in fields(value))
        if isinstance(value, dict):
            return tuple((key, token(value[key])) for key in sorted(value))
        if isinstance(value, (list, tuple, deque)):
            return tuple(map(token, value))
        if isinstance(value, (set, frozenset)):
            return frozenset(map(token, value))
        return value

    history = token(tracker.recent) if len(tracker.recent) == tracker.recent.maxlen else None
    return history, token((tracker.flights, tracker.glows))


def _takeover_cut(fast, slow, total, fps, window):
    upper = slow.end if slow.end is not None else total
    remaining = upper - slow.cursor
    fast_rate, slow_rate = fast.rate, slow.rate
    if remaining < max(_MIN_REMAINING_SECONDS * fps, 2 * slow.horizon) or not fast_rate or not slow_rate:
        return None
    original = remaining / slow_rate
    warmup = slow.horizon / fast_rate + _SEEK_SECONDS
    balanced = (remaining + fast_rate * warmup) / (fast_rate + slow_rate)
    stolen = (int(max(0., (balanced - warmup) * fast_rate)) // window) * window
    cut = upper - stolen
    saved = original - max((cut - slow.cursor) / slow_rate, warmup + stolen / fast_rate)
    if stolen < 3 * window or cut - slow.cursor < 3 * window or saved < max(1., original * .12):
        return None
    return cut


def scan_hybrid(path, info, width, height, window, progress, cancel_event, scene, make_tracker, scan_stream,
                deduplicate):
    from video_decode import can_hybrid_decode, iter_segment_frames

    diagnostics = {"initial_split": None, "segments": [], "fallback": None, "handoff": None}
    info._hybrid_scan = diagnostics
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("扫描已取消")
    try:
        usable = can_hybrid_decode(path, info)
    except Exception as error:
        usable = False
        diagnostics["fallback"] = str(error)
    if not usable:
        diagnostics["fallback"] = diagnostics["fallback"] or "显卡并行解码不可用"
        progress(0., "显卡并行解码不可用，改用 CPU 解码")
        return None
    split = max(window, (round(info.frames * .64) // window) * window)
    diagnostics["initial_split"] = split
    if split >= info.frames - window:
        diagnostics["fallback"] = "视频太短"
        progress(0., "视频太短，改用 CPU 解码")
        return None

    local_cancel = Event()
    cancel = _Cancel(local_cancel, cancel_event)

    def decode(start, end, mode, stopped, status, *, precise):
        options = {"allow_fallback": False} if mode == "nvidia" else {}
        if precise:
            options["seek_half_frame"] = True
        return iter_segment_frames(path, info, width, height, start, end, mode, stopped, status, **options)

    def consume(frames, start, report, tracker, tail, observer, stopped):
        scan_stream(frames, start, window, stopped, report, tail,
                    tracker=tracker, finish=False, scene_observer=observer)

    def lane(mode, start, end, stopped=cancel):
        return _Lane(mode, start, end, tracker=make_tracker(), decode=decode, consume=consume,
                     cancel=stopped, scene=scene is not None)

    prefix = lane("cpu", 0, split)
    suffix = lane("nvidia", split, None)
    original = [prefix, suffix]
    lanes = original.copy()
    owned = original.copy()
    handoff = None
    count = 0
    callback_failed = False

    def publish(message=None):
        nonlocal count, callback_failed
        count = max(count, min(info.frames, sum(part.cursor - owned_start(part) for part in owned)))
        candidates = sum(part.owned_candidates for part in owned)
        labels = " + ".join(dict.fromkeys(part.label for part in owned))
        text = message or f"分析视频 {count}/{info.frames} 帧，已验证运动轨迹 {candidates}（{labels}）"
        try:
            progress(min(99., count / info.frames * 100.), text)
        except Exception:
            callback_failed = True
            local_cancel.set()
            raise

    def check_cancel():
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("扫描已取消")

    def record_handoff():
        if handoff is not None:
            diagnostics["handoff"].update(accepted=handoff.accepted and handoff.reason is None,
                                          reason=handoff.reason, attempted_cuts=handoff.attempted)
            if handoff.cut is not None:
                diagnostics["handoff"]["cut"] = handoff.cut

    def owned_start(part):
        return handoff.cut if handoff is not None and part is handoff.helper else part.start

    pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="meteor-scan")
    try:
        futures = {pool.submit(part.run): part for part in original}
        pending = set(futures)
        tried = False
        while pending:
            check_cancel()
            done, pending = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
            for finished in done:
                finished.result()
                if handoff is not None and futures[finished] is handoff.donor:
                    if not handoff.accepted and not handoff.stopped.is_set():
                        handoff.reject("原解码已越过接管窗口")
            if prefix.error is not None:
                raise prefix.error
            if not tried and len(pending) == 1 and done:
                tried = True
                fast, slow = futures[next(iter(done))], futures[next(iter(pending))]
                cut = (_takeover_cut(fast, slow, info.frames, info.fps, window)
                       if fast.error is None and slow.error is None else None)
                if cut is not None:
                    stopped = Event()
                    helper = lane(fast.mode, cut, slow.end, _Cancel(local_cancel, cancel_event, stopped))
                    upper = slow.end if slow.end is not None else info.frames
                    last_cut = min(cut + 3 * window, upper - 2 * window)
                    ready = {point: Event() for point in range(cut, last_cut + 1, window)}
                    handoff = _Handoff(slow, helper, ready, stopped)
                    slow.handoff = handoff
                    helper.helping = handoff
                    diagnostics["handoff"] = {"mode": helper.mode, "cut": cut, "donor": slow.mode,
                                              "rates": {part.mode: part.rate for part in original}}
                    lanes.append(helper)
                    task = pool.submit(helper.run, bounded_reader=True, prove_seam=True)
                    futures[task] = helper
                    pending.add(task)
            if handoff is not None and handoff.accepted and handoff.reason is None and len(owned) == 2:
                owned.append(handoff.helper)
                publish(f"后段动态接管：{handoff.helper.label}从第 {handoff.cut} 帧继续分析")
            publish()
        check_cancel()

        if handoff is not None and handoff.accepted and handoff.helper.error is not None:
            handoff.reject(str(handoff.helper.error))
            owned = original.copy()
            publish("接管未完成，原解码继续分析")
            handoff.donor.advance(handoff.donor.end, report=publish, handoff=False)
            if handoff.donor.end is not None and handoff.donor.cursor != handoff.donor.end:
                raise RuntimeError("原解码未返回完整片段")
        record_handoff()
        owned.sort(key=owned_start)
        try:
            if suffix.error is not None:
                raise suffix.error
            before = owned[owned.index(suffix) - 1]
            if (len(before.tail) != 5 or len(suffix.pre_roll_tail) != 5 or
                    any(not np.array_equal(a, b) for a, b in zip(before.tail, suffix.pre_roll_tail))):
                raise RuntimeError("并行解码接缝画面不一致")
            total = sum(part.cursor - owned_start(part) for part in owned)
            tolerance = max(3, round(info.fps * .25))
            if abs(total - info.frames) > tolerance:
                raise RuntimeError("并行解码末段帧数与视频时长不符")
        except Exception as error:
            diagnostics["fallback"] = str(error)
            if handoff is not None and handoff.reason is None:
                handoff.reject("双路校验失败，使用原 CPU 解码连续复核")
                record_handoff()
            owned = [prefix]
            publish(f"显卡分段未通过校验，保留首段并从第 {prefix.cursor} 帧继续 CPU 分析：{error}")
            before = prefix.cursor
            prefix.advance(None, report=publish, handoff=False)
            if prefix.cursor == before:
                raise RuntimeError("CPU 解码未返回剩余视频画面")

        result = []
        for part in owned:
            if handoff is not None and handoff.helper in owned:
                if part is handoff.donor:
                    result.extend(part.tracker.events)
                    continue
                if part is handoff.helper:
                    _, completed = part.proofs[handoff.cut]
                    result.extend(part.tracker.finish()[completed:])
                    continue
            events = part.tracker.finish()
            result.extend(events)
        events = deduplicate(result)
        for part in owned:
            if scene is not None:
                for begin, samples in part.scene_parts:
                    if begin >= owned_start(part):
                        scene.merge(samples)
        diagnostics["segments"] = [{"mode": part.mode, "start": owned_start(part), "end": part.cursor} for part in owned]
        if scene is not None:
            diagnostics["ground_samples"] = scene.variance.count
        return events
    except Exception as error:
        local_cancel.set()
        if callback_failed:
            raise
        check_cancel()
        diagnostics["fallback"] = str(error)
        publish(f"并行扫描失败，改用 CPU 重扫：{error}")
        return None
    finally:
        local_cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)
        for part in lanes:
            part.close()
