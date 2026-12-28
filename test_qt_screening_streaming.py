"""Focused review, stage-order and cache regressions for the Qt screener."""
from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch

import numpy as np

from meteor_screening_core import (ScreeningCandidate, ScreeningResult, ScreeningSource,
                                   _ScreeningKeyWindow, _screening_identity,
                                   run_screening_analysis, screening_incremental_keys)
from background_tasks import CancellationToken
from studio_qt.modules.screening_review import PhotoReview, TrackDecision, apply_review


class ReviewGeometryTest(unittest.TestCase):
    def test_manual_drawing_retains_exact_geometry_without_moving_review_to_neighbor(self):
        drawing = ScreeningCandidate((100, 200), (460, 240), 100, label="meteor", manual=True)
        rejected = ScreeningCandidate((140, 420), (460, 425), 80, label="not_meteor")
        manual = TrackDecision.create(drawing, 1600, 1000)
        negative = TrackDecision.create(rejected, 1600, 1000)
        review = PhotoReview(decision="reject", tracks=(manual, negative))
        shifted = ScreeningCandidate((101, 200), (461, 240), 69, features=[2],
                                     classification_start=(101, 200), classification_end=(461, 240))
        adjacent = ScreeningCandidate((140, 429), (460, 434), 91)
        raw = asdict(ScreeningResult("photo.png", [shifted, adjacent], 91,
                                     analysis_width=1600, analysis_height=1000))
        resolved, identities = apply_review(raw, review)
        self.assertEqual(identities, [manual.identity, None, negative.identity])
        self.assertEqual([track.label for track in resolved.candidates], ["meteor", "", "not_meteor"])
        restored_drawing = resolved.candidates[0]
        self.assertEqual((restored_drawing.start, restored_drawing.end), (drawing.start, drawing.end))
        self.assertTrue(restored_drawing.manual)
        self.assertEqual(restored_drawing.score, 100)
        self.assertEqual(restored_drawing.features, [])
        self.assertIsNone(restored_drawing.classification_start)
        self.assertIsNone(restored_drawing.classification_end)
        self.assertEqual(raw["candidates"][0]["features"], [2])
        self.assertEqual(review.decision, "reject")

    def test_unreadable_frame_preserves_only_explicit_reviews(self):
        accepted = ScreeningCandidate((10, 20), (65, 35), 78, label="meteor")
        record = TrackDecision.create(accepted, 1200, 800)
        raw = asdict(ScreeningResult("photo.png", [], 0, note="读取失败，待复核"))
        resolved, identities = apply_review(raw, PhotoReview(decision="accept", tracks=(record,)))
        candidate, = resolved.candidates
        self.assertEqual(identities, [record.identity])
        self.assertEqual((candidate.start, candidate.end, candidate.label), (accepted.start, accepted.end, "meteor"))
        self.assertEqual(candidate.temporal_status, "human_review_unmatched")
        self.assertEqual((resolved.analysis_width, resolved.analysis_height), (1200, 800))
        self.assertEqual(resolved.score, 0)
        self.assertEqual(resolved.note, "读取失败，待复核")

    def test_unique_reversed_resized_track_and_ambiguous_neighbors(self):
        anchor = ScreeningCandidate((150, 120), (280, 200), 88, label="not_meteor")
        record = TrackDecision.create(anchor, 1000, 800)
        review = PhotoReview(tracks=(record,))
        reversed_track = ScreeningCandidate((560, 400), (300, 240), 76)
        other = ScreeningCandidate((320, 280), (560, 440), 59)
        raw = asdict(ScreeningResult("a", [other, reversed_track], 76,
                                     analysis_width=1999, analysis_height=1599))
        resolved, ids = apply_review(raw, review)
        self.assertEqual(ids, [None, record.identity])
        self.assertEqual([track.label for track in resolved.candidates], ["", "not_meteor"])
        self.assertEqual(raw["candidates"][1]["label"], "")

        close_track = ScreeningCandidate((301, 240), (560, 399), 81)
        raw = asdict(ScreeningResult("a", [close_track, reversed_track], 81,
                                     analysis_width=1999, analysis_height=1599))
        resolved, ids = apply_review(raw, review)
        self.assertEqual(ids, [None, None, record.identity])
        self.assertEqual([track.label for track in resolved.candidates], ["", "", "not_meteor"])
        self.assertEqual(resolved.candidates[-1].temporal_status, "human_review_unmatched")

    def test_full_hash_neighborhood_keys_equal_eager_and_account_for_modified_body(self):
        with TemporaryDirectory() as directory:
            files = []
            for i in range(11):
                source = Path(directory) / f"{i}.arw"
                source.write_bytes(bytes([i]) * ((2 << 20) + 5))
                files.append(ScreeningSource(source, source))
            token = CancellationToken("test", 1)
            keys = _ScreeningKeyWindow(files, "标准两阶段", "m", token)
            with patch("meteor_screening_core._screening_identity", wraps=_screening_identity) as identify:
                first = keys.resolve([2])
                self.assertEqual(identify.call_count, 6)
                incremental = {**first, **keys.resolve([10, 0, 1, 3, 4, 5, 6, 7, 8, 9])}
                self.assertEqual(identify.call_count, 11)
            eager = screening_incremental_keys(files, "标准两阶段", "m", token)
            self.assertEqual([incremental[i] for i in range(11)], eager)
            changed = files[5].path
            state = changed.stat()
            with changed.open("r+b") as output:
                output.seek(1 << 20)
                output.write(b"X")
            os.utime(changed, ns=(state.st_atime_ns, state.st_mtime_ns))
            keys = _ScreeningKeyWindow(files, "标准两阶段", "m", token)
            updated = keys.resolve(range(11))
            self.assertEqual([index for index, old in enumerate(eager) if old != updated[index]], list(range(2, 9)))

    def test_raw_stream_begins_during_later_hashes_and_only_reuses_verified_checkpoint_windows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            source.mkdir()
            items = []
            for index in range(12):
                path = source / f"frame{index:02}.arw"
                path.write_bytes(bytes([index]) * 200)
                items.append(ScreeningSource(path, path))
            checkpoint = root / "checkpoint.json"
            environment = {"METEOR_CACHE_DISABLE": "1", "METEOR_DISABLE_PRETRAINED": "1",
                           "METEOR_CACHE_DIR": str(root / "cache"), "LOCALAPPDATA": str(root / "local")}

            def run(stream, identity=_screening_identity, on_event=lambda _event: None):
                events = []

                def emit(event):
                    events.append(event)
                    on_event(event)

                with (patch.dict(os.environ, environment),
                      patch("meteor_screening_core._screening_identity", side_effect=identity),
                      patch("meteor_composer_core.detect_trails", return_value=([], 0))):
                    run_screening_analysis(
                        source, 1, str(source), CancellationToken("raw-stream", 1), "快速预筛",
                        checkpoint, emit, 16 << 20, selected_sources=tuple(items), stream=stream,
                        proxy_reader=lambda path, _proxy: np.full((40, 60, 3), path.read_bytes()[0], np.uint8))
                self.assertFalse([event[3] for event in events if event[0] == "analysis_error"])
                finished = next(event for event in events if event[0] == "analysis_finished")
                return [asdict(item) for item in finished[3]], finished[6]["incremental_cache"]

            eager, _ = run(False)
            warm, reused = run(True)
            self.assertEqual(warm, eager)
            self.assertEqual(reused["first_pass_computed"], 0)
            changed = items[5].path
            old_state = changed.stat()
            changed.write_bytes(b"A" + changed.read_bytes()[1:])
            os.utime(changed, ns=(old_state.st_atime_ns, old_state.st_mtime_ns))
            _, updated = run(True)
            self.assertEqual(updated["first_pass_computed"], 7)

            checkpoint.unlink()
            can_finish_later = Event()
            delayed_hash_started = Event()
            first_observation = []
            def identity(item):
                if item.path == items[4].path:
                    delayed_hash_started.set()
                    can_finish_later.wait(timeout=6)
                return _screening_identity(item)

            def on_event(event):
                if event[0] == "analysis_snapshot" and not first_observation:
                    first_observation.append((delayed_hash_started.is_set(), not can_finish_later.is_set(),
                                              json.loads(event[4][0])["path"]))
                    can_finish_later.set()

            run(True, identity, on_event)
            self.assertEqual(first_observation, [(True, True, str(items[0].path))])


class ScreeningProxyTest(unittest.TestCase):
    def test_display_reuses_analyzed_pixels_but_analysis_rejects_previous_generation(self):
        from studio_qt.modules.screening_proxy import ScreeningProxyCache
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.arw"
            path.write_bytes(b"sample")
            cache = ScreeningProxyCache(budget=128)
            with patch("studio_qt.modules.screening_proxy.screening_fast_preview",
                       side_effect=lambda *_args, **_kwargs: np.zeros((4, 6, 3), np.uint8)) as decode:
                unverified = cache.display(path)
                cache.start_analysis(1)
                analyzed = cache.analyze(path, path, 1)
                self.assertIsNot(unverified, analyzed)
                self.assertIs(cache.display(path), analyzed)
                self.assertIs(cache.analyze(path, path, 1), analyzed)
                self.assertEqual(decode.call_count, 2)
                cache.start_analysis(2)
                self.assertIsNot(cache.analyze(path, path, 2), analyzed)
                self.assertEqual(decode.call_count, 3)
                self.assertLessEqual(cache._bytes, cache.budget)


class StreamingQtTest(unittest.TestCase):
    def test_filmstrip_uses_video_cover_from_module(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QApplication
        from studio_qt.widgets.filmstrip import Filmstrip

        app = QApplication.instance() or QApplication([])
        filmstrip = Filmstrip()
        item = {"path": "capture.mp4", "kind": "video"}
        filmstrip.set_items([item])
        self.assertEqual(filmstrip.count.text(), "1 个视频")
        self.assertIsNone(filmstrip.thumbnail(item))
        frame = QImage(192, 108, QImage.Format.Format_RGB32)
        filmstrip.set_items([{**item, "thumbnail": frame}])
        self.assertIs(filmstrip.thumbnail(filmstrip.model.items[0]), frame)
        self.assertFalse(filmstrip._pending)
        filmstrip.close()
        app.processEvents()

    def test_real_canvas_click_and_keyboard_with_reordered_stage_and_stale_generation(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PIL import Image
        from PySide6.QtCore import QEvent, QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget
        from studio_qt.modules.screening_module import ScreeningModule
        from studio_qt.widgets.filmstrip import Filmstrip

        class Host(QWidget):
            def __init__(self, root):
                super().__init__()
                self.autosave_path = root / "autosave.json"
                self.errors = []
                self.filmstrip = Filmstrip(self)
                self.screening = ScreeningModule(self)
                layout = QVBoxLayout(self)
                layout.addWidget(self.screening)
                layout.addWidget(self.filmstrip)
                self.screening.canvas.installEventFilter(self)

            def eventFilter(self, target, event):
                if target is self.screening.canvas and event.type() == QEvent.Type.KeyPress:
                    if self.screening.handle_key(event):
                        return True
                return super().eventFilter(target, event)

            def set_filmstrip(self, module, items, current_path, *, preserve_scroll=False):
                self.filmstrip.set_items(items, current_path, preserve_scroll=preserve_scroll)

            def show_error(self, message, details, *, module=None):
                self.errors.append((message, details))

            def show_status(self, *_, module=None):
                pass

            changed = remember_view = update_export_action = set_image_info = show_status
            open_export = show_progress = show_status

        app = QApplication.instance() or QApplication([])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / f"frame{i:02}.png" for i in range(3)]
            for path in paths:
                Image.new("RGB", (400, 320), (20, 22, 26)).save(path)
            window = Host(root)
            window.resize(1280, 800)
            window.show()
            module = window.screening

            def until(condition, timeout=5):
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline and not condition():
                    QTest.qWait(15)
                self.assertTrue(condition())

            def send(generation, stage, path, tracks):
                result = ScreeningResult(str(path), tracks, max((c.score for c in tracks), default=0),
                                         analysis_width=400, analysis_height=320)
                payload = json.dumps(asdict(result)).encode("utf-8")
                module._signals.progress.emit(("analysis_snapshot", generation, str(root), stage, (payload,)))

            try:
                module.import_paths(paths)
                until(lambda: len(module.results) == 3 and module.canvas.image_size == (400, 320))
                self.assertEqual(module.current_path, str(paths[0]))
                generation = module._generation
                module.analysis_running = True
                module.analysis_token = CancellationToken("test", generation)
                a = ScreeningCandidate((65, 70), (155, 110), 82)
                b = ScreeningCandidate((240, 190), (320, 235), 73)
                send(generation, "first_pass", paths[0], [a, b])
                send(generation, "first_pass", paths[1], [a])
                until(lambda: module.candidate_list.count() == 2)
                module.sort.setCurrentIndex(2)
                module.filters.button(1).click()
                module.canvas.center_on((210, 180), zoom=1.8)
                rect = module.canvas.display_rect()
                point = module.canvas.widget_point(QPointF(280, 212.5)).toPoint()
                QTest.mouseClick(module.canvas, Qt.MouseButton.LeftButton, pos=point)
                self.assertEqual(module.active_candidate, 1)
                QTest.keyClick(module.canvas, Qt.Key.Key_2)
                self.assertTrue(module.can_undo())
                self.assertFalse(module.can_export())

                send(generation, "refine", paths[0], [b, a])
                send(generation - 1, "weak_review", paths[0], [])
                until(lambda: module.active_candidate == 0)
                self.assertEqual(module.by_path[str(paths[0])].candidates[0].label, "not_meteor")
                self.assertEqual(module.canvas.display_rect(), rect)
                self.assertEqual(module.current_path, str(paths[0]))
                send(generation, "temporal", paths[0], [b])
                send(generation, "first_pass", paths[0], [a])
                until(lambda: len(module.by_path[str(paths[0])].candidates) == 1)
                self.assertEqual(module.current_path, str(paths[0]))
                self.assertEqual(module.canvas.display_rect(), rect)
                self.assertEqual(window.filmstrip.view.currentIndex().data(), paths[0].name)
                module.undo()
                self.assertEqual(module.by_path[str(paths[0])].candidates[0].label, "")
                module.redo()
                self.assertEqual(module.by_path[str(paths[0])].candidates[0].label, "not_meteor")

                module.auto_next.setChecked(True)
                QTest.keyClick(module.canvas, Qt.Key.Key_P)
                self.assertEqual(module.current_path, str(paths[1]))
                self.assertEqual(module.decision_sources[str(paths[0])], "manual")
                self.assertEqual(module.by_path[str(paths[1])].candidates[0].label, "")
                reviews = module.dump_state()["reviews"]
                self.assertTrue(reviews[str(paths[0])]["tracks"])
                self.assertEqual(window.errors, [])

                detail = "decoder detail"
                module._signals.result.emit(("analysis", generation), (
                    module.analysis_token,
                    ("analysis_error", generation, str(root), "frame failed", detail),
                ))
                until(lambda: bool(window.errors))
                self.assertEqual(window.errors, [("分析未完成：frame failed", detail)])
                self.assertFalse(module.analysis_running)
                self.assertEqual(module.dump_state()["reviews"], reviews)
                self.assertEqual(module.decision_sources[str(paths[0])], "manual")
                retained, = module.by_path[str(paths[0])].candidates
                self.assertEqual(retained.label, "not_meteor")
            finally:
                module.shutdown()
                module.analysis_running = False
                module.analysis_token = None
                window.close()
                app.processEvents()


if __name__ == "__main__":
    unittest.main()
