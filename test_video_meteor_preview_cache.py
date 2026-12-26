"""Video preview reader lifecycle without constructing a Tk window."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from video_meteor import VideoEvent, VideoMeteorWindow


class _Var:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class _FakeReader:
    instances = []
    dimensions = (7680, 4320)
    fail = False
    metadata_fail = False

    def __init__(self, path, capacity):
        self.path = path
        self.capacity = capacity
        self.closed = False
        def get(prop):
            if self.metadata_fail:
                raise ValueError("metadata failed")
            return self.dimensions[0] if prop == 3 else self.dimensions[1]
        self.capture = SimpleNamespace(get=get)
        self.instances.append(self)

    def read(self, index):
        if self.fail:
            raise ValueError("decode failed")
        return np.full((2, 2, 3), index, dtype=np.uint8)

    def close(self):
        self.closed = True


class _Window:
    _close_source_frame_reader = VideoMeteorWindow._close_source_frame_reader
    _video_path_changed = VideoMeteorWindow._video_path_changed
    _load_current_frame = VideoMeteorWindow._load_current_frame

    def __init__(self, path):
        self.video_path = _Var(str(path))
        self.source_offset = _Var(0)
        self.status = _Var("")
        self.current_event = VideoEvent(frame=1, score=70)
        self.info = None
        self.preview_frame = None
        self.preview_photo = None
        self._source_frame_reader = None
        self._source_frame_identity = None
        self._source_reader_idle_after_id = None
        self._preview_background_cache = {"old": np.zeros((1, 1, 3), np.uint8)}
        self._live_renderer = SimpleNamespace(key="old", pending=("old",))
        self.callbacks = {}
        self.cancelled = []
        self._next_timer = 0

    def after(self, delay, callback):
        self._next_timer += 1
        timer = f"timer-{self._next_timer}"
        self.callbacks[timer] = (delay, callback)
        return timer

    def after_cancel(self, timer):
        self.cancelled.append(timer)
        self.callbacks.pop(timer, None)

    def _render_current(self):
        pass

    def _sync_empty_video(self):
        pass

    def _current_settings(self):
        return SimpleNamespace(mask_width=2, mask_feather=0)


class PreviewCacheTests(unittest.TestCase):
    def setUp(self):
        _FakeReader.instances = []
        _FakeReader.dimensions = (7680, 4320)
        _FakeReader.fail = False
        _FakeReader.metadata_fail = False

    def test_nearby_frames_memory_budget_and_idle_release(self):
        with tempfile.TemporaryDirectory() as folder, patch("video_meteor._CachedFrameReader", _FakeReader):
            path = Path(folder) / "source.mp4"
            path.write_bytes(b"source")
            window = _Window(path)
            window._load_current_frame()
            first = _FakeReader.instances[0]
            self.assertEqual(first.capacity, 1)  # One 8K decoded frame, never a fixed 3-frame cache.
            self.assertEqual(int(window.preview_frame[0, 0, 0]), 1)
            window.source_offset.set(1)
            window._load_current_frame()
            self.assertIs(window._source_frame_reader, first)
            self.assertEqual(int(window.preview_frame[0, 0, 0]), 2)
            self.assertEqual(len(_FakeReader.instances), 1)
            self.assertEqual(len(window.cancelled), 1)
            timer = window._source_reader_idle_after_id
            delay, callback = window.callbacks[timer]
            self.assertEqual(delay, 3_000)
            callback()
            self.assertTrue(first.closed)
            self.assertIsNone(window._source_frame_reader)
            self.assertIsNone(window._source_reader_idle_after_id)

    def test_source_change_and_replacement_invalidate_reader_and_pending_preview(self):
        with tempfile.TemporaryDirectory() as folder, patch("video_meteor._CachedFrameReader", _FakeReader):
            path = Path(folder) / "source.mp4"
            path.write_bytes(b"original")
            window = _Window(path)
            window._load_current_frame()
            first = _FakeReader.instances[0]
            replacement = Path(folder) / "replacement.mp4"
            replacement.write_bytes(b"replacement")
            replacement.replace(path)
            window._load_current_frame()
            self.assertTrue(first.closed)
            self.assertIs(window._source_frame_reader, _FakeReader.instances[1])
            window._video_path_changed()
            self.assertTrue(_FakeReader.instances[1].closed)
            self.assertIsNone(window.preview_frame)
            self.assertIsNone(window._live_renderer.pending)
            self.assertNotEqual(window._live_renderer.key, "old")
            self.assertEqual(window._preview_background_cache, {})

    def test_decode_error_releases_reader(self):
        with tempfile.TemporaryDirectory() as folder, patch("video_meteor._CachedFrameReader", _FakeReader):
            path = Path(folder) / "source.mp4"
            path.write_bytes(b"source")
            window = _Window(path)
            _FakeReader.fail = True
            window._load_current_frame()
            self.assertIn("decode failed", window.status.get())
            self.assertTrue(_FakeReader.instances[0].closed)
            self.assertIsNone(window._source_frame_reader)

    def test_decoder_metadata_error_releases_open_handle(self):
        with tempfile.TemporaryDirectory() as folder, patch("video_meteor._CachedFrameReader", _FakeReader):
            path = Path(folder) / "source.mp4"
            path.write_bytes(b"source")
            window = _Window(path)
            _FakeReader.metadata_fail = True
            window._load_current_frame()
            self.assertIn("metadata failed", window.status.get())
            self.assertTrue(_FakeReader.instances[0].closed)

    def test_single_video_background_reads_neighbor_frames_with_one_decoder(self):
        with tempfile.TemporaryDirectory() as folder, patch("video_meteor._CachedFrameReader", _FakeReader):
            path = Path(folder) / "source.mp4"
            path.write_bytes(b"source")
            window = _Window(path)
            window.preview_frame = np.full((2, 2, 3), 1, np.uint8)
            window.preview_mode = _Var("blend")
            window.clean_video_path = _Var("")
            window.input_mode_label = _Var("仅视频（前后帧估算背景）")
            window.info = SimpleNamespace(frames=4)
            backgrounds = []

            def capture_layer(_event, _frame, background, _settings, _offset):
                backgrounds.append(background.copy())
                return None

            with patch("video_meteor.build_residual_layer", capture_layer), \
                    patch("video_meteor.resolve_settings", lambda event, defaults: defaults):
                first = VideoMeteorWindow._preview_array(window)
                second = VideoMeteorWindow._preview_array(window)
            self.assertTrue(np.array_equal(first, window.preview_frame))
            self.assertTrue(np.array_equal(second, window.preview_frame))
            self.assertEqual(len(_FakeReader.instances), 1)
            self.assertTrue(_FakeReader.instances[0].closed)
            self.assertEqual(int(backgrounds[0][0, 0, 0]), 1)
            self.assertTrue(np.array_equal(backgrounds[0], backgrounds[1]))


if __name__ == "__main__":
    unittest.main()
