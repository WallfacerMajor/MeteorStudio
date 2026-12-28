"""Visible-only source-frame thumbnails and replayable Qt meteor cards."""
from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import studio_qt
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from studio_qt.widgets.filmstrip import Filmstrip


class VideoClipFilmstripTests(unittest.TestCase):
    def test_only_visible_cards_decode_and_same_card_can_replay(self):
        app = QApplication.instance() or QApplication([])
        strip = Filmstrip()
        strip.resize(700, 115)
        strip.show()
        selected = []
        strip.pathSelected.connect(selected.append)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        media = Path(directory.name) / "source.mp4"
        media.touch()
        source = str(media)
        items = [{"path": source, "kind": "video", "title": "原视频"}]
        items += [{"path": f"clip:{index}", "kind": "video_clip", "title": f"#{index}",
                   "video_clip_source": source, "video_clip_frame": index,
                   "video_clip_crop": None} for index in range(300)]
        reads = []

        def read(_source, frame):
            reads.append(frame)
            return np.full((24, 40, 3), frame % 256, np.uint8)

        try:
            with patch("video_meteor_core.read_video_frame", side_effect=read):
                strip.set_items(items, source)
                for _ in range(50):
                    app.processEvents()
                    if reads and not strip._pending:
                        break
                    QTest.qWait(20)
                self.assertGreater(len(reads), 0)
                self.assertLess(len(reads), 15)
                self.assertNotIn(299, reads)
                target = strip.model.index(1)
                position = strip.view.visualRect(target).center()
                QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, pos=position)
                QTest.mouseClick(strip.view.viewport(), Qt.MouseButton.LeftButton, pos=position)
                self.assertEqual(selected[-2:], ["clip:0", "clip:0"])
        finally:
            strip.hide()
            strip._pool.waitForDone(1000)


if __name__ == "__main__":
    unittest.main()
