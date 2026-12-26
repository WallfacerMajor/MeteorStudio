"""Focused R36 Windows FFmpeg child-process and error behavior checks."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import unittest
from threading import Event

from video_clip_export import _run
from video_meteor import ffmpeg_subprocess_flags


class NoConsoleTests(unittest.TestCase):
    def test_platform_flags_and_stderr(self):
        expected = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.assertEqual(ffmpeg_subprocess_flags(), expected)
        with self.assertRaisesRegex(RuntimeError, "R36 stderr sentinel"):
            _run([sys.executable, "-c",
                  "import sys;sys.stderr.write('R36 stderr sentinel');sys.exit(7)"],
                 lambda *_: None, 0, "error test")

    def test_cancel_still_terminates_child(self):
        cancel = Event()
        cancel.set()
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "任务已取消"):
            _run([sys.executable, "-c", "import time;time.sleep(10)"],
                 lambda *_: None, 0, "cancel test", cancel)
        self.assertLess(time.monotonic() - started, 3)


if __name__ == "__main__":
    unittest.main()
