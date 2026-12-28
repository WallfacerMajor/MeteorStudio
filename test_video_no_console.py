"""Focused R36 Windows FFmpeg child-process and error behavior checks."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import unittest
from threading import Event
from unittest.mock import patch

from video_clip_export import _run
from video_keyframes import probe_json
from video_meteor_core import ffmpeg_subprocess_flags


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

    def test_external_environment_reaches_encoder_and_probe(self):
        environment = os.environ | {"METEOR_VIDEO_TEST_ENV": "external-tool"}
        with patch("platform_utils.external_program_environment", return_value=environment) as configure:
            with self.assertRaisesRegex(RuntimeError, "external-tool"):
                _run([sys.executable, "-c", "import os,sys;sys.exit(os.environ['METEOR_VIDEO_TEST_ENV'])"],
                     lambda *_: None, 0, "environment test")
            with patch("video_keyframes.subprocess.run", return_value=subprocess.CompletedProcess(
                    args=[], returncode=0, stdout=b'{}')) as run:
                self.assertEqual(probe_json("ffprobe", "video.avi", "-show_streams"), {})
            run.assert_called_once()
            self.assertIs(run.call_args.kwargs["env"], environment)
        self.assertEqual([call.args[0] for call in configure.call_args_list], [sys.executable, "ffprobe"])


if __name__ == "__main__":
    unittest.main()
