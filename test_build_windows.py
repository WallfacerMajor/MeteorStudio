"""Packaging configuration for the Qt workbench."""

import os
import tempfile
import unittest
from pathlib import Path

from build_windows_qt import HIDDEN_IMPORTS, ROOT, _arguments


class WindowsBuildConfigurationTests(unittest.TestCase):
    def test_build_uses_qt_entry_and_keeps_runtime_resources(self):
        with tempfile.TemporaryDirectory() as temporary:
            stage = Path(temporary)
            arguments = _arguments(stage, stage / "icon.ico", stage / "star-reduction",
                                   stage / "ffmpeg.exe", stage / "ffprobe.exe")
            binaries = [value for flag, value in zip(arguments, arguments[1:]) if flag == "--add-binary"]
            self.assertEqual(binaries, [f"{stage / name}{os.pathsep}."
                                        for name in ("ffmpeg.exe", "ffprobe.exe")])
        self.assertEqual(arguments[-1], str(ROOT / "run_studio_qt.py"))
        self.assertIn("--windowed", arguments)
        self.assertEqual(arguments[arguments.index("--collect-data") + 1], "setuptools._vendor.jaraco.text")

    def test_dynamically_loaded_workspaces_are_collected(self):
        self.assertTrue({
            "studio_qt.modules.alignment_module",
            "studio_qt.modules.darkroom_module",
            "studio_qt.modules.live_video_module",
            "studio_qt.modules.timelapse_video_module",
            "studio_qt.packaged_smoke",
        }.issubset(HIDDEN_IMPORTS))


if __name__ == "__main__":
    unittest.main()
