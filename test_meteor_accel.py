"""The opt-in GPU launcher preserves CLI paths and never retries a job."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import meteor_accel


class AcceleratorLauncherTests(unittest.TestCase):
    def test_external_cwd_and_user_error_do_not_rerun(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch("meteor_accel._runtime_status", return_value={"ok": True}), \
             patch("meteor_accel.subprocess.call", return_value=78) as called, \
             patch("os.chdir"):
            relative = "输入/夜空 01.png"
            with patch("pathlib.Path.cwd", return_value=Path(directory)):
                result = meteor_accel.main(["--fallback-cpu", "cli", "run", "photo.scan", "--input", relative])
            self.assertEqual(result, 78)
            called.assert_called_once()
            self.assertNotIn("cwd", called.call_args.kwargs)
            self.assertEqual(called.call_args.args[0][-1], relative)

    def test_cpu_fallback_only_before_job_starts(self):
        with patch("meteor_accel._runtime_status", side_effect=RuntimeError("no GPU")), \
             patch("meteor_accel.subprocess.call", return_value=0) as called, \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(meteor_accel.main(["cli", "list"]), meteor_accel.UNAVAILABLE)
            called.assert_not_called()
            self.assertEqual(meteor_accel.main(["--fallback-cpu", "cli", "list"]), 0)
            self.assertEqual(called.call_count, 1)
            self.assertEqual(called.call_args.args[0][1], str(meteor_accel.ROOT / "meteor_cli.py"))


if __name__ == "__main__":
    unittest.main()
