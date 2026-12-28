import tempfile
import threading
import unittest
from pathlib import Path

from software_registry import SoftwareRegistry, SoftwareSpec
from background_tasks import BackgroundTaskScheduler
from ptgui_pipeline import run_alignment_pipeline


class SharedWorkbenchServicesTests(unittest.TestCase):
    def test_registry_extensible_and_preserves_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            executable = root / "another-tool"
            executable.touch()
            specs = (SoftwareSpec("other", "Other", ()),)
            registry = SoftwareRegistry(root / "software.json", specs)
            registry.save("other", str(executable))
            self.assertEqual(SoftwareRegistry(registry.path, specs).resolve("other"), executable)
            executable.unlink()
            self.assertIsNone(SoftwareRegistry(registry.path, specs).resolve("other"))

    def test_registry_corrupt_file_recovers(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "software.json"
            path.write_text("[]", encoding="utf-8")
            self.assertEqual(SoftwareRegistry(path).paths, {})

    def test_shutdown_with_queued_futures_does_not_mutate_iteration(self):
        scheduler = BackgroundTaskScheduler(max_workers=1)
        started, release = threading.Event(), threading.Event()
        def wait(token):
            started.set()
            release.wait(2)
        scheduler.submit("running", wait)
        self.assertTrue(started.wait(1))
        tokens = [scheduler.submit(f"pending:{i}", lambda token: None) for i in range(20)]
        try:
            scheduler.shutdown(wait=False)
            self.assertTrue(all(token.cancelled for token in tokens))
        finally:
            release.set()

    def test_duplicate_stems_fail_before_writing_output(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            paths = [root / name for name in ("base.tif", "frame.tif", "frame.jpg")]
            from PIL import Image
            Image.new("RGB", (16, 16)).save(paths[0])
            for path in paths[1:]:
                path.touch()
            with self.assertRaisesRegex(ValueError, "同名素材"):
                run_alignment_pipeline(paths[0], paths[1:], root / "output", root, root)
            self.assertFalse((root / "output").exists())


if __name__ == "__main__":
    unittest.main()
