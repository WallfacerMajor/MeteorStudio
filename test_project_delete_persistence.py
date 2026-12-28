"""Check that a failed replacement leaves an existing Qt project intact."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from studio_qt.project_state import PROJECT_FORMAT, read_project, write_project


class ProjectAtomicWriteTests(unittest.TestCase):
    def test_atomic_write_failure_preserves_existing_project(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "project.meteorqt"
            original = {"format": PROJECT_FORMAT, "screening": {}, "composite": {},
                        "project_meta": {"name": "original"}}
            write_project(path, original)
            before = path.read_bytes()
            with patch.object(Path, "replace", side_effect=OSError("file locked")):
                with self.assertRaisesRegex(OSError, "file locked"):
                    write_project(path, {**original, "project_meta": {"name": "replacement"}})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(path.parent.iterdir()), [path])
            write_project(path, {**original, "project_meta": {"name": "replacement"}})
            self.assertEqual(read_project(path)["project_meta"]["name"], "replacement")
