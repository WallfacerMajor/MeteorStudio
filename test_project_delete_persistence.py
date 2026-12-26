"""Project autosave regressions for deleting and restoring meteors."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from meteor_composer import MeteorComposer, Stroke


class ProjectDeletePersistenceTests(unittest.TestCase):
    def test_delete_undo_redo_updates_current_project_after_debounce(self):
        user_autosave = Path(os.environ.get("APPDATA", tempfile.gettempdir())) / "MeteorComposer" / "autosave.json"
        user_recent = user_autosave.parent / "recent_projects.json"

        def digest(path: Path) -> str | None:
            return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

        protected_before = {path: digest(path) for path in (user_autosave, user_recent)}
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            root = Path(folder)
            source_dir = root / "source"
            source_dir.mkdir()
            source = source_dir / "meteor.tif"
            base = root / "base.png"
            tifffile.imwrite(source, np.full((48, 64, 3), 30, dtype=np.uint8))
            cv2.imwrite(str(base), np.full((48, 64, 3), 20, dtype=np.uint8))
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = root / "isolated-autosave.json"
            app.autosave_suspended = False
            try:
                app.source_dir.set(str(source_dir))
                app.base_dir.set(str(base))
                app.output_mode.set("combined")
                app.output_dir.set(str(root / "outputs"))
                self.assertTrue(app.scan_inputs())
                key = str(source)
                stroke = Stroke([(0.2, 0.3), (0.8, 0.3)], 6, 2, auto_score=90)
                app.strokes[key] = [stroke]
                app.candidates[key] = [Stroke([(0.2, 0.3), (0.8, 0.3)], 6, 2, auto_score=90)]
                project = root / "project.json"
                with patch("meteor_composer.filedialog.asksaveasfilename", return_value=str(project)):
                    app.save_project()
                self.assertEqual(app.active_project_path, project)
                app.view_mode.set("blend")
                app.selected_object = (key, 0)
                with patch.object(app, "_schedule_deleted_object_roi", return_value=False):
                    app._delete_selected_object()
                self.assertEqual(app.strokes[key], [])
                self._wait_for_autosave(app)
                saved = json.loads(project.read_text(encoding="utf-8"))
                self.assertEqual(saved["strokes"][key], [])
                self.assertEqual(saved["candidates"][key], [])
                self.assertEqual(json.loads(app.autosave_path.read_text(encoding="utf-8"))["strokes"][key], [])

                with patch.object(app, "_commit_history_action_locally", return_value=True):
                    app.undo_stroke()
                self._wait_for_autosave(app)
                self.assertEqual(len(json.loads(project.read_text(encoding="utf-8"))["strokes"][key]), 1)
                with patch.object(app, "_commit_history_action_locally", return_value=True):
                    app.redo_stroke()
                self._wait_for_autosave(app)
                self.assertEqual(json.loads(project.read_text(encoding="utf-8"))["strokes"][key], [])

                with patch("meteor_composer.filedialog.askopenfilename", return_value=str(project)):
                    app.load_project()
                self.assertEqual(app.strokes[key], [])
                self.assertEqual(app.candidates[key], [])

                grouped = [
                    Stroke([(0.1, 0.5), (0.4, 0.5)], 6, 2, auto_score=91, group_id="one-meteor"),
                    Stroke([(0.42, 0.5), (0.8, 0.5)], 6, 2, auto_score=92, group_id="one-meteor"),
                ]
                app.strokes[key] = app._clone_strokes(grouped)
                app.candidates[key] = app._clone_strokes(grouped)
                app.selected_object = (key, 0)
                with patch.object(app, "_schedule_deleted_object_roi", return_value=False):
                    app._delete_selected_object()
                self._wait_for_autosave(app)
                grouped_saved = json.loads(project.read_text(encoding="utf-8"))
                self.assertEqual(grouped_saved["strokes"][key], [])
                self.assertEqual(grouped_saved["candidates"][key], [])
                with patch.object(app, "_commit_history_action_locally", return_value=True):
                    app.undo_stroke()
                self._wait_for_autosave(app)
                self.assertEqual(len(json.loads(project.read_text(encoding="utf-8"))["strokes"][key]), 2)
                self.assertEqual(len(app.candidates[key]), 2)
                with patch.object(app, "_commit_history_action_locally", return_value=True):
                    app.redo_stroke()
                # Opening the same file before the 800 ms debounce expires
                # must first flush the deletion, then read the new contents.
                with patch("meteor_composer.filedialog.askopenfilename", return_value=str(project)):
                    app.load_project()
                self.assertEqual(app.strokes[key], [])
                self.assertEqual(app.candidates[key], [])

                app.strokes[key] = [Stroke([(0.2, 0.7), (0.8, 0.7)], 6, 2, auto_score=93)]
                app.candidates[key] = app._clone_strokes(app.strokes[key])
                app._schedule_autosave()
                self._wait_for_autosave(app)
                self.assertEqual(len(json.loads(project.read_text(encoding="utf-8"))["strokes"][key]), 1)
                with patch.object(app, "_queue_region_clear_roi", return_value=False):
                    app._commit_region_clear([(key, 0, [0])])
                self._wait_for_autosave(app)
                region_saved = json.loads(project.read_text(encoding="utf-8"))
                self.assertEqual(region_saved["strokes"][key], [])
                self.assertEqual(region_saved["candidates"][key], [])
            finally:
                app.destroy()

            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                reopened = MeteorComposer()
            reopened.autosave_path = root / "isolated-autosave.json"
            reopened.autosave_suspended = False
            try:
                with patch("meteor_composer.filedialog.askopenfilename", return_value=str(project)):
                    reopened.load_project()
                self.assertEqual(reopened.active_project_path, project)
                self.assertEqual(reopened.strokes[key], [])
                self.assertEqual(reopened.candidates[key], [])
            finally:
                reopened.destroy()
        self.assertEqual(protected_before, {path: digest(path) for path in protected_before})

    @staticmethod
    def _wait_for_autosave(app: MeteorComposer) -> None:
        deadline = time.monotonic() + 4.0
        while time.monotonic() < deadline:
            app.update()
            if app.autosave_after_id is None:
                return
            time.sleep(0.04)
        raise AssertionError("auto-save timer did not finish")

    def test_atomic_write_failure_preserves_existing_project(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "project.json"
            path.write_text('{"strokes": ["original"]}', encoding="utf-8")
            before = path.read_bytes()
            with patch("meteor_composer.os.replace", side_effect=OSError("file locked")):
                with self.assertRaisesRegex(OSError, "file locked"):
                    MeteorComposer._write_project_atomic(path, {"strokes": []})
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(Path(folder).glob("*.writing")), [])

    def test_loading_another_project_never_writes_partial_state_to_either_file(self):
        """A pending autosave from A must not overwrite B during a project switch."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            root = Path(folder)
            source_dir = root / "source"
            source_dir.mkdir()
            source = source_dir / "meteor.tif"
            base = root / "base.png"
            tifffile.imwrite(source, np.full((48, 64, 3), 30, dtype=np.uint8))
            cv2.imwrite(str(base), np.full((48, 64, 3), 20, dtype=np.uint8))
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = root / "isolated-autosave.json"
            app.autosave_suspended = False
            try:
                app.source_dir.set(str(source_dir))
                app.base_dir.set(str(base))
                app.output_mode.set("combined")
                self.assertTrue(app.scan_inputs())
                key = str(source)
                project_a = root / "a.json"
                project_b = root / "b.json"
                app.strokes[key] = [Stroke([(0.1, .2), (.3, .2)], 6, 2, auto_score=91)]
                MeteorComposer._write_project_atomic(project_a, app._project_data())
                app.active_project_path = project_a
                project_b_data = app._project_data()
                project_b_data["strokes"][key] = [
                    {
                        **project_b_data["strokes"][key][0],
                        "points": [[.55, .6], [.85, .6]],
                    },
                    {
                        **project_b_data["strokes"][key][0],
                        "points": [[.55, .7], [.85, .7]],
                    },
                ]
                MeteorComposer._write_project_atomic(project_b, project_b_data)

                # Leave A with a pending state change. Loading B must flush A,
                # then install B atomically; no timer may mix their batches.
                app.strokes[key].append(Stroke([(0.1, .35), (.3, .35)], 6, 2, auto_score=92))
                app._schedule_autosave()
                with patch.object(app, "_remember_project"):
                    app._load_project_path(project_b)
                self.assertEqual(app.active_project_path, project_b)
                self.assertEqual(len(app.strokes[key]), 2)
                self._wait_for_autosave(app)
                self.assertEqual(len(json.loads(project_a.read_text(encoding="utf-8"))["strokes"][key]), 2)
                loaded_b = json.loads(project_b.read_text(encoding="utf-8"))
                self.assertEqual(len(loaded_b["strokes"][key]), 2)
                self.assertEqual(loaded_b["strokes"][key][0]["points"], [[.55, .6], [.85, .6]])
            finally:
                app.destroy()

    def test_switching_different_source_namespaces_keeps_autosave_target_unset(self):
        """A→B→A must not mix masks while pairing different source folders."""
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            root = Path(folder)
            source_a, source_b = root / "source-a", root / "source-b"
            source_a.mkdir(); source_b.mkdir()
            file_a, file_b = source_a / "a.tif", source_b / "b.tif"
            base_a, base_b = root / "base-a.png", root / "base-b.png"
            tifffile.imwrite(file_a, np.full((48, 64, 3), 30, dtype=np.uint8))
            tifffile.imwrite(file_b, np.full((48, 64, 3), 45, dtype=np.uint8))
            cv2.imwrite(str(base_a), np.full((48, 64, 3), 20, dtype=np.uint8))
            cv2.imwrite(str(base_b), np.full((48, 64, 3), 25, dtype=np.uint8))
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = root / "isolated-autosave.json"
            app.autosave_suspended = False
            try:
                def project_for(source_dir: Path, base: Path, path: Path, y: float) -> tuple[dict, str]:
                    app.source_dir.set(str(source_dir)); app.base_dir.set(str(base))
                    app.output_mode.set("combined")
                    self.assertTrue(app.scan_inputs())
                    key = str(next(source_dir.glob("*.tif")))
                    app.strokes[key] = [Stroke([(.15, y), (.85, y)], 6, 2, auto_score=90)]
                    app.candidates[key] = app._clone_strokes(app.strokes[key])
                    data = app._project_data()
                    MeteorComposer._write_project_atomic(path, data)
                    return data, key

                project_a, key_a = project_for(source_a, base_a, root / "a.json", .25)
                project_b, key_b = project_for(source_b, base_b, root / "b.json", .70)
                path_a, path_b = root / "a.json", root / "b.json"
                app._apply_project_data(project_a)
                self.assertTrue(app.scan_inputs())
                app.active_project_path = path_a
                if app.autosave_after_id is not None:
                    app.after_cancel(app.autosave_after_id); app.autosave_after_id = None
                # Make A dirty and leave its debounce pending immediately before
                # switching to B.
                app.strokes[key_a].append(Stroke([(.15, .4), (.85, .4)], 6, 2, auto_score=91))
                app._schedule_autosave()
                observations = []
                original_apply, original_scan = app._apply_project_data, app.scan_inputs

                def checked_apply(data):
                    observations.append(("apply", app.autosave_suspended, app.active_project_path))
                    return original_apply(data)

                def checked_scan(*args, **kwargs):
                    observations.append(("scan", app.autosave_suspended, app.active_project_path))
                    return original_scan(*args, **kwargs)

                with patch.object(app, "_apply_project_data", side_effect=checked_apply), \
                        patch.object(app, "scan_inputs", side_effect=checked_scan), \
                        patch.object(app, "_remember_project"):
                    app._load_project_path(path_b)
                self.assertTrue(all(suspended and active is None for _stage, suspended, active in observations))
                self.assertEqual(app.active_project_path, path_b)
                self.assertEqual(set(app.strokes), {key_b})
                self._wait_for_autosave(app)
                self.assertEqual(len(json.loads(path_a.read_text(encoding="utf-8"))["strokes"][key_a]), 2)
                self.assertEqual(set(json.loads(path_b.read_text(encoding="utf-8"))["strokes"]), {key_b})

                with patch.object(app, "_remember_project"):
                    app._load_project_path(path_a)
                self.assertEqual(app.active_project_path, path_a)
                self.assertEqual(set(app.strokes), {key_a})
                self._wait_for_autosave(app)
            finally:
                app.destroy()

            # A fresh Tk instance can reopen either namespace without inheriting
            # candidate or stroke keys from the other project.
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                reopened = MeteorComposer()
            reopened.autosave_path = root / "reopened-autosave.json"
            reopened.autosave_suspended = False
            try:
                with patch.object(reopened, "_remember_project"):
                    reopened._load_project_path(path_b)
                self.assertEqual(set(reopened.strokes), {key_b})
                with patch.object(reopened, "_remember_project"):
                    reopened._load_project_path(path_a)
                self.assertEqual(set(reopened.strokes), {key_a})
            finally:
                reopened.destroy()


if __name__ == "__main__":
    unittest.main()
