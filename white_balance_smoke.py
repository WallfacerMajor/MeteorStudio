"""Real pointer regressions also executed inside the packaged application."""
import hashlib
import json
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import numpy as np
import tifffile
from PIL import ImageTk
from white_balance import apply_lut, make_lut


@contextmanager
def hold_batch_record():
    """Reproduce WinError 5 with an actual Windows handle during UI export."""
    timers = []
    original_replace = Path.replace
    def replace(temporary, target):
        target = Path(target)
        if sys.platform == "win32" and target.name == "batch.json" and target.exists() and not timers:
            locked = target.open("rb")
            timer = threading.Timer(.7, locked.close)
            timers.append(timer)
            timer.start()
        return original_replace(temporary, target)
    try:
        with patch.object(Path, "replace", replace):
            yield timers
    finally:
        for timer in timers:
            timer.join()


def exercise_white_balance(root, window):
    from toolbox_smoke import click, pump, capture
    def wait_for(predicate):
        limit = time.monotonic() + 12
        while not predicate() and time.monotonic() < limit:
            pump(root, .05)
        assert predicate(), window.status.get()
        pump(root, 1.4)
    def reveal(widget):
        from toolbox_smoke import reveal_control
        reveal_control(root, widget)
    with tempfile.TemporaryDirectory() as folder:
        source = Path(folder) / "source"
        source.mkdir()
        path = source / "night.tif"
        y, x = np.mgrid[:1200, :1800]
        pixels = np.stack([3000+y*9, 3500+y*7, 8000+y*4], axis=-1).astype(np.uint16)
        rng = np.random.default_rng(71)
        for xx, yy in zip(rng.integers(10, 1790, 180), rng.integers(10, 1190, 180)):
            pixels[yy-1:yy+2, xx-1:xx+2] = [45000, 48000, 55000]
        pixels[540:660, 840:960] = [24000, 18000, 12000]
        tifffile.imwrite(path, pixels, photometric="rgb")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        from toolbox_smoke import exercise_empty_open
        exercise_empty_open(root, window, "white_balance_workspace.filedialog.askopenfilename", path)
        wait_for(lambda: window.levels is not None and window.photo is not None and not window.busy)
        assert not window.empty_button.winfo_ismapped()
        assert window.control_canvas.winfo_rootx() >= window.canvas.winfo_rootx() + window.canvas.winfo_width()
        assert window.export_button.winfo_rooty() < window.canvas.winfo_rooty()
        assert window.output_entry.winfo_rootx() >= window.canvas.winfo_rootx() + window.canvas.winfo_width()
        assert np.array_equal(window.levels[0], pixels)
        before = window.settings()
        reveal(window.suggest_button)
        click(root, window.suggest_button)
        wait_for(lambda: not window.finding_candidates and bool(window.candidates))
        assert window.settings() == before
        baseline_pixels = np.asarray(ImageTk.getimage(window.photo)).copy()
        point = window.candidates[0]
        px, py = window.point_position(point)
        window.canvas.event_generate("<ButtonPress-1>", x=round(px), y=round(py))
        window.canvas.event_generate("<ButtonRelease-1>", x=round(px), y=round(py))
        pump(root, 1.5)
        assert window.candidate_preview == 0 and window.settings() == before
        assert window.canvas.find_withtag('reference-selected')
        preview_pixels = np.asarray(ImageTk.getimage(window.photo)).copy()
        assert np.max(np.abs(preview_pixels.astype(int)-baseline_pixels.astype(int))) > 2
        capture(window, 'white-balance-reference-preview.png')
        assert str(window.export_button['state']) == 'disabled'
        reveal(window.cancel_point_button)
        click(root, window.cancel_point_button)
        pump(root, 1.5)
        assert window.candidate_preview is None and window.settings() == before
        assert not window.canvas.find_withtag('reference-selected')
        assert not window.preview_actions.winfo_ismapped()
        np.testing.assert_array_equal(np.asarray(ImageTk.getimage(window.photo)), baseline_pixels)
        # Cancel also restores an existing original-image comparison, even
        # when an older preview completion arrives after the cancel action.
        click(root, window.compare_button)
        pump(root, 1.5)
        original_pixels = np.asarray(ImageTk.getimage(window.photo)).copy()
        window.canvas.event_generate('<ButtonPress-1>', x=round(px+23), y=round(py-21))
        window.canvas.event_generate('<ButtonRelease-1>', x=round(px+23), y=round(py-21))
        stale_identity = window.render_id
        assert window.candidate_preview == 0 and not window.original.get()
        reveal(window.cancel_point_button)
        click(root, window.cancel_point_button)
        window.events.put(('preview', stale_identity, ((preview_pixels, (0, 0), 0), window.zoom, False)))
        pump(root, 1.5)
        assert window.original.get() and window.candidate_preview is None
        np.testing.assert_array_equal(np.asarray(ImageTk.getimage(window.photo)), original_pixels)
        click(root, window.compare_button)
        window.canvas.event_generate("<ButtonPress-1>", x=round(px), y=round(py))
        window.canvas.event_generate("<ButtonRelease-1>", x=round(px), y=round(py))
        reveal(window.confirm_point_button)
        click(root, window.confirm_point_button)
        pump(root, 1.5)
        assert window.candidate_preview is None and window.neutral == point['gains']
        reveal(window.reset_button)
        click(root, window.reset_button)
        reveal(window.sliders[0])
        click(root, window.actual_button)
        pump(root, .4)
        expected = window.point_position(window.candidates[0])
        outline = window.canvas.coords(window.canvas.find_withtag('reference')[0])
        assert abs((outline[0]+outline[2])/2-expected[0]) < 1
        assert abs((outline[1]+outline[3])/2-expected[1]) < 1
        cw, ch = window.canvas.winfo_width(), window.canvas.winfo_height()
        # Pan from blank sky rather than the reference point near the center.
        window.canvas.event_generate("<ButtonPress-1>", x=70, y=70)
        window.canvas.event_generate("<B1-Motion>", x=35, y=50)
        window.canvas.event_generate("<ButtonRelease-1>", x=35, y=50)
        pump(root, .4)
        view = (window.zoom, window.center, window.canvas.bbox(window.image_item), window.canvas.winfo_width(), window.canvas.winfo_height())
        scale = window.sliders[0]
        scale.event_generate("<ButtonPress-1>", x=round(scale.winfo_width()*.8), y=scale.winfo_height()//2)
        scale.event_generate("<B1-Motion>", x=round(scale.winfo_width()*.85), y=scale.winfo_height()//2)
        scale.event_generate("<ButtonRelease-1>", x=round(scale.winfo_width()*.85), y=scale.winfo_height()//2)
        pump(root, 1.5)
        assert abs(window.warmth.get()) > .1
        assert view == (window.zoom, window.center, window.canvas.bbox(window.image_item), window.canvas.winfo_width(), window.canvas.winfo_height())
        click(root, window.compare_button)
        pump(root, 1.5)
        assert window.original.get() and "原图" in window.info.get()
        assert view[:2] == (window.zoom, window.center)
        click(root, window.compare_button)
        click(root, window.fit_button)
        reveal(window.pick_button)
        click(root, window.pick_button)
        window.canvas.event_generate("<ButtonPress-1>", x=window.canvas.winfo_width()//2, y=window.canvas.winfo_height()//2)
        window.canvas.event_generate("<ButtonRelease-1>", x=window.canvas.winfo_width()//2, y=window.canvas.winfo_height()//2)
        pump(root, 1.5)
        assert window.candidate_preview == -1 and not window.picker.get()
        sampled_settings = window.settings()
        window.focus_force()
        pump(root, .1)
        window.event_generate('<Escape>')
        pump(root, 1.5)
        assert window.candidate_preview is None and window.settings() == sampled_settings
        click(root, window.pick_button)
        window.canvas.event_generate('<ButtonPress-1>', x=window.canvas.winfo_width()//2, y=window.canvas.winfo_height()//2)
        window.canvas.event_generate('<ButtonRelease-1>', x=window.canvas.winfo_width()//2, y=window.canvas.winfo_height()//2)
        reveal(window.confirm_point_button)
        click(root, window.confirm_point_button)
        pump(root, 1.5)
        assert window.neutral != [1, 1, 1] and window.candidate_preview is None
        balanced = apply_lut(pixels[600:601,900:901], make_lut(window.settings()))[0,0].astype(int)
        assert balanced.max() - balanced.min() <= 2
        window.equipment["camera"].set("Test camera")
        window.equipment["modification"].set("Hα 增强")
        window.equipment["filter"].set("UV/IR cut")
        window.equipment["reference"].set("灰卡 / 同一光学组合")
        settings = window.settings()
        config = Path(folder) / "settings.json"
        reveal(window.save_button)
        with patch("white_balance_workspace.filedialog.asksaveasfilename", return_value=str(config)):
            click(root, window.save_button)
        reveal(window.reset_button)
        click(root, window.reset_button)
        assert window.neutral == [1, 1, 1] and window.warmth.get() == 0
        reveal(window.load_button)
        with patch("white_balance_workspace.filedialog.askopenfilename", return_value=str(config)):
            click(root, window.load_button)
        assert window.settings() == settings
        window.destination.set(str(Path(folder) / "out"))
        click(root, window.export_button)
        wait_for(lambda: window.result is not None and not window.busy)
        result = tifffile.imread(window.result / "result.tif")
        assert result.dtype == np.uint16 and result.shape == pixels.shape
        np.testing.assert_array_equal(result, apply_lut(pixels, make_lut(settings)))
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        # Preset loading enables reuse, and opening another photo must not
        # discard equipment identifiers or the sampled calibration.
        second = source / "second.tif"
        tifffile.imwrite(second, pixels, photometric="rgb")
        with patch("white_balance_workspace.filedialog.askopenfilename", return_value=str(second)):
            click(root, window.open_button)
        wait_for(lambda: window.source == second and not window.busy)
        assert window.settings() == settings and window.keep_settings.get()
        assert not window.candidates and window.candidate_preview is None
        previous = window.result
        broken = source / "broken.tif"
        broken.write_bytes(b"invalid")
        logged = []
        with hold_batch_record() as locks, patch("white_balance_workspace.append_runtime_log", side_effect=lambda *args: logged.append(args)):
            ticks = []
            timer_id = None
            def pulse():
                nonlocal timer_id
                if any(lock.is_alive() for lock in locks):
                    ticks.append(time.monotonic())
                timer_id = root.after(25, pulse)
            pulse()
            try:
                with patch("white_balance_workspace.filedialog.askopenfilenames", return_value=(str(path), str(second), str(broken))):
                    click(root, window.batch_button)
                assert not window.busy and window.result == previous
                assert len(window.batch_tree.get_children()) == 3
                assert "3 张" in window.batch_summary.get()
                window.batch_tree.selection_set("2")
                click(root, window.batch_remove_button)
                assert len(window.batch_tree.get_children()) == 2
                with patch("white_balance_workspace.filedialog.askopenfilenames", return_value=(str(broken),)):
                    click(root, window.batch_button)
                assert len(window.batch_tree.get_children()) == 3
                click(root, window.batch_export_button)
                wait_for(lambda: not window.busy and window.result != previous)
            finally:
                root.after_cancel(timer_id)
            if sys.platform == "win32":
                assert locks and len(ticks) >= 3, "UI must remain responsive while the report is locked"
        batch = json.loads((window.result / "batch.json").read_text(encoding="utf-8"))
        assert batch["status"] == "complete_with_errors" and len(batch["items"]) == 3
        assert logged and "broken.tif" in logged[0][0] and "成功 2 / 3" in window.status.get()
        assert float(window.progress["value"]) == 100
        assert batch["settings"] == settings
        for item in batch["items"]:
            if item["status"] == "complete":
                np.testing.assert_array_equal(tifffile.imread(Path(item["output"]) / "result.tif"), result)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        view = (window.zoom, window.center, window.canvas.bbox(window.image_item), window.canvas.winfo_width(), window.canvas.winfo_height())
        reveal(window.sliders[0])
        pump(root, 1.45)
        assert view == (window.zoom, window.center, window.canvas.bbox(window.image_item), window.canvas.winfo_width(), window.canvas.winfo_height())
        capture(window, "white-balance.png")
        window.state("normal")
        window.geometry("850x600")
        pump(root, 1.5)
        reveal(window.load_button)
        pump(root, 1.45)
        top = window.calibration_canvas.winfo_rooty()
        bottom = top + window.calibration_canvas.winfo_height()
        assert top <= window.load_button.winfo_rooty() < bottom
        assert window.export_button.winfo_ismapped() and window.canvas.winfo_height() > 100
        assert window.control_canvas.winfo_rootx() >= window.canvas.winfo_rootx() + window.canvas.winfo_width()
        capture(window, "white-balance-small.png")
    return {"batch_record_lock_recovery": "passed" if sys.platform == "win32" else "not applicable", "modified_camera_preset": "passed", "modified_batch_consistency": "passed", "wb_viewport_stable": "passed", "wb_original_compare": "passed", "wb_neutral_sample": "passed", "wb_settings_roundtrip": "passed", "wb_16bit_export_readonly": "passed", "wb_small_window_controls": "passed"}
