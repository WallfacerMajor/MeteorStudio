"""Isolated real-Tk UX regression for screening, video, and alignment."""
from __future__ import annotations

import os
import tempfile
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch


def pump(root, seconds=0.12):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        root.update()
        time.sleep(0.01)


def click(root, widget):
    from toolbox_smoke import reveal_control
    reveal_control(root, widget)
    widget.winfo_toplevel().attributes("-topmost", True)
    widget.winfo_toplevel().lift()
    root.update()
    x = widget.winfo_rootx() + widget.winfo_width() // 2
    y = widget.winfo_rooty() + widget.winfo_height() // 2
    assert root.winfo_containing(x, y) == widget, (
        f"Hidden control: {widget}; center=({x},{y}); hit={root.winfo_containing(x, y)}; "
        f"top={widget.winfo_toplevel().winfo_geometry()}"
    )
    widget.event_generate("<ButtonPress-1>", x=widget.winfo_width() // 2, y=widget.winfo_height() // 2)
    widget.event_generate("<ButtonRelease-1>", x=widget.winfo_width() // 2, y=widget.winfo_height() // 2)
    pump(root)


def all_widgets(widget):
    for child in widget.winfo_children():
        yield child
        yield from all_widgets(child)


def capture(root, window, name):
    from PIL import ImageGrab
    folder = Path("review-artifacts/ux-workspaces-20261011")
    folder.mkdir(parents=True, exist_ok=True)
    window.attributes("-topmost", True)
    window.lift()
    root.update()
    desktop = ImageGrab.grab()
    scale = desktop.width / window.winfo_screenwidth()
    x, y = window.winfo_rootx(), window.winfo_rooty()
    desktop.crop(tuple(round(value * scale) for value in (
        x, y, x + window.winfo_width(), y + window.winfo_height(),
    ))).save(folder / name)


def run():
    with tempfile.TemporaryDirectory(prefix="meteor-ux-stage1-") as directory:
        root_dir = Path(directory)
        os.environ["APPDATA"] = str(root_dir / "profile")
        from meteor_screening import MeteorScreeningWindow, ScreeningResult
        from video_meteor import VideoEvent, VideoMeteorWindow, resolve_settings
        from alignment_workspace import AlignmentWorkspace

        root = tk.Tk()
        root.geometry("320x220+30+30")
        results = {}
        try:
            source = root_dir / "input"
            source.mkdir()
            screening = MeteorScreeningWindow(root)
            screening.geometry("1280x820+20+20")
            screening.lift()
            pump(root)
            browse = next(
                widget for widget in all_widgets(screening)
                if isinstance(widget, ttk.Button) and widget.cget("text") == "选择…"
            )
            with patch("meteor_screening.filedialog.askdirectory", return_value=str(source)):
                click(root, browse)
            assert Path(screening.output_dir.get()).parent == source.parent
            assert not Path(screening.output_dir.get()).is_relative_to(source)
            results["screening_output_sibling"] = True

            def wait_for_cancel(token):
                while not token.cancelled:
                    time.sleep(0.02)

            screening._analyze_worker = lambda _source, _generation, _signature, token, *_args: wait_for_cancel(token)
            click(root, screening.analyze_button)
            assert screening.analysis_running
            click(root, screening.cancel_button)
            pump(root, 1.7)
            assert not screening.analysis_running and not screening.analysis_cancel_pending
            assert screening.analyze_button.instate(["!disabled"])
            results["screening_cancel_rerun"] = True
            photo = source / "test.jpg"
            photo.write_bytes(b"synthetic read-only source")
            screening.results = [ScreeningResult(str(photo), [], 99)]
            screening.files = [photo]
            click(root, screening.export_button)
            deadline = time.monotonic() + 5
            while screening.export_running and time.monotonic() < deadline:
                pump(root, 0.05)
            pump(root, 1.7)
            assert not screening.export_running and screening.last_export_dir.get()
            run_dir = Path(screening.last_export_dir.get())
            assert run_dir.parent == Path(screening.output_dir.get())
            assert (run_dir / photo.name).read_bytes() == photo.read_bytes()
            assert screening.open_export_button.instate(["!disabled"])
            results["screening_export_separate"] = str(run_dir)
            with patch.object(screening, "_copy_selected_worker", side_effect=lambda *_args: wait_for_cancel(_args[4])):
                click(root, screening.export_button)
                click(root, screening.cancel_button)
                pump(root, 1.7)
            assert not screening.export_running and not screening.export_cancel_pending
            assert screening.export_button.instate(["!disabled"])
            assert Path(screening.last_export_dir.get()).is_dir()
            results["screening_export_cancel_rerun"] = True
            capture(root, screening, "screening.png")
            screening.destroy()
            pump(root)

            video = VideoMeteorWindow(root)
            video.geometry("1420x900+20+20")
            video.lift()
            pump(root)
            event = VideoEvent(7, 90)
            video.current_event = event
            video._refresh_selected_settings()
            input_entry = next(
                widget for widget in all_widgets(video)
                if isinstance(widget, ttk.Entry) and str(widget.cget("textvariable")) == str(video.video_path)
            )
            input_entry.focus_force()
            pump(root)
            for sequence in ("<Return>", "<Delete>", "<space>", "<Left>", "<Right>", "<KeyPress-b>", "<KeyPress-e>", "<KeyPress-2>"):
                input_entry.event_generate(sequence)
            pump(root)
            assert not event.locked and not event.accepted
            assert video.edit_mode.get() == "brush" and video.preview_mode.get() == "original"
            results["video_entry_shortcuts_safe"] = True

            video.tree.focus_force()
            pump(root)
            video.tree.event_generate("<space>")
            pump(root)
            assert event.locked and event.accepted
            results["video_review_shortcut_active"] = True
            video.selected_setting_widgets[4].set(1.6)
            pump(root)
            assert event.use_custom and event.brightness is not None
            assert event.local_speed is None
            video.local_speed.set(37.0)
            assert resolve_settings(event, video._current_settings()).local_speed == 37.0
            click(root, video.selected_custom_button)
            assert not event.use_custom and event.brightness is None
            results["video_per_field_inheritance"] = True

            video._start_worker(wait_for_cancel, "测试运行中")
            click(root, video.cancel_button)
            pump(root, 1.7)
            assert not video.busy and not video.cancel_pending
            assert video.export_button.instate(["!disabled"])
            results["video_cancel_rerun"] = True
            capture(root, video, "video.png")
            video.destroy()
            pump(root)

            alignment = AlignmentWorkspace(root, lambda _result: None)
            alignment.geometry("1120x800+20+20")
            alignment.lift()
            pump(root)
            reference = source / "reference.png"
            reference.write_bytes(b"temporary")
            alignment._validated_paths = lambda: (reference, source, root_dir / "output", None, None)
            alignment._reference_focal = lambda _path: (14.0, "测试")
            with patch("alignment_workspace.list_images", side_effect=lambda _path: (time.sleep(0.25), [reference])[1]):
                click(root, alignment.scan_button)
                click(root, alignment.cancel_button)
                pump(root, 1.7)
            assert not alignment.running and not alignment.cancel_pending
            assert alignment.scan_button.instate(["!disabled"])
            results["alignment_cancel_rerun"] = True
            capture(root, alignment, "alignment.png")
            alignment.destroy()
            pump(root)
        finally:
            root.destroy()
        return results


if __name__ == "__main__":
    import json
    print(json.dumps(run(), ensure_ascii=False, indent=2))
