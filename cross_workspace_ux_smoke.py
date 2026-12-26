"""Independent dark-theme Tk spot checks for the final workspace candidate."""
from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import cv2
import tifffile
from PIL import ImageGrab


def pump(root, seconds=.1):
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        root.update()
        time.sleep(.01)


def click(root, widget):
    from toolbox_smoke import reveal_control
    reveal_control(root, widget)
    window = widget.winfo_toplevel()
    window.attributes("-topmost", True)
    window.lift()
    pump(root, .05)
    x, y = widget.winfo_width() // 2, widget.winfo_height() // 2
    assert widget.winfo_containing(widget.winfo_rootx() + x, widget.winfo_rooty() + y) is widget
    widget.event_generate("<ButtonPress-1>", x=x, y=y)
    widget.event_generate("<ButtonRelease-1>", x=x, y=y)
    pump(root)


def capture(root, window, path):
    window.attributes("-topmost", True)
    window.lift()
    pump(root, .2)
    box = (window.winfo_rootx(), window.winfo_rooty(),
           window.winfo_rootx() + window.winfo_width(),
           window.winfo_rooty() + window.winfo_height())
    ImageGrab.grab(bbox=box).save(path)


def run():
    from meteor_composer import MeteorComposer
    from video_meteor import VideoEvent, VideoInfo, VideoMeteorWindow, resolve_settings
    from white_balance_workspace import WhiteBalanceWindow
    from control_points_workspace import ControlPointsWindow

    output = Path("review-artifacts/composite-ux-20261011")
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    with tempfile.TemporaryDirectory(prefix="meteor-cross-ux-") as folder:
        temporary = Path(folder)
        with patch.dict(os.environ, {"APPDATA": str(temporary / "appdata")}), \
             patch.object(MeteorComposer, "_restore_autosave"), \
             patch.object(MeteorComposer, "_setup_autosave"):
            app = MeteorComposer()
            app.autosave_path = temporary / "composite-autosave.json"
            app.autosave_suspended = True
            app.withdraw()
            try:
                video = VideoMeteorWindow(app)
                video.geometry("1420x900+20+20")
                pump(app)
                chosen = temporary / "source.mp4"
                writer = cv2.VideoWriter(str(chosen), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (640, 360))
                assert writer.isOpened()
                frame = np.zeros((360, 640, 3), np.uint8)
                frame[:] = (35, 22, 12)
                for x in range(125, 450):
                    y = 250 - (x - 125) // 5
                    frame[y-2:y+3, x-2:x+3] = (215, 225, 240)
                for _ in range(12):
                    writer.write(frame)
                writer.release()
                custom_output = temporary / "chosen-output"
                video.output_dir.set(str(custom_output))
                browse_video = next(widget for widget in _widgets(video)
                                    if widget.winfo_class() == "TButton"
                                    and widget.cget("text") == "选择…"
                                    and any(str(child.cget("textvariable")) == str(video.video_path)
                                            for child in widget.master.winfo_children()
                                            if child.winfo_class() == "TEntry"))
                with patch("video_meteor.filedialog.askopenfilename", return_value=str(chosen)):
                    click(app, browse_video)
                assert video.video_path.get() == str(chosen)
                assert video.output_dir.get() == str(custom_output), "Source switch overwrote chosen output"
                event = VideoEvent(7, 90, accepted=True)
                video.events = [event]
                video.current_event = event
                video.info = VideoInfo(640, 360, 25.0, 12, 12 / 25.0)
                video._populate_tree()
                video.tree.selection_set("7")
                video._tree_selected()
                assert "事件第 7 帧" in video.status.get(), video.status.get()
                from toolbox_smoke import reveal_control
                brightness = video.selected_setting_widgets[4]
                reveal_control(app, brightness)
                pump(app, .2)
                brightness.event_generate("<ButtonPress-1>", x=max(5, brightness.winfo_width() * 2 // 3), y=brightness.winfo_height() // 2)
                brightness.event_generate("<ButtonRelease-1>", x=max(5, brightness.winfo_width() * 2 // 3), y=brightness.winfo_height() // 2)
                pump(app, 1.7)
                assert event.use_custom and event.brightness is not None
                assert event.local_speed is None
                video.local_speed.set(37.0)
                assert resolve_settings(event, video._current_settings()).local_speed == 37.0
                capture(app, video, output / "video-selected-dark.png")
                result["video"] = "browse preserves output; pointer slider overrides brightness only; speed inherits global"
                video.destroy()
                pump(app)

                white = WhiteBalanceWindow(app)
                white.geometry("1360x900+20+20")
                pixels = np.zeros((300, 460, 3), np.uint16)
                pixels[:] = (5000, 6000, 9000)
                pixels[60:85, 100:125] = (44000, 45000, 47000)
                source = temporary / "white-source.tif"
                second = temporary / "white-second.tif"
                tifffile.imwrite(source, pixels, photometric="rgb")
                tifffile.imwrite(second, pixels, photometric="rgb")
                before = source.read_bytes()
                with patch("white_balance_workspace.filedialog.askopenfilename", return_value=str(source)):
                    click(app, white.open_button)
                deadline = time.monotonic() + 8
                while (white.source != source or white.busy) and time.monotonic() < deadline:
                    pump(app, .05)
                assert white.source == source and not white.busy
                with patch("white_balance_workspace.filedialog.askopenfilenames", return_value=(str(source), str(second))):
                    click(app, white.batch_button)
                assert len(white.batch_tree.get_children()) == 2
                white.batch_tree.selection_set("1")
                click(app, white.batch_remove_button)
                assert len(white.batch_tree.get_children()) == 1
                with patch("white_balance_workspace.filedialog.askopenfilenames", return_value=(str(second),)):
                    click(app, white.batch_button)
                assert len(white.batch_tree.get_children()) == 2
                assert source.read_bytes() == before
                capture(app, white, output / "white-balance-batch-dark.png")
                result["white_balance"] = "loaded TIFF; pointer add/remove/re-add batch; input bytes unchanged"
                white.destroy()
                pump(app)

                control = ControlPointsWindow(app)
                control.geometry("1100x780+20+20")
                with patch("control_points_workspace.filedialog.askopenfilenames", return_value=(str(source), str(second))):
                    click(app, control.add)
                assert "已选择 2 张照片" in control.status.get()
                result["control_points"] = control.status.get()
                control.destroy()
            finally:
                app.destroy()
    return result


def _widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from _widgets(child)


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
