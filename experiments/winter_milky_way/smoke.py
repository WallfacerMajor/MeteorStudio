"""Real Tk event smoke for the standalone winter Milky Way window."""
from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from app import WinterMilkyWayApp, OPEN_PRESET
from engine import apply
from r5_ui_smoke import run as r5_ui_run


def until(app, condition, timeout=30):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.update()
        if condition():
            return
        time.sleep(.03)
    raise AssertionError("后台任务超时")


def run(report_path=None):
    with tempfile.TemporaryDirectory(prefix="winter_milky_way_smoke_") as temp:
        base = Path(temp)
        source = base / "input" / "synthetic.tif"
        source.parent.mkdir()
        yy, xx = np.mgrid[:280, :420]
        image = np.stack((
            np.broadcast_to(2200 + xx*35, xx.shape),
            np.broadcast_to(1800 + yy*38, xx.shape),
            1700 + xx*18 + yy*17,
        ), axis=-1).clip(0, 65535).astype(np.uint16)
        tifffile.imwrite(source, image, photometric="rgb")
        starless = base / "input" / "synthetic-starless.tif"
        tifffile.imwrite(starless, image, photometric="rgb")
        app = WinterMilkyWayApp()
        try:
            app.geometry("850x580+-1600+50")
            app.attributes("-alpha", .01)
            app.update()
            with patch("app.has_consent", return_value=False):
                app.load_image(source, starless_source=starless)
            until(app, lambda: app.levels is not None and app.model is not None)
            until(app, lambda: app.photo is not None)
            assert app.scope.get() == "auto" and app.preset.get() == OPEN_PRESET
            view_before = (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
            app.controls_frame.event_generate("<MouseWheel>", delta=-120)
            app.update()
            assert app.control_scroller.yview()[0] > 0, "右侧参数面板未滚动"
            assert view_before == (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height()), "滚动参数改变画布视口"
            app.scope.set("full")
            app.vars["strength"].set(75)
            until(app, lambda: app.preview_id > 1 and app.photo is not None)
            canvas = app.canvas
            cx, cy = canvas.winfo_width()//2, canvas.winfo_height()//2
            start_center = app.center
            canvas.event_generate("<MouseWheel>", x=cx, y=cy, delta=120)
            app.update()
            assert app.zoom > 1, "滚轮未缩放"
            canvas.event_generate("<ButtonPress-1>", x=cx, y=cy)
            canvas.event_generate("<B1-Motion>", x=cx+30, y=cy+20)
            canvas.event_generate("<ButtonRelease-1>", x=cx+30, y=cy+20)
            app.update()
            assert app.center != start_center, "拖动未改变视口"
            app.point_mode.set(True)
            app.point_mode_changed()
            canvas.event_generate("<ButtonPress-1>", x=cx-40, y=cy-20)
            canvas.event_generate("<ButtonRelease-1>", x=cx-40, y=cy-20)
            canvas.event_generate("<ButtonPress-1>", x=cx+40, y=cy+20)
            canvas.event_generate("<ButtonRelease-1>", x=cx+40, y=cy+20)
            app.update()
            assert len(app.points) == 2, "点选范围未记录真实画布坐标"
            picked_points = len(app.points)
            app.point_mode.set(False)
            app.point_mode_changed()
            app.original.set(True)
            app.schedule_preview()
            until(app, lambda: app.preview_after is None and app.scheduler.active_count("preview") == 0)
            app.original.set(False)
            app.schedule_preview()
            until(app, lambda: app.preview_after is None and app.scheduler.active_count("preview") == 0)
            for strength in (12, 88, 35, 92, 70):
                app.vars["strength"].set(strength)
                app.update()
            until(app, lambda: app.displayed_preview_id == app.preview_id, timeout=15)
            assert "强度 70" in app.info.get(), "最终帧未对应最后一次滑块值"
            app.destination.set(str(base / "output"))
            app.export()
            until(app, lambda: app.result is not None, timeout=60)
            rendered = tifffile.imread(app.result / "result.tif")
            expected = apply(image, app.model, app.settings())
            assert np.array_equal(rendered, expected), "导出未使用当前调参"
            app.vars["strength"].set(0)
            app.result = None
            app.export()
            until(app, lambda: app.result is not None, timeout=60)
            output = app.result / "result.tif"
            assert output.exists()
            assert np.array_equal(tifffile.imread(output), image), "整体强度 0 导出应忠实原图"
            selected = [base / "raw" / f"frame_{index:02}.ARW" for index in (3, 1, 2)]
            previous_load_id = app.load_id
            with patch("app.has_consent", return_value=False), \
                 patch("app.filedialog.askopenfilenames", return_value=[str(path) for path in selected]), \
                 patch("app.stack_arw_sequence", return_value=source) as stack_call:
                app.stack_button.event_generate("<ButtonPress-1>", x=10, y=10)
                app.stack_button.event_generate("<ButtonRelease-1>", x=10, y=10)
                until(app, lambda: stack_call.called and app.load_id > previous_load_id and not app.busy, timeout=30)
                assert [path.name for path in stack_call.call_args.args[0]] == ["frame_01.ARW", "frame_02.ARW", "frame_03.ARW"]
                assert app.scope.get() == "auto" and app.preset.get() == OPEN_PRESET
            result = {"status": "passed", "source": str(source), "export": str(output),
                      "shape": list(image.shape), "points": picked_points, "zoom": app.zoom,
                      "selected_raws": 3}
        finally:
            app.close()
    result["r5_ui"] = r5_ui_run()
    if report_path:
        Path(report_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
