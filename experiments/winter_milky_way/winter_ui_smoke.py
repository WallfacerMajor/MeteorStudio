"""Isolated real Tk event regression using only a procedural RGB16 pair."""
from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

from app import WinterMilkyWayApp
from region_masks import full_raster


def until(app, predicate, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.update()
        if predicate():
            return
        time.sleep(.03)
    raise AssertionError("Tk 异步操作超时")


def click(widget):
    x, y = max(4, widget.winfo_width()//2), max(4, widget.winfo_height()//2)
    widget.event_generate("<ButtonPress-1>", x=x, y=y)
    widget.event_generate("<ButtonRelease-1>", x=x, y=y)


def reveal(app, widget):
    scroller = app.control_scroller
    for _ in range(45):
        app.update()
        center = widget.winfo_rooty() + widget.winfo_height()/2
        top = scroller.winfo_rooty()
        bottom = top + scroller.winfo_height()
        if top+5 <= center <= bottom-5:
            return
        scroller.yview_scroll(3 if center > bottom else -3, "units")
    raise AssertionError("小窗口无法滚动到蒙版按钮")


def run(image, starless, report_path=None):
    assert image.is_file() and starless.is_file(), "必须明确提供合成原图及 --starless 配对"
    with tifffile.TiffFile(image) as original_file, tifffile.TiffFile(starless) as starless_file:
        original_page, starless_page = original_file.pages[0], starless_file.pages[0]
        if (original_page.shape != starless_page.shape or original_page.dtype != np.uint16
                or starless_page.dtype != np.uint16 or len(original_page.shape) != 3
                or original_page.shape[2] != 3):
            raise ValueError("隔离验收须使用同尺寸 RGB16 原片及明确配对的去星图")
    with tempfile.TemporaryDirectory(prefix="winter_tk_isolated_") as temp:
        base = Path(temp)
        clipboard = []
        with patch("app.run_starnet", side_effect=AssertionError("测试不能运行 StarNet2")):
            app = WinterMilkyWayApp()
            try:
                app.geometry("850x580+-1600+50")
                app.attributes("-alpha", .01)
                app.clipboard_clear = clipboard.clear
                app.clipboard_append = clipboard.append
                app.destination.set(str(base / "output"))
                app.update()
                app.load_image(image, starless_source=starless)
                until(app, lambda: app.levels is not None and app.displayed_preview_id == app.preview_id)
                assert hasattr(app, "_assist_button") and app._assist_button.winfo_exists(), \
                    "打包版缺少天体定位插件入口"
                for button in (app.open_button, app.export_button, app.ps_export_button, app.folder_button):
                    left = button.winfo_rootx() - app.winfo_rootx()
                    assert button.winfo_ismapped() and left >= 0 and left+button.winfo_width() <= app.winfo_width(), "顶部操作被裁切"
                assert app.canvas.winfo_width() >= 300 and app.canvas.winfo_height() >= 250 \
                    and app.control_scroller.winfo_width() >= 250
                layout = {"window": [app.winfo_width(), app.winfo_height()],
                          "canvas": [app.canvas.winfo_width(), app.canvas.winfo_height()],
                          "inspector_width": app.control_scroller.winfo_width()}
                start_view = (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
                with patch("winter_mask_ui.simpledialog.askstring", side_effect=["巴环", "另一区", "银河区", "困难的巴环边缘"]):
                    app.layer_tabs.select(1)
                    reveal(app, app.mask_add_buttons["emission"])
                    click(app.mask_add_buttons["emission"])
                    app.update()
                    first_id = app.selected_mask_id
                    assert app._selected_region_mask()["name"] == "巴环"
                    app.mask_mode.set("brush")
                    app._mask_mode_changed()
                    canvas = app.canvas
                    cx, cy = canvas.winfo_width()//2, canvas.winfo_height()//2
                    for x, y in ((cx-20, cy-20), (cx+20, cy+20)):
                        canvas.event_generate("<ButtonPress-1>", x=x, y=y)
                        canvas.event_generate("<B1-Motion>", x=x+8, y=y+5)
                        canvas.event_generate("<ButtonRelease-1>", x=x+8, y=y+5)
                        app.update()
                    painted = full_raster(app._selected_region_mask()).copy()
                    assert np.count_nonzero(painted) > 0
                    assert len(app._selected_region_mask()["geometry"]["ops"]) == 2
                    reveal(app, app.mask_transform_buttons["invert"])
                    click(app.mask_transform_buttons["invert"])
                    app.update()
                    assert app._selected_region_mask()["geometry"]["raster_depth"] == 16
                    assert full_raster(app._selected_region_mask())[0, 0] > 0
                    app.undo_region_mask()
                    np.testing.assert_array_equal(full_raster(app._selected_region_mask()), painted)
                    reveal(app, app.mask_preview_buttons["effective"])
                    click(app.mask_preview_buttons["effective"])
                    until(app, lambda: app.displayed_preview_id == app.preview_id)
                    assert app.mask_preview_mode.get() == "effective"
                    assert start_view == (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
                    click(app.mask_preview_buttons["selection"])
                    app.undo_region_mask()
                    assert len(app._selected_region_mask()["geometry"]["ops"]) == 1
                    app.mask_mode.set("polygon_add")
                    app._mask_mode_changed()
                    canvas.event_generate("<ButtonPress-1>", x=cx, y=cy)
                    assert app.mask_draft
                    app.layer_tabs.select(0)
                    app.update()
                    assert app.selected_mask_id is None and not app.mask_draft and app.mask_mode.get() == "pan"
                    reveal(app, app.mask_action_buttons[("galaxy", "删除")])
                    for action in ("开/关", "命名", "删除"):
                        click(app.mask_action_buttons[("galaxy", action)])
                    original_mask = next(mask for mask in app.masks if mask["id"] == first_id)
                    assert original_mask["name"] == "巴环" and original_mask["enabled"], "银河页操作了隐藏星云蒙版"
                    app.layer_tabs.select(1)
                    app.update()
                    assert app.selected_mask_id is None
                    app.mask_listboxes["emission"].selection_clear(0, "end")
                    app.mask_listboxes["emission"].selection_set(0)
                    app.mask_listboxes["emission"].event_generate("<<ListboxSelect>>")
                    app.update()
                    assert app.selected_mask_id == first_id
                    app.mask_mode.set("brush")
                    app._mask_mode_changed()
                    canvas.event_generate("<ButtonPress-1>", x=cx, y=cy)
                    assert app.mask_stroke
                    app.layer_tabs.select(0)
                    app.update()
                    canvas.event_generate("<ButtonRelease-1>", x=cx, y=cy)
                    assert not app.mask_stroke and len(next(m for m in app.masks if m["id"] == first_id)["geometry"]["ops"]) == 1
                    app.layer_tabs.select(1)
                    app.update()
                    click(app.mask_add_buttons["emission"])
                    app.update()
                    assert app.selected_mask_id != first_id
                    assert not np.any(full_raster(app._selected_region_mask()))
                    app.layer_tabs.select(1)
                    app.update()
                    app.mask_listboxes["emission"].selection_clear(0, "end")
                    app.mask_listboxes["emission"].selection_set(0)
                    app.mask_listboxes["emission"].event_generate("<<ListboxSelect>>")
                    app.update()
                    assert app.selected_mask_id == first_id
                    app.mask_value_vars["emission"]["hue"].set(92)
                    assert app._selected_region_mask()["values"]["hue"] == 92
                    assert app.vars["emission_hue"].get() != 92
                    app.layer_tabs.select(0)
                    reveal(app, app.mask_add_buttons["galaxy"])
                    click(app.mask_add_buttons["galaxy"])
                    app.update()
                    assert app._selected_region_mask()["layer"] == "galaxy"
                    app.layer_tabs.select(1)
                    app.selected_mask_id = first_id
                    app._sync_mask_lists()
                    app.mask_show.set(True)
                    app.show_galaxy.set(True)
                    app.show_emission.set(True)
                    until(app, lambda: app.displayed_preview_id == app.preview_id)
                    app.mask_mode.set("pan")
                    app._mask_mode_changed()
                    assert start_view == (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
                    setting_file = base / "settings.json"
                    with patch("app.filedialog.asksaveasfilename", return_value=str(setting_file)):
                        app.save_settings()
                    app.delete_region_mask()
                    with patch("app.filedialog.askopenfilename", return_value=str(setting_file)):
                        app.load_settings()
                    assert len(app.masks) == 3 and app.masks[0]["name"] == "巴环"
                    app.selected_mask_id = first_id
                    app._sync_mask_lists()
                    app.create_region_ai_request()
                    until(app, lambda: app.mask_ai_task is not None)
                    assert clipboard and "巴环" in clipboard[-1]
                    task = app.mask_ai_task[0]
                    with patch("app.filedialog.asksaveasfilename", return_value=str(setting_file)):
                        app.save_settings()
                    app.mask_ai_task = None
                    with patch("app.filedialog.askopenfilename", return_value=str(setting_file)):
                        app.load_settings()
                    assert app.mask_ai_task is not None, "重开续接未找到待处理任务"
                    request = json.loads((task / "request.json").read_text(encoding="utf-8"))
                    with Image.open(task / "input-mask.png") as input_mask:
                        result_mask = np.asarray(input_mask).copy()
                    result_mask[40:45, 55:60] = 255
                    Image.fromarray(result_mask, mode="L").save(task / "result-mask.png")
                    receipt = {key: request[key] for key in ("version", "task_type", "task_id", "revision", "fingerprint", "context")}
                    receipt.update(status="complete", result_file="result-mask.png")
                    (task / "result.json").write_text(json.dumps(receipt), encoding="utf-8")
                    app.check_region_ai_result()
                    until(app, lambda: app.mask_ai_previous is not None)
                    assert app.region_ai_confirm_button.instate(["!disabled"])
                    app.layer_tabs.select(0)
                    app.update()
                    assert app.selected_mask_id is None and app.region_ai_confirm_button.instate(["disabled"])
                    app.confirm_region_ai()
                    assert app.mask_ai_previous is not None
                    app.layer_tabs.select(1)
                    app.update()
                    app.mask_listboxes["emission"].selection_clear(0, "end")
                    app.mask_listboxes["emission"].selection_set(0)
                    app.mask_listboxes["emission"].event_generate("<<ListboxSelect>>")
                    app.update()
                    assert app.region_ai_confirm_button.instate(["!disabled"])
                    app.undo_region_ai()
                    assert app.mask_ai_previous is None
                    app._resume_region_ai_task()
                    until(app, lambda: app.mask_ai_previous is not None)
                    app.confirm_region_ai()
                    assert app.mask_ai_previous is None
                    with patch("winter_parameter_review_ui.simpledialog.askstring", return_value="保留暗纹，稍微加宽云气"):
                        reveal(app, app.review_create_button)
                        click(app.review_create_button)
                    review_folder = app.review_task
                    assert review_folder is not None and (review_folder / "preview.png").is_file()
                    review_request = json.loads((review_folder / "request.json").read_text(encoding="utf-8"))
                    assert max(Image.open(review_folder / "preview.png").size) <= 1024
                    review_result = {"task_id": review_request["task_id"],
                                     "fingerprint": review_request["fingerprint"],
                                     "request_digest": review_request["request_digest"],
                                     "changes": {"galaxy_broad": 59}}
                    (review_folder / "result.json").write_text(json.dumps(review_result), encoding="utf-8")
                    app.check_parameter_review()
                    assert app.review_previous is not None and app.vars["galaxy_broad"].get() == 59
                    app.export()
                    assert "确认或撤回" in app.status.get() and not app.busy
                    reveal(app, app.review_undo_button)
                    click(app.review_undo_button)
                    assert app.review_previous is None and (review_folder / "confirmed.json").is_file()
                    with patch("winter_parameter_review_ui.simpledialog.askstring", return_value="再次审片"):
                        reveal(app, app.review_create_button)
                        click(app.review_create_button)
                    cancelled = app.review_task
                    assert cancelled is not None and cancelled != review_folder
                    reveal(app, app.review_cancel_button)
                    click(app.review_cancel_button)
                    assert app.review_task is None and (cancelled / "confirmed.json").is_file()
                    app.export_photoshop()
                    until(app, lambda: app.result is not None, timeout=60)
                    assert (app.result / "photoshop_layers.json").is_file()
                    assert (app.result / "未增强原图.tif").is_file()
                    export_record = app.result / "winter_milky_way.json"
                    with patch("app.filedialog.askopenfilename", return_value=str(export_record)):
                        app.load_settings()
                    assert len(app.masks) == 3, "导出记录未恢复同图蒙版"
                # A same-size second image must not inherit this image's regions.
                second = base / "other-photo.tif"
                shutil.copyfile(image, second)
                app.load_image(second, starless_source=starless, preserve_settings=False)
                until(app, lambda: app.source == second and app.displayed_preview_id == app.preview_id)
                assert not app.masks and app.mask_ai_previous is None
                with patch("app.filedialog.askopenfilename", return_value=str(export_record)):
                    app.load_settings()
                assert not app.masks and not app.points
                assert "整层参数" in app.status.get()
                result = {"status": "passed", "synthetic_pair": True, "starless_explicit": True,
                          "brush_strokes": 2, "undo_strokes": 1, "named_masks": 3,
                          "viewport_unchanged": True, "clipboard_isolated": True,
                          "mask_transform_ui": True, "effective_mask_preview_ui": True,
                          "parameter_review_preview_undo": True, "parameter_review_cancel_reissue": True,
                          "ai_resume_confirm_undo": True, "photoshop_export": True,
                          "cross_image_masks_isolated": True, "layout": layout}
            finally:
                app.close()
    if report_path:
        Path(report_path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("--starless", required=True, type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.image, args.starless, args.report), ensure_ascii=False))
