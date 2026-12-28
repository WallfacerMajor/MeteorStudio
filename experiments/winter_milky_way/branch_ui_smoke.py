"""Synthetic real-Tk check for branch controls and ground version restoration."""
import json
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from app import WinterMilkyWayApp
from smoke import until
from stack_sequence import recompose
from ground_editor import open_project


def click(widget):
    widget.update_idletasks()
    widget.event_generate("<ButtonPress-1>", x=8, y=8)
    widget.event_generate("<ButtonRelease-1>", x=8, y=8)


def canvas_click(app, px, py):
    x = round(app.canvas.winfo_width()/2 + (px-app.center[0])*app.zoom)
    y = round(app.canvas.winfo_height()/2 + (py-app.center[1])*app.zoom)
    app.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
    app.canvas.event_generate("<ButtonRelease-1>", x=x, y=y)


def run():
    with tempfile.TemporaryDirectory(prefix="winter_branch_ui_") as root_name:
        root = Path(root_name)
        work = root / "siril-work"
        work.mkdir()
        h, w = 128, 160
        rng = np.random.default_rng(201)
        base = rng.integers(2500, 11000, (h, w, 3), dtype=np.uint16)
        for i in range(1, 4):
            tifffile.imwrite(work / f"light_{i:05d}.tif", base, photometric="rgb")
        reference = (base.astype(np.uint32)*2).clip(0, 65535).astype(np.uint16)
        sky = reference.copy()
        sky[:, :30] = 17000
        mask = np.zeros((h, w), np.uint8)
        mask[50:] = 255
        source = root / "siril-crop-full.tif"
        for name, array in ((source.name, reference), ("reference-crop-full.tif", reference),
                            ("siril-sky-crop-full.tif", sky), ("ground-mask-crop.tif", mask)):
            tifffile.imwrite(root / name, array, photometric="rgb" if array.ndim == 3 else "minisblack")
        sidecar = {"schema": 1, "kind": "winter_siril_stack", "crop_xywh": [0, 0, w, h],
                   "source_shape": [h, w], "sources": ["a.ARW", "b.ARW", "c.ARW"],
                   "reference_index_1based": 2, "reference_index_current": 2,
                   "gains": [2, 2, 2], "sky_layer": "siril-sky-crop-full.tif",
                   "reference_layer": "reference-crop-full.tif",
                   "default_ground_mask": "ground-mask-crop.tif", "current_ground_mask": "ground-mask-crop.tif",
                   "base_image": source.name, "current_image": source.name, "versions": []}
        metadata = root / "winter-stack.json"
        metadata.write_text(json.dumps(sidecar), encoding="utf-8")
        with patch.object(WinterMilkyWayApp, "_auto_starnet", return_value=None), patch("app.show_copyable_error") as all_dialog:
            app = WinterMilkyWayApp(source)
            try:
                until(app, lambda: app.ground_project is not None and not app.busy, timeout=30)
                assert app.branch_strength.get() == app.ground_denoise.get() == 0
                app.ground_expanded.set(True)
                app.toggle_ground_panel()
                click(app.ground_recommend_button)
                assert app.branch_strength.get() == 70 and app.ground_denoise.get() == 35
                assert app.ground_dirty
                app.ground_mode.set("sky")
                app.ground_mode_changed()
                for point in ((40, 20), (70, 20), (55, 40)):
                    canvas_click(app, *point)
                click(app.ground_finish_button)
                assert app.ground_mask[27, 55] == mask[27, 55] == 0
                assert app.ground_override_mask[27, 55] == 255
                app.ground_mode.set("ground")
                app.ground_mode_changed()
                for point in ((40, 70), (70, 70), (55, 95)):
                    canvas_click(app, *point)
                click(app.ground_finish_button)
                assert app.ground_mask[78, 55] == mask[78, 55] == 255
                assert app.ground_override_mask[78, 55] == 255
                click(app.ground_apply_button)
                until(app, lambda: (app.ground_project is not None and app.source != source and not app.busy)
                      or all_dialog.called, timeout=60)
                assert not all_dialog.called, all_dialog.call_args
                result = app.source
                record = json.loads(metadata.read_text(encoding="utf-8"))["versions"][-1]
                assert record["transition_strength"] == .7 and record["ground_denoise_strength"] == .35
                assert (root / record["protection_mask"]).is_file()
                assert (root / record["manual_override_mask"]).is_file()
                assert tifffile.imread(root / record["protection_mask"])[27, 55] == 0
                assert tifffile.imread(root / record["protection_mask"])[78, 55] == 255
                assert app.ground_project.protection_mask is not None
                assert app.ground_project.override_mask[27, 55] == 255
                repeated = recompose(root, app.ground_project.mask, reference_index=2,
                    transition_strength=.7, ground_denoise_strength=.35,
                    manual_override=app.ground_project.override_mask)
                repeated_project = open_project(repeated, mask.shape)
                assert repeated_project.override_mask[27, 55] == 255
                assert repeated_project.protection_mask[27, 55] == 0
                assert repeated_project.protection_mask[78, 55] == 255
                assert app.branch_strength.get() == 70 and app.ground_denoise.get() == 35
                click(app.ground_undo_image_button)
                until(app, lambda: app.source == source and not app.busy, timeout=30)
                assert app.branch_strength.get() == app.ground_denoise.get() == 0
                version_count = len(json.loads(metadata.read_text(encoding="utf-8"))["versions"])
                (work / "light_00003.tif").unlink()
                click(app.ground_recommend_button)
                with patch("app.show_copyable_error") as error_dialog:
                    click(app.ground_apply_button)
                    until(app, lambda: error_dialog.called and not app.busy, timeout=30)
                assert "缺少原相机坐标线性帧" in error_dialog.call_args.args[1]
                assert len(json.loads(metadata.read_text(encoding="utf-8"))["versions"]) == version_count
                def slow_recompose(*args, token=None, **kwargs):
                    while not token.cancelled:
                        time.sleep(.01)
                    token.raise_if_cancelled()
                with patch("app.recompose_ground", side_effect=slow_recompose):
                    click(app.ground_apply_button)
                    until(app, lambda: app.scheduler.active_count("ground") > 0, timeout=10)
                    click(app.ground_cancel_button)
                    until(app, lambda: not app.busy and app.scheduler.active_count("ground") == 0, timeout=10)
                assert app.source == source and len(json.loads(metadata.read_text(encoding="utf-8"))["versions"]) == version_count
                return {"status": "passed", "result": result.name, "protection": record["protection_mask"]}
            finally:
                app.close()


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
