"""Real Tk ground polygon and local AI handoff; touches only a temp project."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

from app import WinterMilkyWayApp
from smoke import until


def click(widget, x=10, y=10):
    widget.event_generate("<ButtonPress-1>", x=x, y=y)
    widget.event_generate("<ButtonRelease-1>", x=x, y=y)


def run():
    with tempfile.TemporaryDirectory(prefix="winter_ground_ui_") as temp:
        folder = Path(temp) / "stack"
        folder.mkdir()
        rng = np.random.default_rng(9)
        image = rng.integers(2000, 14000, (192, 256, 3), dtype=np.uint16)
        mask = np.zeros((192, 256), np.uint8)
        mask[90:] = 255
        source = folder / "siril-crop-full.tif"
        tifffile.imwrite(source, image, photometric="rgb")
        tifffile.imwrite(folder / "ground-mask-crop.tif", mask)
        metadata = {"schema": 1, "base_image": source.name, "current_image": source.name,
                    "default_ground_mask": "ground-mask-crop.tif", "current_ground_mask": "ground-mask-crop.tif",
                    "reference_index_1based": 2, "reference_index_current": 2,
                    "sources": ["a.ARW", "b.ARW", "c.ARW"], "versions": []}
        (folder / "winter-stack.json").write_text(json.dumps(metadata), encoding="utf-8")
        no_starnet = patch.object(WinterMilkyWayApp, "_auto_starnet", return_value=None)
        no_starnet.start()
        app = WinterMilkyWayApp(source)
        try:
            until(app, lambda: app.ground_project is not None and app.displayed_preview_id == app.preview_id)
            assert app.reference_choice.get().startswith("02")
            view_before = (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
            app.ground_expanded.set(True)
            app.toggle_ground_panel()
            app.ground_mode.set("sky")
            app.ground_mode_changed()
            for px, py in ((90, 125), (140, 125), (115, 165)):
                x = round(app.canvas.winfo_width()/2 + (px-app.center[0])*app.zoom)
                y = round(app.canvas.winfo_height()/2 + (py-app.center[1])*app.zoom)
                click(app.canvas, x, y)
            assert len(app.ground_draft) == 3
            click(app.ground_finish_button)
            assert app.ground_mask[140, 115] == 0 and mask[140, 115] == 255
            assert view_before == (app.zoom, app.center, app.canvas.winfo_width(), app.canvas.winfo_height())
            app.undo_ground()
            assert np.array_equal(app.ground_mask, mask)
            app.ground_mode.set("pan")
            app.ground_mode_changed()
            app.create_ai_request()
            until(app, lambda: app.ai_task is not None)
            task = app.ai_task
            request = json.loads((task / "request.json").read_text(encoding="utf-8"))
            with Image.open(task / "input-mask.png") as source_mask:
                result_mask = np.asarray(source_mask).copy()
            result_mask[120:135, 100:120] = 0
            Image.fromarray(result_mask, mode="L").save(task / "result-mask.png")
            receipt = {key: request[key] for key in ("version", "task_type", "task_id", "revision", "fingerprint")}
            receipt.update(status="complete", result_file="result-mask.png")
            (task / "result.json").write_text(json.dumps(receipt), encoding="utf-8")
            with patch("app.recompose_ground", return_value=source) as recompose:
                app.import_ai_result()
                until(app, lambda: recompose.called and not app.busy)
                assert recompose.call_args.kwargs["reference_index"] == 2
                submitted = recompose.call_args.args[1]
                assert submitted[125, 110] == 0 and submitted[145, 110] == 255
            return {"status": "passed", "clicked_points": 3, "ai_task": task.name,
                    "mask_shape": list(mask.shape), "viewport_unchanged": True}
        finally:
            app.close()
            no_starnet.stop()


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
