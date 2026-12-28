"""Verify pending AI mask work survives closing and reopening the Tk app."""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image

from app import WinterMilkyWayApp
from smoke import until


def run():
    with tempfile.TemporaryDirectory(prefix="winter_ai_restart_") as temp:
        folder = Path(temp) / "project"
        folder.mkdir()
        image = np.full((160, 224, 3), 9000, np.uint16)
        mask = np.zeros((160, 224), np.uint8)
        mask[80:] = 255
        base = folder / "siril-crop-full.tif"
        tifffile.imwrite(base, image, photometric="rgb")
        tifffile.imwrite(folder / "ground-mask-crop.tif", mask)
        sidecar_path = folder / "winter-stack.json"
        sidecar = {"schema": 1, "base_image": base.name, "current_image": base.name,
                   "default_ground_mask": "ground-mask-crop.tif", "current_ground_mask": "ground-mask-crop.tif",
                   "reference_index_1based": 2, "reference_index_current": 2,
                   "sources": ["a.ARW", "b.ARW", "c.ARW"], "versions": []}
        sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        first = WinterMilkyWayApp(base)
        try:
            until(first, lambda: first.ground_project is not None)
            first.create_ai_request()
            until(first, lambda: first.ai_task is not None)
            task = first.ai_task
        finally:
            first.close()
        second = WinterMilkyWayApp(base)
        try:
            until(second, lambda: second.ground_project is not None and second.ai_task == task)
            assert "等待" in second.ai_feedback.cget("text")
            with Image.open(task / "input-mask.png") as source_mask:
                edited = np.asarray(source_mask).copy()
            edited[110:120, 90:100] = 0
            Image.fromarray(edited, mode="L").save(task / "result-mask.png")
            request = json.loads((task / "request.json").read_text(encoding="utf-8"))
            receipt = {key: request[key] for key in ("version", "task_type", "task_id", "revision", "fingerprint")}
            receipt.update(status="complete", result_file="result-mask.png")
            (task / "result.json").write_text(json.dumps(receipt), encoding="utf-8")
            new_image = folder / "recomposed-test.tif"
            def fake_recompose(project_folder, submitted_mask, *, reference_index, token, progress):
                tifffile.imwrite(new_image, image, photometric="rgb")
                tifffile.imwrite(folder / "ground-mask-test.tif", submitted_mask)
                sidecar["current_image"] = new_image.name
                sidecar["current_ground_mask"] = "ground-mask-test.tif"
                sidecar["versions"] = [{"image": new_image.name, "mask": "ground-mask-test.tif", "reference_index_1based": reference_index}]
                sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
                return new_image
            with patch("app.recompose_ground", side_effect=fake_recompose):
                until(second, lambda: second.source == new_image and second.ground_project is not None, timeout=15)
            assert second.ground_mask[115, 95] == 0
            assert second.ground_previous_source == base
            second.undo_ground_image()
            until(second, lambda: second.source == base and not second.busy, timeout=15)
            assert np.array_equal(second.ground_mask, mask)
            return {"status": "passed", "resumed_task": task.name, "undo_restored_base": True}
        finally:
            second.close()


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
