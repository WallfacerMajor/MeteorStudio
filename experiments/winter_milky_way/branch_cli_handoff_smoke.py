"""Small synthetic CLI output reopened by the ground project and recompose flow."""
import hashlib
import json
import tempfile
import sys
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.winter_milky_way.branch_transition import main as branch_main
from experiments.winter_milky_way.ground_editor import open_project
from experiments.winter_milky_way.stack_sequence import recompose
from experiments.winter_milky_way.winter_cli import _same_registered_canvas


def run():
    with tempfile.TemporaryDirectory(prefix="winter_branch_handoff_") as directory:
        root = Path(directory)
        source, output = root / "siril", root / "new"
        work = source / "siril-work"
        work.mkdir(parents=True)
        h, w = 96, 128
        rng = np.random.default_rng(10)
        linear = rng.integers(2000, 8000, (h, w, 3), dtype=np.uint16)
        reference = np.rint(linear.astype(np.float32)*2).astype(np.uint16)
        sky = reference.copy()
        mask = np.zeros((h, w), np.uint8)
        mask[40:] = 255
        for i in range(1, 4):
            tifffile.imwrite(work / f"light_{i:05d}.tif", linear, photometric="rgb")
        for name, image in (("siril-crop-full.tif", reference), ("reference-crop-full.tif", reference),
                            ("siril-sky-crop-full.tif", sky), ("ground-mask-crop.tif", mask)):
            tifffile.imwrite(source / name, image, photometric="rgb" if image.ndim == 3 else "minisblack")
        sidecar = {"schema": 1, "kind": "winter_siril_stack", "crop_xywh": [0, 0, w, h],
                   "source_shape": [h, w], "sources": ["a.ARW", "b.ARW", "c.ARW"],
                   "reference_index_1based": 2, "reference_index_current": 2,
                   "gains": [2, 2, 2], "sky_layer": "siril-sky-crop-full.tif",
                   "reference_layer": "reference-crop-full.tif", "default_ground_mask": "ground-mask-crop.tif",
                   "current_ground_mask": "ground-mask-crop.tif", "base_image": "siril-crop-full.tif",
                   "current_image": "siril-crop-full.tif", "versions": []}
        sidecar_path = source / "winter-stack.json"
        sidecar_path.write_text(json.dumps(sidecar), encoding="utf-8")
        original_hash = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
        branch_main(["--siril-dir", str(source), "--output-dir", str(output),
                     "--transition", ".7", "--ground-denoise", ".35"])
        image = output / "winter-branch-rgb16.tif"
        project = open_project(image, (h, w))
        assert project is not None and project.protection_mask is not None
        assert project.transition_strength == .7 and project.ground_denoise_strength == .35
        derivative = json.loads((output / "winter-stack.json").read_text(encoding="utf-8"))
        assert _same_registered_canvas(image, derivative["source_identity"])
        result = recompose(output, mask, reference_index=2, transition_strength=.5, ground_denoise_strength=.2)
        assert result.is_file() and open_project(result, (h, w)).transition_strength == .5
        assert hashlib.sha256(sidecar_path.read_bytes()).hexdigest() == original_hash
        return {"status": "passed", "output": image.name, "recomposed": result.name}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
