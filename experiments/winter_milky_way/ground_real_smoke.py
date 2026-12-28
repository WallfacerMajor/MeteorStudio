"""Small read-only crop check against actual pre-alignment linear frames."""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from ground import combine


def run(linear_dir: Path, output_dir: Path, reference_index=None):
    paths = sorted(linear_dir.glob("light_*.tif"))
    if len(paths) < 5:
        raise ValueError("至少需要五张配准前线性 TIFF")
    center = len(paths)//2 if reference_index is None else reference_index
    selected = paths[max(0, center-2):min(len(paths), center+3)]
    local_reference = center-max(0, center-2)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.resolve() in path.resolve().parents for path in selected):
        raise ValueError("测试输出必须与输入线性帧分开")
    crops = []
    for index, path in enumerate(selected):
        frame = tifffile.memmap(path)
        h, w = frame.shape[:2]
        y0, x0 = round(h*.73), round(w*.42)
        crop = frame[y0:y0+640, x0:x0+768].copy()
        target = output_dir / "input-crops" / f"light_{index:02}.tif"
        target.parent.mkdir(exist_ok=True)
        tifffile.imwrite(target, crop, photometric="rgb")
        crops.append(target)
        frame._mmap.close()
    output = output_dir / "ground-crop.tif"
    if output.exists():
        raise FileExistsError(output)
    combine(crops, local_reference, output)
    result = tifffile.imread(output)
    reference = tifffile.imread(crops[local_reference])
    report = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    summary = dict(source_count=len(selected), reference=str(selected[local_reference]),
                   shape=list(result.shape), changed_fraction=float(np.count_nonzero(result != reference)/result.size),
                   accepted=report["accepted_indices"], rejected=report["rejected"],
                   fallback_fraction=report["fallback_fraction"], output=str(output))
    (output_dir / "smoke.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("linear_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--reference-index", type=int)
    args = parser.parse_args()
    print(json.dumps(run(args.linear_dir, args.output_dir, args.reference_index), ensure_ascii=False))
