"""Independent local plate-solve CLI; no Tk or StarNet2 dependency."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from winter_astrometry import _read_rgb, solve


def main(argv=None):
    parser = argparse.ArgumentParser(description="Local ASTAP/W08 astronomy review, source read-only")
    parser.add_argument("photo", type=Path)
    parser.add_argument("--fov", type=float, nargs="+", default=[35, 38, 30, 45], help="crop height field of view in degrees, tried in order")
    parser.add_argument("--crop-width", type=float, default=.46, help="fraction of full photo width")
    parser.add_argument("--crop-height", type=float, default=.54, help="fraction of full photo height")
    parser.add_argument("--timeout", type=float, default=45, help="seconds per attempt")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--overlay", type=Path, help="optional review-only annotated copy")
    args = parser.parse_args(argv)
    if not 0.2 <= args.crop_width <= .95 or not 0.2 <= args.crop_height <= .95:
        parser.error("crop fractions must be 0.2..0.95")
    result = solve(args.photo, fovs=args.fov, timeout=args.timeout,
                   crop_fraction=args.crop_width, height_fraction=args.crop_height)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.overlay and result["ok"]:
        image = _read_rgb(args.photo)
        factor = min(1, 1600/max(image.shape[:2]))
        view = cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
        if view.dtype == np.uint16:
            view = np.clip(view / 257, 0, 255).astype(np.uint8)
        view = cv2.cvtColor(view, cv2.COLOR_RGB2BGR)
        for target in result["targets"]:
            center = (round(target["x"]*factor), round(target["y"]*factor))
            cv2.circle(view, center, max(3, round(target["radius"]*factor)), (40, 230, 250), 2)
            cv2.putText(view, target["catalogue"], (center[0]+5, center[1]-5), cv2.FONT_HERSHEY_SIMPLEX,
                        .5, (255, 255, 255), 1, cv2.LINE_AA)
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), view)
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
