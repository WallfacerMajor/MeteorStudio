"""Write measured emission signal previews for visual review; never edits source."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import tifffile

try:
    from .emission import analyze_emission
except ImportError:
    from emission import analyze_emission


def _png(path: Path, rgb: np.ndarray) -> None:
    cv2.imwrite(str(path), cv2.cvtColor(np.uint8(np.rint(np.clip(rgb, 0, 1)*255)), cv2.COLOR_RGB2BGR))


def run(source: Path, ground_mask: Path, output: Path, *, width: int = 1600) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    image = tifffile.imread(source)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected RGB16 TIFF")
    h, w = image.shape[:2]
    size = (width, round(h*width/w))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)/65535
    ground = cv2.resize(tifffile.imread(ground_mask), size, interpolation=cv2.INTER_AREA).astype(np.float32)/255
    sky = 1-ground
    delta = analyze_emission(small, sky)
    lifted = np.clip(small + delta*.88*.65, 0, 1)
    heat = np.clip(delta[..., 0]/.12, 0, 1)
    _png(output/'original.png', small)
    _png(output/'emission.png', lifted)
    _png(output/'signal.png', np.stack((heat, heat*.22, heat*.08), axis=-1))
    _png(output/'comparison.png', np.concatenate((small, lifted), axis=1))
    boxes = {'rose': (3300, 400, 3900, 950), 'm42': (4750, 950, 5300, 1550),
             'orion_arc': (4400, 500, 5000, 1200)}
    for name, (x0, y0, x1, y1) in boxes.items():
        a, b = round(x0*width/w), round(x1*width/w)
        c, d = round(y0*size[1]/h), round(y1*size[1]/h)
        crop = np.concatenate((small[c:d, a:b], lifted[c:d, a:b]), axis=1)
        _png(output/f'{name}-comparison.png', cv2.resize(crop, (crop.shape[1]*2, crop.shape[0]*2)))
        values = delta[c:d, a:b, 0]
        print(name, 'delta-red median/p90/max=', np.percentile(values, (50, 90, 100)))
    print('overall', np.percentile(delta[..., 0][sky > .5], (50, 90, 99, 100)))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path)
    parser.add_argument('ground_mask', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--width', type=int, default=1600)
    args = parser.parse_args()
    run(args.source, args.ground_mask, args.output, width=args.width)
