"""Fast TIFF source reading must preserve complete 16-bit export bytes."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from meteor_composer_core import Stroke, atomic_write_jpeg, export_composite_layers, read_image


class CompositeExportRoiReadTests(unittest.TestCase):
    def test_labeled_jpeg_8bit_input_matches_legacy_16bit_roundtrip(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            values = np.arange(128 * 192 * 3, dtype=np.uint32).reshape(128, 192, 3)
            image8 = (values % 256).astype(np.uint8)
            direct, legacy = root / 'direct.jpg', root / 'legacy.jpg'
            atomic_write_jpeg(direct, image8)
            atomic_write_jpeg(legacy, image8.astype(np.uint16) * 257)
            self.assertEqual(hashlib.sha256(direct.read_bytes()).hexdigest(),
                             hashlib.sha256(legacy.read_bytes()).hexdigest())

    def test_native_and_full_source_read_have_identical_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs = root / 'inputs'
            inputs.mkdir()
            base = np.full((128, 192, 3), 1200, np.uint16)
            base[:, :, 1] += np.arange(192, dtype=np.uint16)[None, :]
            base_path = inputs / 'base.tif'
            tifffile.imwrite(base_path, base, photometric='rgb')
            paths = []
            for index, compression in enumerate((None, 'deflate', None)):
                image = base.copy()
                image[24 + index * 28:29 + index * 28, 20:155] += 23000
                if index == 2:
                    image = image.astype('>u2')
                path = inputs / f'source_{index}.tif'
                tifffile.imwrite(path, image, photometric='rgb', compression=compression)
                paths.append(path)
            original = inputs / 'original.tif'
            tifffile.imwrite(original, np.full((96, 146, 3), 1600, np.uint16),
                             photometric='rgb')
            before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (base_path, *paths, original)}
            strokes = {
                path: [
                    Stroke([(.11, .18 + index * .22), (.76, .18 + index * .22)],
                           9, 4, locked=True, auto_score=85),
                    Stroke([(.82, .74), (.95, .80)], 7, 3, locked=True,
                           auto_score=95, offset_x=-.03, rotation=7),
                ] for index, path in enumerate(paths)
            }
            # One original-mode mark exercises centred placement of a smaller
            # original frame; far-apart masks exercise the union crop.
            strokes[paths[0]][1].source_mode = 'original'
            pairs = {str(path): base_path for path in paths}
            originals = {str(paths[0]): original}
            defaults = {'match_exposure': False, 'curve_enabled': False,
                        'curve_shadows': 15, 'curve_highlights': 25,
                        'preserve_brightness': True, 'meteor_brightness': 100,
                        'background_cleanup': 70, 'auto_optimize': True}

            def export(label, reader):
                result = export_composite_layers(
                    root / label, strokes, pairs, {}, defaults, True, False,
                    '滤色', originals, 'combined', image_reader=reader,
                )
                folder = result[1]
                return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in folder.rglob('*') if path.is_file()
                        and path.name != 'processing_report.json'}

            self.assertEqual(export('native', None), export('full', read_image))
            self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                      for path in before})


if __name__ == '__main__':
    unittest.main()
