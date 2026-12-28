"""Numerical checks for the branch transition's read-only RGB16 path."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from experiments.winter_milky_way.branch_transition import render


class BranchTransitionTests(unittest.TestCase):
    def test_zero_strength_and_camera_median(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            h, w = 97, 129
            reference = np.full((h,w,3),12000,np.uint16)
            reference[36:,:] = 7000
            reference[28:36,40:90] = 6500  # moving fine canopy
            reference[29,62] = 24000  # one true reference star
            sky = np.full_like(reference,15000)
            mask = np.zeros((h,w),np.uint8)
            mask[36:] = 255
            paths = {}
            for name, image in (("ref",reference),("sky",sky),("mask",mask)):
                paths[name] = root/f"{name}.tif"
                tifffile.imwrite(paths[name],image)
            rng = np.random.default_rng(4)
            lights = []
            for i in range(5):
                image = np.full((h,w,3),6000,np.int32)
                image[36:] = 3500
                image[28:36,40+i:90+i] = 3200
                image += rng.normal(0,180,image.shape).astype(np.int32)
                if i == 2:
                    image[29,62] = 14000
                light = root/f"light-{i}.tif"
                tifffile.imwrite(light,np.clip(image,0,65535).astype(np.uint16))
                lights.append(light)
            prepared = {"reference":str(paths["ref"]),"sky":str(paths["sky"]),
                        "mask":str(paths["mask"]),"lights":[str(p) for p in lights],
                        "accepted":[[i,0,0] for i in (2,1,3,0,4)],
                        "reference_index":2,"crop_xywh":[0,0,w,h]}
            old = root/"old.tif"
            tifffile.imwrite(old,np.full_like(reference,12345))
            exact = root/"exact.tif"
            report = render(prepared,exact,transition_strength=0,
                            ground_denoise_strength=0,legacy_path=old)
            self.assertTrue(report["legacy_exact"])
            self.assertEqual(old.read_bytes(),exact.read_bytes())
            plain = root/"plain.tif"
            render(prepared,plain,transition_strength=0,ground_denoise_strength=0)
            expected = np.uint16(np.rint(sky*(1-mask[...,None].astype(np.float32)/255)+
                                          reference*(mask[...,None].astype(np.float32)/255)))
            self.assertTrue(np.array_equal(tifffile.imread(plain),expected))
            result = root/"new.tif"
            report = render(prepared,result,transition_strength=1,
                            ground_denoise_strength=.35)
            output = tifffile.memmap(result)
            with tifffile.TiffFile(result) as handle:
                self.assertFalse(handle.is_bigtiff)
            self.assertEqual(output.dtype,np.uint16)
            self.assertEqual(output.shape,reference.shape)
            self.assertTrue(Path(report["protection"]).exists())
            self.assertEqual(int(output[29,62].max()),24000)
            self.assertGreater(float(np.mean(output[0])),14000)
            output._mmap.close()
            ground_only = root/"ground-only.tif"
            render(prepared,ground_only,transition_strength=0,
                   ground_denoise_strength=.3)
            isolated = tifffile.memmap(ground_only)
            self.assertTrue(np.array_equal(isolated[:36],sky[:36]))
            isolated._mmap.close()
            auto = mask.copy()
            auto[29:34,50:59] = 255
            tifffile.imwrite(root/"auto.tif",auto)
            prepared["auto_mask"] = str(root/"auto.tif")
            hand = root/"hand.tif"
            report = render(prepared,hand,transition_strength=1)
            protection = tifffile.memmap(report["protection"])
            self.assertEqual(int(protection[30,55]),0)
            protection._mmap.close()
            footprint = np.zeros((h,w),np.uint8)
            footprint[30,55] = 255
            tifffile.imwrite(root/"footprint.tif",footprint)
            prepared["auto_mask"] = str(paths["mask"])
            prepared["manual_override"] = str(root/"footprint.tif")
            report = render(prepared,root/"footprint-result.tif",transition_strength=1)
            protection = tifffile.memmap(report["protection"])
            self.assertEqual(int(protection[30,55]),0)
            protection._mmap.close()


if __name__ == "__main__":
    unittest.main()
