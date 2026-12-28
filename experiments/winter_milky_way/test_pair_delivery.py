"""Offline delivery evidence generated only from a small synthetic TIFF pair."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest

import numpy as np
import tifffile
from PIL import Image

from experiments.winter_milky_way.r5_process_pair import main


class PairDeliveryTests(unittest.TestCase):
    def test_cli_delivers_tight_rgb16_icc_and_offline_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "中文配对"
            root.mkdir()
            y, x = np.mgrid[:240, :360]
            glow = .07+.025*np.exp(-((x-190)/45)**2)
            starless = np.stack((glow*1.08, glow*.96, glow), axis=2)
            original = starless.copy()
            original[70:74, 150:154] += (.4, .3, .2)
            original = np.rint(np.clip(original, 0, 1)*65535).astype(np.uint16)
            starless = np.rint(starless*65535).astype(np.uint16)
            source_path, layer_path = root / "原始叠图.tif", root / "无星图.tif"
            tifffile.imwrite(source_path, original, photometric="rgb", compression="deflate")
            tifffile.imwrite(layer_path, starless, photometric="rgb", compression="deflate")
            settings_path = root / "参数.json"
            settings_path.write_text(json.dumps({"scope":"full", "galaxy":80, "emission":40}), encoding="utf-8")
            folder = main(["--source", str(source_path), "--starless", str(layer_path),
                           "--output", str(root / "output"), "--settings", str(settings_path),
                           "--emission-hue", "100", "--region", "80", "20", "300", "190",
                           "--tight-crop", "10", "5", "350", "240"])
            self.assertEqual(tifffile.imread(folder / "result-tight.tif").shape, (235, 340, 3))
            with tifffile.TiffFile(folder / "result-tight.tif") as tif:
                self.assertIn(34675, tif.pages[0].tags)
            for name in ("original-1400.jpg", "starless-1400.jpg", "stars-1400.jpg",
                         "result-1400.jpg", "巴环同坐标前后.jpg"):
                Image.open(folder / name).verify()
            html = (folder / "查看增强前后.html").read_text(encoding="utf-8")
            self.assertNotIn("src=\"http", html)
            script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
            views = json.loads(re.search(r"const views=(\{.*?\});const viewer=", script, re.S).group(1))
            self.assertEqual(set(views), {"region", "full"})
            for view in views.values():
                images = []
                for key in ("before", "after"):
                    payload = base64.b64decode(view[key].split(",", 1)[1], validate=True)
                    photo = Image.open(BytesIO(payload))
                    self.assertEqual(photo.size, (view["width"], view["height"]))
                    images.append(payload)
                self.assertNotEqual(images[0], images[1])
            syntax = subprocess.run(["node", "--check", "-"], input=script,
                                    text=True, capture_output=True, check=False)
            self.assertEqual(syntax.returncode, 0, syntax.stderr)
            script_path = root / "page.js"
            script_path.write_text(script, encoding="utf-8")
            mock_path = root / "mock.js"
            mock_path.write_text('''const assert=require('node:assert/strict'),vm=require('node:vm'),fs=require('node:fs');
class E{constructor(){this.style={};this.events={};this.attrs={};this.dataset={};this.hidden=false}addEventListener(k,f){this.events[k]=f}setAttribute(k,v){this.attrs[k]=v}setPointerCapture(){}getBoundingClientRect(){return {left:0,width:1000}}}
const ids={};for(const k of ['viewer','before','after','divider','caption','hold'])ids[k]=new E();
const buttons=['region','full'].map(k=>{let b=new E();b.dataset.view=k;return b});
const document={getElementById:k=>ids[k],querySelectorAll:()=>buttons};
vm.runInNewContext(fs.readFileSync(process.argv[2],'utf8'),{document,window:{addEventListener(){}},Math,String});
assert.equal(buttons[0].attrs['aria-pressed'],'true');
ids.viewer.events.pointerdown({clientX:800,pointerId:1});assert.equal(ids.before.style.clipPath,'inset(0 20% 0 0)');
ids.hold.events.pointerdown({pointerId:2});assert.equal(ids.before.style.clipPath,'inset(0 0 0 0)');
ids.hold.events.pointerup({});buttons[1].events.click();assert.equal(buttons[1].attrs['aria-pressed'],'true');''', encoding="utf-8")
            controls = subprocess.run(["node", str(mock_path), str(script_path)],
                                      text=True, capture_output=True, check=False)
            self.assertEqual(controls.returncode, 0, controls.stderr)
            companion = main(["--source", str(source_path), "--starless", str(layer_path),
                              "--enhanced", str(folder / "result.tif"),
                              "--output", str(root / "existing-result"),
                              "--region", "80", "20", "300", "190",
                              "--tight-crop", "10", "5", "350", "240"])
            self.assertTrue(np.array_equal(tifffile.imread(companion / "result.tif"),
                                           tifffile.imread(folder / "result.tif")))
            self.assertTrue((companion / "查看增强前后.html").is_file())


if __name__ == "__main__":
    unittest.main()
