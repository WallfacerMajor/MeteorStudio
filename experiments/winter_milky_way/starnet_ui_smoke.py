"""Real Tk event smoke using an independent synthetic RGB16 pair, no StarNet launch."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import tifffile

from app import WinterMilkyWayApp


def _click(widget):
    widget.event_generate("<ButtonPress-1>", x=widget.winfo_width()//2, y=widget.winfo_height()//2)
    widget.event_generate("<ButtonRelease-1>", x=widget.winfo_width()//2, y=widget.winfo_height()//2)


def _until(app, predicate, seconds=30):
    deadline = time.monotonic()+seconds
    while time.monotonic() < deadline:
        app.update()
        if predicate():
            return
        time.sleep(.03)
    raise AssertionError("异步图像加载超时：" + app.status.get())


def run(report_path=None):
    with tempfile.TemporaryDirectory(prefix="winter-starless-tk-") as folder:
        root = Path(folder)
        source = root / "合成原片.tif"
        starless = root / "合成去星.tif"
        y, x = np.mgrid[:160, :240]
        base = np.empty((160, 240, 3), np.uint16)
        base[..., 0] = 7000+x*12
        base[..., 1] = 8500+x*10
        base[..., 2] = 9500+x*9
        original = base.copy()
        original[44:46, 66:68] = [59000, 55000, 52000]
        tifffile.imwrite(source, original, photometric="rgb")
        tifffile.imwrite(starless, base, photometric="rgb")
        app = WinterMilkyWayApp()
        try:
            app.geometry("900x600+-1600+50")
            app.attributes("-alpha", .01)
            app.update()
            with patch("app.has_consent", return_value=False):
                app.load_image(source)
                _until(app, lambda: not app.busy and app.source == source)
            assert app.starless_source is None
            assert all(button.instate(["disabled"]) for button in app.star_views)
            with patch("app.filedialog.askopenfilename", return_value=str(starless)):
                _click(app.star_import_button)
            _until(app, lambda: not app.busy and app.starless_source == starless)
            assert all(not button.instate(["disabled"]) for button in app.star_views)
            assert app.export_button.instate(["!disabled"])
            _click(app.star_views[0])
            _until(app, lambda: app.view_mode.get() == "starless" and app.displayed_preview_id == app.preview_id)
            assert app.starless_source == starless and app.prepared.starless_source == starless
            _click(app.star_views[1])
            _until(app, lambda: app.view_mode.get() == "stars" and app.displayed_preview_id == app.preview_id)
            report = {"status": "passed", "source": str(source), "pair": str(starless),
                      "views": ["enhanced", "starless", "stars"], "bit_depth": 16}
        finally:
            app.close()
    if report_path:
        Path(report_path).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False))
