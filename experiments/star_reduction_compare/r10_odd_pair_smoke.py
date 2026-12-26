"""Real Tk odd-dimension FITS preview edge and named 16-bit export regression."""
import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile
from astropy.io import fits

import app as app_module
import engine
from r2_fast_smoke import click,pump,wait


def main():
    with tempfile.TemporaryDirectory(prefix='star-r10-odd-',ignore_cleanup_errors=True) as folder:
        root=Path(folder);inputs=root/'inputs';outputs=root/'outputs'
        inputs.mkdir();outputs.mkdir()
        h,w=519,1025
        yy,xx=np.mgrid[:h,:w]
        background=np.full((h,w,3),.12,np.float32)
        star=(.82*np.exp(-((xx-990)**2+(yy-500)**2)/33)-.01).astype(np.float32)
        original=np.clip(background+star[...,None],0,1)
        stars=inputs/'stars.fit';starless=inputs/'starless.fit'
        fits.writeto(stars,np.flipud(original-background).transpose(2,0,1))
        fits.writeto(starless,np.flipud(background).transpose(2,0,1))
        stamps={p:(p.stat().st_size,p.stat().st_mtime_ns,hashlib.sha256(p.read_bytes()).digest())
                for p in (stars,starless)}
        window=app_module.App()
        try:
            window.geometry('1000x620+0+0');pump(window,.25)
            window.mode_combo.set('同时计算');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch.object(engine,'STREAM_PAIR_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
            assert window.live_tiles['Siril'][0].size[0]>0
            fit_box=window.live_tiles['Siril'][3]
            assert fit_box==(0,0,w,h),fit_box
            click(window,window.actual_button)
            wait(window,lambda:window.live_key==window.preview_key())
            canvas=window.canvas
            canvas.event_generate('<ButtonPress-1>',x=400,y=350)
            canvas.event_generate('<B1-Motion>',x=-50,y=200)
            canvas.event_generate('<ButtonRelease-1>',x=-50,y=200)
            pump(window,.12)
            wait(window,lambda:window.live_key==window.preview_key())
            box=window.live_tiles['Siril'][3]
            assert box[2]==w and box[3]==h,box
            selected=outputs/'奇数边界.tif'
            with (patch.object(app_module,'EXPORT_PIPELINE_PIXELS',0),
                  patch.object(app_module.psutil,'virtual_memory',return_value=SimpleNamespace(available=2*1024**3)),
                  patch('app.filedialog.asksaveasfilename',return_value=str(selected))):
                click(window,window.export_button)
                wait(window,lambda:not window.running)
            destination=window.export_directory
            assert destination is not None
            metadata=json.loads((destination/'comparison.json').read_text(encoding='utf-8'))
            assert len(metadata['files'])==2
            for name in metadata['files']:
                with tifffile.TiffFile(destination/name) as tf:
                    assert tf.pages[0].shape==(h,w,3)
                    assert tf.pages[0].bitspersample==16
            for path,stamp in stamps.items():
                assert (path.stat().st_size,path.stat().st_mtime_ns,hashlib.sha256(path.read_bytes()).digest())==stamp
            print({'odd_dimensions':[w,h],'fit_roi':fit_box,'right_bottom_roi':box,'fit_exact_ready':True,
                   'named_16bit_both_export':True,'source_read_only':True})
        finally:window.destroy()


if __name__=='__main__':main()
