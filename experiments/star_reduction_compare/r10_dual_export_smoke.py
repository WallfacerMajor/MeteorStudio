"""Real Tk dual native export, exact files, failure cleanup and fallback."""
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


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    with tempfile.TemporaryDirectory(prefix='star-r10-tk-',ignore_cleanup_errors=True) as folder:
        root=Path(folder);inputs=root/'inputs';outputs=root/'outputs'
        inputs.mkdir();outputs.mkdir()
        h,w=1025,519
        yy,xx=np.mgrid[:h,:w]
        background=np.empty((h,w,3),np.float32)
        for channel,value in enumerate((.11,.15,.18)):
            background[...,channel]=value+.01*np.sin(xx*.04)+.01*np.cos(yy*.03)
        stars=(.8*np.exp(-((xx-240)**2+(yy-510)**2)/28)-.035).astype(np.float32)
        original=np.clip(background+stars[...,None],0,1)
        mask=inputs/'mask.fit';starless=inputs/'starless.fit'
        fits.writeto(mask,np.flipud(original-background).transpose(2,0,1))
        fits.writeto(starless,np.flipud(background).transpose(2,0,1))
        stamps={p:(p.stat().st_size,p.stat().st_mtime_ns,digest(p)) for p in (mask,starless)}
        window=app_module.App()
        statuses=[];window.status.trace_add('write',lambda *_:statuses.append(window.status.get()))
        try:
            window.geometry('1250x850+0+0');pump(window,.25)
            window.mode_combo.set('同时计算');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(mask)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch.object(engine,'STREAM_PAIR_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
            assert window.live_pair[0][0][0].pair is not None
            old=app_module.write_reduced_tiff_pair
            calls=[]
            def observed(*args,**kwargs):
                calls.append((args[0],args[1]))
                return old(*args,**kwargs)
            amount=window.amount.get()/100
            original_view,background_view=window.live_pair[0][0]
            references={}
            for method in ('local','siril'):
                path=root/f'reference-{method}.tif'
                engine.write_reduced_tiff(path,original_view,background_view,amount,method)
                references[method]=path
            high=SimpleNamespace(available=2*1024**3)
            selected=outputs/'银河-双法.tif'
            with (patch.object(app_module,'EXPORT_PIPELINE_PIXELS',0),
                  patch.object(app_module.psutil,'virtual_memory',return_value=high),
                  patch.object(app_module,'write_reduced_tiff_pair',side_effect=observed),
                  patch('app.filedialog.asksaveasfilename',return_value=str(selected))):
                click(window,window.export_button)
                wait(window,lambda:not window.running)
            assert len(calls)==1
            destination=window.export_directory
            assert destination is not None and destination.parent==outputs
            names={'local':selected.stem+'-本地'+selected.suffix,
                   'siril':selected.stem+'-Siril'+selected.suffix}
            for method,name in names.items():
                saved=destination/name
                assert saved.is_file() and digest(saved)==digest(references[method]),method
                with tifffile.TiffFile(saved) as tf:
                    assert tf.pages[0].shape==(h,w,3) and tf.pages[0].bitspersample==16
            metadata=json.loads((destination/'comparison.json').read_text(encoding='utf-8'))
            assert metadata['files']==list(names.values()) and metadata['siril_backend']=='逐块等价公式'
            assert any('正在导出本地和 Siril 方案 100%' in value for value in statuses)

            before=set(outputs.iterdir())
            with (patch.object(app_module,'EXPORT_PIPELINE_PIXELS',0),
                  patch.object(app_module.psutil,'virtual_memory',return_value=high),
                  patch.object(engine,'reduce_siril_preview',side_effect=OSError('injected second output')),
                  patch.object(window,'show_log'),
                  patch('app.filedialog.asksaveasfilename',return_value=str(outputs/'失败后重试.tif'))):
                click(window,window.export_button)
                wait(window,lambda:not window.running)
            assert set(outputs.iterdir())==before,'partial timestamp directory survived failure'
            assert window.export_button.instate(['!disabled'])
            with (patch.object(app_module,'EXPORT_PIPELINE_PIXELS',0),
                  patch.object(app_module.psutil,'virtual_memory',return_value=high),
                  patch('app.filedialog.asksaveasfilename',return_value=str(outputs/'失败后重试.tif'))):
                click(window,window.export_button)
                wait(window,lambda:not window.running)
            assert window.export_directory is not None
            assert (window.export_directory/'失败后重试-Siril.tif').is_file()

            low=SimpleNamespace(available=512*1024**2)
            with (patch.object(app_module,'EXPORT_PIPELINE_PIXELS',0),
                  patch.object(app_module.psutil,'virtual_memory',return_value=low),
                  patch.object(app_module,'write_reduced_tiff_pair',side_effect=AssertionError('low RAM used dual')),
                  patch('app.filedialog.asksaveasfilename',return_value=str(outputs/'低内存.tif'))):
                click(window,window.export_button)
                wait(window,lambda:not window.running)
            assert (window.export_directory/'低内存-本地.tif').is_file()
            assert (window.export_directory/'低内存-Siril.tif').is_file()
            for p,stamp in stamps.items():
                assert (p.stat().st_size,p.stat().st_mtime_ns,digest(p))==stamp
            print({'shared_dual_button_export':True,'two_16bit_files_bit_exact':True,
                   'custom_names_manifest_progress':True,'second_output_failure_removed_both':True,
                   'retry_success':True,'low_memory_serial_fallback':True,'sources_read_only':True})
        finally:window.destroy()


if __name__=='__main__':main()
