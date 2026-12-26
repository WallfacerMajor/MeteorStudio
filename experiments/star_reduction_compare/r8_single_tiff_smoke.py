"""Focused real Tk open/fit/1:1/fallback check for a large memmappable TIFF."""
import hashlib
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import tifffile
from PIL import ImageCms

import app as app_module
from r2_fast_smoke import click,pump,wait


def main():
    with tempfile.TemporaryDirectory(prefix='star-r8-single-',ignore_cleanup_errors=True) as folder:
        root=Path(folder)
        h,w=768,1024
        yy,xx=np.mgrid[:h,:w]
        source=np.empty((h,w,3),np.uint16)
        for channel,base in enumerate((1000,1800,2500)):
            signal=base+400*np.sin(xx*.03)+300*np.cos(yy*.04)
            signal+=56000*np.exp(-((xx-510)**2+(yy-325)**2)/18)
            source[...,channel]=np.rint(np.clip(signal,0,65535)).astype(np.uint16)
        plain=root/'plain.tif';compressed=root/'compressed.tif'
        profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        tifffile.imwrite(plain,source,photometric='rgb',metadata=None,iccprofile=profile)
        tifffile.imwrite(compressed,source,photometric='rgb',metadata=None,compression='deflate')
        stamps={path:(path.stat().st_size,path.stat().st_mtime_ns,hashlib.sha256(path.read_bytes()).digest())
                for path in (plain,compressed)}
        window=app_module.App()
        try:
            window.geometry('1300x900+0+0');pump(window,.25)
            started=threading.Event();release=threading.Event()
            second_started=threading.Event();second_release=threading.Event();renders=[0]
            original_render=app_module.render_reduced_viewport
            native_threads=[]
            original_getitem=app_module.BoundedTiffArray.__getitem__
            def observed_getitem(self,key):
                native_threads.append(threading.current_thread().name)
                return original_getitem(self,key)
            def gated_render(*args,**kwargs):
                renders[0]+=1
                if renders[0]==1:
                    started.set();assert release.wait(8)
                elif renders[0]==2:
                    second_started.set();assert second_release.wait(8)
                return original_render(*args,**kwargs)
            with (patch.object(app_module,'STREAM_DISPLAY_PIXELS',0),
                  patch.object(app_module.BoundedTiffArray,'__getitem__',observed_getitem),
                  patch.object(app_module,'render_reduced_viewport',side_effect=gated_render),
                  patch('app.filedialog.askopenfilename',return_value=str(plain))):
                click(window,window.open_button)
                wait(window,lambda:not window.running)
                wait(window,started.is_set)
                assert isinstance(window.single_image,app_module.LargeTiffImage)
                assert window.single_image.profile==profile
                assert window.single_exact_key is None
                assert '抽样占位' in window.canvas.itemcget(window.canvas_title_ids['原图'],'text')
                assert not window.workspaces,'native TIFF created a disk pyramid'
                release.set()
                wait(window,lambda:window.single_exact_key==window._single_view_key())
                image=np.asarray(window.single_exact_tile[0])
                expected=cv2.resize(source.astype(np.float32)/65535,
                                    (image.shape[1],image.shape[0]),interpolation=cv2.INTER_AREA)
                expected=np.rint(np.clip(expected,0,1)*255).astype(np.uint8)
                assert np.max(np.abs(image.astype(np.int16)-expected.astype(np.int16)))<=1
                assert '原像素精确' in window.canvas.itemcget(window.canvas_title_ids['原图'],'text')
                window.canvas.event_generate('<MouseWheel>',delta=120,x=400,y=300)
                wait(window,second_started.is_set)
                old_key=window.single_target_key
                window.canvas.event_generate('<MouseWheel>',delta=120,x=400,y=300)
                pump(window,.12)
                assert window.single_target_key!=old_key
                assert window.single_exact_key is None
                second_release.set()
                wait(window,lambda:window.single_exact_key==window._single_view_key())
                assert window.single_exact_key!=old_key
                click(window,window.actual_button)
                wait(window,lambda:window.single_exact_key==window._single_view_key())
                actual=np.asarray(window.single_exact_tile[0])
                pw=window.canvas.winfo_width();ph=window.canvas.winfo_height()-30
                left,top=window.center[0]-pw/2,window.center[1]-ph/2
                x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
                direct=np.rint(source[y0:y0+actual.shape[0],x0:x0+actual.shape[1]].astype(np.float32)/65535*255).astype(np.uint8)
                assert np.array_equal(actual,direct)
                assert 'MainThread' not in native_threads,native_threads
            with (patch.object(app_module,'STREAM_DISPLAY_PIXELS',0),
                  patch('app.filedialog.askopenfilename',return_value=str(compressed))):
                click(window,window.open_button)
                wait(window,lambda:not window.running)
                assert window.single_image is None
                assert isinstance(window.images['原图'],app_module.PyramidImage)
            for path,stamp in stamps.items():
                assert (path.stat().st_size,path.stat().st_mtime_ns,hashlib.sha256(path.read_bytes()).digest())==stamp
            print({'uncompressed_native_placeholder_and_exact':True,'one_to_one_exact':True,
                   'main_thread_native_reads':0,'disk_pyramid_for_native':False,
                   'compressed_fallback':True,'sources_read_only':True})
        finally:
            release.set();second_release.set()
            window.destroy()


if __name__=='__main__':main()
