"""Real Tk return-to-fit cache, stale worker, and source-stamp regression."""
import hashlib
import os
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import app as app_module
from r2_fast_smoke import click,pump,wait


def main():
    with tempfile.TemporaryDirectory(prefix='star-r9-fit-cache-',ignore_cleanup_errors=True) as folder:
        root=Path(folder);h,w=1536,2048
        yy,xx=np.mgrid[:h,:w]
        source=np.empty((h,w,3),np.uint16)
        for channel,base in enumerate((1000,1700,2400)):
            signal=base+220*np.sin(xx*.03)+300*np.cos(yy*.02)
            signal+=50000*np.exp(-((xx-900)**2+(yy-700)**2)/22)
            source[...,channel]=np.rint(np.clip(signal,0,65535)).astype(np.uint16)
        first=root/'first.tif';second=root/'second.tif'
        tifffile.imwrite(first,source,photometric='rgb',metadata=None)
        tifffile.imwrite(second,np.clip(source.astype(np.int32)+800,0,65535).astype(np.uint16),
                         photometric='rgb',metadata=None)
        original_hash=hashlib.sha256(first.read_bytes()).digest()
        window=app_module.App()
        reads=[];original_getitem=app_module.BoundedTiffArray.__getitem__
        held=threading.Event();release=threading.Event();hold_next=[False]
        original_render=app_module.render_reduced_viewport
        def read(self,key):
            reads.append((self.path,key))
            return original_getitem(self,key)
        def render(*args,**kwargs):
            if hold_next[0]:
                hold_next[0]=False
                held.set()
                assert release.wait(8)
            return original_render(*args,**kwargs)
        def exact():
            wait(window,lambda:window.single_exact_key==window._single_view_key())
            return window.single_exact_key,hashlib.sha256(np.asarray(window.single_exact_tile[0]).tobytes()).digest()
        try:
            window.geometry('1280x900+0+0');pump(window,.25)
            with (patch.object(app_module,'STREAM_DISPLAY_PIXELS',0),
                  patch.object(app_module.BoundedTiffArray,'__getitem__',read),
                  patch.object(app_module,'render_reduced_viewport',side_effect=render),
                  patch('app.filedialog.askopenfilename',side_effect=[str(first),str(second)])):
                click(window,window.open_button)
                wait(window,lambda:not window.running)
                fit_key,fit_hash=exact()
                assert window.single_fit_cache[0]==fit_key
                click(window,window.actual_button)
                one_key,_=exact()
                actual=np.asarray(window.single_exact_tile[0])
                pw=window.canvas.winfo_width();ph=window.canvas.winfo_height()-30
                left,top=window.center[0]-pw/2,window.center[1]-ph/2
                x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
                native=np.rint(source[y0:y0+actual.shape[0],x0:x0+actual.shape[1]].astype(np.float32)/65535*255).astype(np.uint8)
                assert np.array_equal(actual,native)
                assert window.single_local_cache[0]==one_key
                for dx,dy in ((45,25),(-30,15),(55,-20)):
                    canvas=window.canvas
                    canvas.event_generate('<ButtonPress-1>',x=400,y=350)
                    canvas.event_generate('<B1-Motion>',x=400+dx,y=350+dy)
                    canvas.event_generate('<ButtonRelease-1>',x=400+dx,y=350+dy)
                    pump(window,.08)
                    local_key,_=exact()
                    assert window.single_local_cache[0]==local_key
                    assert window.single_fit_cache[0]==fit_key
                before_return=len(reads)
                click(window,window.fit_button)
                returned_key,returned_hash=exact()
                pump(window,.25)
                assert returned_key==fit_key and returned_hash==fit_hash
                assert len(reads)==before_return,'return Fit reread native TIFF pixels'
                assert window.single_fit_cache is not None and window.single_local_cache is not None

                hold_next[0]=True
                click(window,window.actual_button)
                wait(window,held.is_set)
                old_token=window.single_token
                before_stale=len(reads)
                click(window,window.fit_button)
                assert window.single_token>old_token
                assert window.single_exact_key==fit_key
                release.set();pump(window,.35)
                assert window.single_exact_key==fit_key
                assert hashlib.sha256(np.asarray(window.single_exact_tile[0]).tobytes()).digest()==fit_hash
                assert len(reads)==before_stale,'cancelled local job read after cached Fit return'

                before_outside=len(reads)
                canvas=window.canvas
                canvas.event_generate('<ButtonPress-1>',x=400,y=350)
                canvas.event_generate('<B1-Motion>',x=-3000,y=-2000)
                canvas.event_generate('<ButtonRelease-1>',x=-3000,y=-2000)
                wait(window,lambda:window.single_outside_key==window._single_view_key())
                assert '当前视口在照片外' in window.status.get()
                assert len(reads)==before_outside
                click(window,window.fit_button)
                assert window.single_exact_key==fit_key and len(reads)==before_outside

                old_canvas=window.canvas.find_all()
                stat=first.stat();os.utime(first,ns=(stat.st_atime_ns,stat.st_mtime_ns+1_000_000))
                window.draw()
                assert '输入 TIFF 已变化' in window.status.get(),window.status.get()
                assert window.single_exact_key is None and window.single_fit_cache is None
                assert window.canvas.find_all()==old_canvas,'source change erased last shown canvas'
                click(window,window.open_button)
                wait(window,lambda:not window.running)
                new_key,_=exact()
                assert new_key!=fit_key and window.single_fit_cache[0]==new_key
                assert window.source==second and window.single_image.path==second
                assert hashlib.sha256(first.read_bytes()).digest()==original_hash
                assert not window.workspaces
            print({'fit_return_native_reads':0,'fit_tile_and_pixels_reused':True,
                   'multiple_pans_preserve_fit':True,'one_to_one_native_exact':True,
                   'stale_local_job_rejected':True,'outside_view_no_read':True,
                   'source_stamp_change_preserves_canvas':True,
                   'new_source_clears_cache':True,'disk_pyramid':False})
        finally:
            release.set();window.destroy()


if __name__=='__main__':main()
