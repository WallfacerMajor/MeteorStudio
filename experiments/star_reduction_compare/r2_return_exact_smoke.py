"""Real Tk A→B→A strength race with an old worker held in flight."""
import hashlib
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import app as app_module
from r2_fast_smoke import click,pump,wait


def drag(window,x):
    _,y=window.scale.coords();y=int(y)
    window.scale.event_generate('<ButtonPress-1>',x=int(window.scale.coords()[0]),y=y)
    window.scale.event_generate('<B1-Motion>',x=int(x),y=y,state=0x100)
    window.scale.event_generate('<ButtonRelease-1>',x=int(x),y=y)
    pump(window,.025)


def main():
    window=app_module.App()
    gate=threading.Event()
    try:
        window.geometry('1200x820+0+0');pump(window,.25)
        with tempfile.TemporaryDirectory(prefix='star-return-ui-',ignore_cleanup_errors=True) as folder:
            root=Path(folder)
            h,w=1024,1536
            b=np.full((h,w,3),.15,np.float32)
            yy,xx=np.ogrid[:h,:w]
            star=(.8*np.exp(-((xx-700)**2+(yy-500)**2)/100))[...,None]
            o=np.clip(b+star,0,1)
            stars=root/'stars.fit';starless=root/'starless.fit'
            fits.writeto(stars,np.flipud(o-b).transpose(2,0,1))
            fits.writeto(starless,np.flipud(b).transpose(2,0,1))
            stamps=(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
            window.mode_combo.set('强去星');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch('engine.STREAM_PAIR_PIXELS',0),patch.object(app_module,'STREAM_DISPLAY_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
                a_x=round(window.scale.winfo_width()*.60)
                drag(window,a_x)
                wait(window,lambda:window.live_key==window.preview_key())
                a_key=window.preview_key()
                assert window.live_component_cache
                entered=threading.Event()
                native_blend=app_module.blend_strong_components
                def held_blend(components,amount):
                    if amount>.8:
                        entered.set()
                        assert gate.wait(8),'held old worker timed out'
                    return native_blend(components,amount)
                with patch.object(app_module,'blend_strong_components',side_effect=held_blend):
                    drag(window,round(window.scale.winfo_width()*.88))
                    wait(window,entered.is_set,5)
                    drag(window,a_x)
                    assert window.preview_key()==a_key
                    assert window.live_key==a_key
                    assert window.export_button.instate(['!disabled'])
                    # Simulate LRU eviction and a delayed duplicate callback.
                    window.live_frame_cache.pop(a_key,None)
                    window.render_live()
                    pump(window,.12)
                    assert window.live_key==a_key and window.export_button.instate(['!disabled'])
                    assert '· 0%' not in window.status.get(),window.status.get()
                    # A late matching-key progress item cannot replace "ready".
                    window.events.put(('live_progress',a_key,'强去星',1,h,window.live_token))
                    pump(window,.12)
                    assert '行）' not in window.status.get(),window.status.get()
                    gate.set();pump(window,.5)
                    assert window.live_key==a_key and window.export_button.instate(['!disabled'])
                    assert '· 0%' not in window.status.get(),window.status.get()
                    wait(window,lambda:window.live_future.done())
                    assert window.live_after is None
                    window.status.set(f'精确预览 {window.amount.get():.0f}% · 0%')
                    window.result_label.configure(text=f'精确预览 {window.amount.get():.0f}% 计算中 · 未保存')
                    window.draw()  # Real canvas redraw with a completed old future.
                    assert window.status.get().endswith('已就绪'),window.status.get()
                    assert '计算中' not in window.result_label.cget('text')
                    window.status.set('处理完成 · 结果已保存为 16 位 TIFF')
                    window.result_label.configure(text='已保存 · 62%')
                    window.draw()
                    assert window.status.get()=='处理完成 · 结果已保存为 16 位 TIFF'
                    assert window.result_label.cget('text')=='已保存 · 62%'
            assert stamps==(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
            print({'return_exact':'ready','old_worker':'ignored','late_progress':'ignored','inputs':'unchanged'})
    finally:
        gate.set()
        window.destroy()


if __name__=='__main__':main()
