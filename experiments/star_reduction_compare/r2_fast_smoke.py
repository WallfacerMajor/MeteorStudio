"""Focused real Tk regression for on-demand Siril preview anchors."""
import hashlib
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import app as app_module


def pump(window, seconds=.05):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        window.update()
        time.sleep(.01)


def wait(window, predicate, timeout=30):
    end=time.monotonic()+timeout
    while not predicate():
        pump(window)
        assert time.monotonic()<end,window.status.get()


def click(window, widget):
    widget.event_generate('<ButtonPress-1>',x=widget.winfo_width()//2,y=widget.winfo_height()//2)
    widget.event_generate('<ButtonRelease-1>',x=widget.winfo_width()//2,y=widget.winfo_height()//2)
    pump(window,.08)


def main():
    window=app_module.App()
    try:
        window.geometry('1200x820+0+0');pump(window,.25)
        with tempfile.TemporaryDirectory(prefix='star-r2-ui-',ignore_cleanup_errors=True) as folder:
            root=Path(folder)
            h,w=1456,2048
            yy,xx=np.mgrid[:h,:w]
            background=np.empty((h,w,3),np.float32)
            background[:]=(.12,.10,.14)
            signal=np.zeros((h,w),np.float32)
            for x,y,peak,radius in ((430,360,.85,5),(1470,760,.68,9),(980,1120,.95,4),
                                    (720,980,.42,14),(1800,300,.74,6)):
                signal+=peak*np.exp(-((xx-x)**2+(yy-y)**2)/radius**2)
            original=np.clip(background+signal[...,None],0,1)
            stars=root/'stars.fit';starless=root/'starless.fit'
            fits.writeto(stars,np.flipud(original-background).transpose(2,0,1))
            fits.writeto(starless,np.flipud(background).transpose(2,0,1))
            checks=(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
            window.mode_combo.set('仅 Siril');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch('engine.STREAM_PAIR_PIXELS',0),patch.object(app_module,'STREAM_DISPLAY_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
                assert window.live_anchor_cache is None,'first exact import must not prepare anchors'
                window.amount.set(76);window.amount_changed()
                wait(window,lambda:window.live_key==window.preview_key())
                assert window.live_anchor_cache is not None,'first settled change did not prepare anchors'
                assert window.live_anchor_cache['domain']==(0.,1.)
                pair=window.live_pair[0][0][0].pair
                native_read=pair.read
                reads=[]
                with patch.object(pair,'read',side_effect=lambda *a,**k:(reads.append(a),native_read(*a,**k))[1]):
                    coords=window.scale.coords();y=int(coords[1]);start_x=int(coords[0])
                    window.scale.event_generate('<ButtonPress-1>',x=start_x,y=y)
                    fingerprints=[];seen=set()
                    for percentage in np.linspace(76,98,25):
                        x=int(window.scale.winfo_width()*percentage/100)
                        window.scale.event_generate('<B1-Motion>',x=x,y=y,state=0x100)
                        pump(window,.055)
                        assert window.export_button.instate(['disabled'])
                        if window.live_fast_key==window.preview_key():
                            title=window.canvas.itemcget(window.canvas_title_ids['Siril'],'text')
                            assert '快速近似' in title and '精确计算中' not in title,title
                            assert '精确预览计算中' not in window.status.get(),window.status.get()
                        if window.live_fast_key is not None:
                            pixels=np.asarray(window.live_fast_tiles['Siril'][0])
                            marker=(window.live_fast_key[1],hashlib.blake2b(pixels.tobytes(),digest_size=8).hexdigest())
                            if marker not in seen:seen.add(marker);fingerprints.append(marker)
                    assert len(fingerprints)>=3,('no real changing RGB fast frames',fingerprints)
                    assert not reads,('prepared drag reread FITS',len(reads))
                    drag_reads=len(reads)
                    window.scale.event_generate('<ButtonRelease-1>',x=x,y=y)
                    assert not window.scale_dragging
                    assert window.export_button.instate(['disabled'])
                    wait(window,lambda:window.live_key==window.preview_key())
                    assert window.export_button.instate(['!disabled'])
                assert window.live_fast_key is None,'exact frame did not clear near frame'
                # At 1:1, a held slider still schedules exact native ROI work.
                window.set_zoom(1)
                wait(window,lambda:window.live_key==window.preview_key())
                with patch.object(app_module,'STREAM_DISPLAY_PIXELS',20_000_000):
                    coords=window.scale.coords();y=int(coords[1])
                    window.scale.event_generate('<ButtonPress-1>',x=int(coords[0]),y=y)
                    window.scale.event_generate('<B1-Motion>',x=int(window.scale.winfo_width()*.65),y=y,state=0x100)
                    pump(window,.12)
                    assert window.scale_dragging
                    assert window.live_future is not None and window.live_rendering_key==window.preview_key(), \
                        '1:1 held slider incorrectly deferred exact work'
                    window.scale.event_generate('<ButtonRelease-1>',x=int(window.scale.winfo_width()*.65),y=y)
                    wait(window,lambda:window.live_key==window.preview_key())
                assert checks==(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
                print({'anchor_domain':'0..100%','distinct_fast_rgb_frames':len(fingerprints),
                       'prepared_drag_fits_reads':drag_reads,'settled_exact_export':'enabled',
                       'held_1to1_exact':'scheduled','inputs':'unchanged'})
    finally:
        window.destroy()


if __name__=='__main__':main()
