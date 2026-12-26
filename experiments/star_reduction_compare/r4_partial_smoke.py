"""Real Tk native-area positive-C partial and strength retarget regression."""
import hashlib
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import app as app_module
from engine import blend_strong_components
from r2_fast_smoke import click,pump,wait
from r3_strong_smoke import drag


def main():
    window=app_module.App()
    try:
        window.geometry('1200x820+0+0');pump(window,.25)
        with tempfile.TemporaryDirectory(prefix='star-r4-ui-',ignore_cleanup_errors=True) as folder:
            root=Path(folder)
            h,w=1024,1536
            yy,xx=np.mgrid[:h,:w]
            background=np.full((h,w,3),.15,np.float32)
            source=background+(.75*np.exp(-((xx-650)**2+(yy-500)**2)/50))[...,None]
            source=np.broadcast_to(source,background.shape).copy()
            source[40:56,40:56]=.03
            stars=root/'stars.fit';starless=root/'starless.fit'
            fits.writeto(stars,np.flipud(source-background).transpose(2,0,1))
            fits.writeto(starless,np.flipud(background).transpose(2,0,1))
            stamps=(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
            window.mode_combo.set('仅 Siril');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch('engine.STREAM_PAIR_PIXELS',0),patch.object(app_module,'STREAM_DISPLAY_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
                pair=window.live_pair[0][0][0].pair
                native_rows=pair._rows
                native_read=pair.read
                ui_thread=threading.get_ident();ui_reads=[]
                def slow_rows(*args):
                    time.sleep(.05)
                    return native_rows(*args)
                def observed_read(*args,**kwargs):
                    if threading.get_ident()==ui_thread:ui_reads.append(args)
                    return native_read(*args,**kwargs)
                with patch.object(pair,'_rows',side_effect=slow_rows),patch.object(
                        pair,'read',side_effect=observed_read),patch.object(
                        app_module,'MIN_PIPELINE_AVAILABLE',1<<60):
                    start=time.monotonic()
                    heartbeats=[];heartbeat_active=True;expected_tick=start+.02
                    def tick():
                        nonlocal expected_tick,heartbeat_active
                        now=time.monotonic()
                        heartbeats.append((now-expected_tick)*1000)
                        expected_tick=now+.02
                        if heartbeat_active:window.after(20,tick)
                    window.after(20,tick)
                    window.mode_combo.set('强去星')
                    window.mode_combo.event_generate('<<ComboboxSelected>>')
                    first=None
                    deadline=time.monotonic()+15
                    while window.live_key!=window.preview_key():
                        pump(window,.02)
                        bands=window.live_partial_tiles.get('强去星',[])
                        if first is None and window.live_partial_key==window.preview_key() and bands:
                            first=(bands[0][0],bands[0][2],time.monotonic()-start)
                            assert window.export_button.instate(['disabled'])
                            title=window.canvas.itemcget(window.canvas_title_ids['强去星'],'text')
                            assert '原像素精确分段' in title,title
                        assert time.monotonic()<deadline,window.status.get()
                    full_time=time.monotonic()-start
                    heartbeat_active=False
                    assert first is not None and first[2]<full_time-.05,(first,full_time)
                    exact,_,exact_top=window.live_tiles['强去星'][:3]
                    band,band_top,_=first
                    begin=band_top-exact_top
                    np.testing.assert_array_equal(np.asarray(band),
                                                  np.asarray(exact)[begin:begin+band.height])
                    assert window.export_button.instate(['!disabled'])
                    # Force a second cold scan; completed B/P rows should be
                    # remixed to a new strength without another source scan.
                    window.live_component_cache.clear()
                    drag(window,.92)
                    wait(window,lambda:window.live_partial_key==window.preview_key() and
                         bool(window.live_partial_tiles.get('强去星')),10)
                    prior_key=window.live_partial_key
                    drag(window,.95)
                    wait(window,lambda:window.live_partial_key==window.preview_key() and
                         bool(window.live_partial_tiles.get('强去星')),10)
                    assert window.live_partial_key!=prior_key
                    assert window.export_button.instate(['disabled'])
                    shown=window.live_partial_tiles['强去星'][0][0]
                    prefix=[]
                    for begin,end,components in window.live_strong_partial_cache['bands']:
                        if end<=shown.height:prefix.append(components)
                    raw=np.concatenate(prefix,axis=0)
                    expected=blend_strong_components((None,raw[:,:,:3],raw[:,:,3:]),
                                                     window.amount.get()/100)
                    np.testing.assert_array_equal(np.asarray(shown),expected)
                    drag(window,0)
                    assert not window.live_partial_tiles.get('强去星')
                    title=window.canvas.itemcget(window.canvas_title_ids['强去星'],'text')
                    assert '原像素精确分段' not in title,title
                    wait(window,lambda:window.live_key==window.preview_key())
                    assert window.export_button.instate(['!disabled'])
                    # A mode switch and a zoom each clear the visible old
                    # prefix immediately, even if their old worker finishes.
                    window.live_component_cache.clear()
                    drag(window,.89)
                    wait(window,lambda:window.live_partial_key==window.preview_key() and
                         bool(window.live_partial_tiles.get('强去星')),10)
                    window.view_combo.set('Siril')
                    window.view_combo.event_generate('<<ComboboxSelected>>')
                    pump(window,.03)
                    assert window.live_strong_partial_cache is None
                    assert not window.live_partial_tiles.get('强去星')
                    wait(window,lambda:window.live_key==window.preview_key())
                    window.mode_combo.set('强去星')
                    window.mode_combo.event_generate('<<ComboboxSelected>>')
                    wait(window,lambda:window.live_partial_key==window.preview_key() and
                         bool(window.live_partial_tiles.get('强去星')),10)
                    window.set_zoom(1)
                    assert window.live_strong_partial_cache is None
                    assert not window.live_partial_tiles.get('强去星')
                    wait(window,lambda:window.live_key==window.preview_key())
                assert stamps==(hashlib.sha256(stars.read_bytes()).digest(),
                                hashlib.sha256(starless.read_bytes()).digest())
                assert not ui_reads,('partial UI read native FITS',ui_reads)
                print({'first_exact_band_s':round(first[2],3),'full_exact_s':round(full_time,3),
                       'first_band_final_max_delta':0,'retarget_partial':'current strength',
                       'zero_mode_zoom_clear_bands':True,'ui_fits_reads':0,
                       'heartbeat_p95_ms':round(float(np.percentile(heartbeats,95)),2),
                       'heartbeat_max_ms':round(float(max(heartbeats)),2),
                       'inputs':'unchanged'})
    finally:
        window.destroy()


if __name__=='__main__':main()
