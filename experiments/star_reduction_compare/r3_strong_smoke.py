"""Real Tk strong 0% cancellation/cache and Siril anchor round-trip regression."""
import hashlib
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.io import fits

import app as app_module
from engine import render_reduced_viewport
from r2_fast_smoke import click,pump,wait


def drag(window,fraction,release=True):
    _,y=window.scale.coords();y=int(y)
    x=round(window.scale.winfo_width()*fraction)
    window.scale.event_generate('<ButtonPress-1>',x=int(window.scale.coords()[0]),y=y)
    window.scale.event_generate('<B1-Motion>',x=x,y=y,state=0x100)
    if release:window.scale.event_generate('<ButtonRelease-1>',x=x,y=y)
    pump(window,.07)
    return x,y


def select_mode(window,label):
    window.mode_combo.set(label)
    window.mode_combo.event_generate('<<ComboboxSelected>>')
    pump(window,.08)
    wait(window,lambda:window.live_key==window.preview_key())


def main():
    window=app_module.App()
    try:
        window.geometry('1200x820+0+0');pump(window,.25)
        with tempfile.TemporaryDirectory(prefix='star-r3-ui-',ignore_cleanup_errors=True) as folder:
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
            window.mode_combo.set('强去星');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch('engine.STREAM_PAIR_PIXELS',0),patch.object(app_module,'STREAM_DISPLAY_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
                component_key=next(iter(window.live_component_cache))
                compact=window.live_component_cache[component_key]
                assert compact[0] is None
                entered=threading.Event();cancelled_zero=threading.Event()
                exact_render=app_module.render_reduced_viewport
                def held_zero(*args,**kwargs):
                    if args[2]==0 and args[3]=='strong':
                        entered.set()
                        limit=time.monotonic()+8
                        while not kwargs['cancelled']():
                            time.sleep(.01)
                            assert time.monotonic()<limit,'stale zero was not cancelled'
                        cancelled_zero.set()
                        return None
                    return exact_render(*args,**kwargs)
                with patch.object(app_module,'render_reduced_viewport',side_effect=held_zero):
                    drag(window,0)
                    wait(window,entered.is_set,5)
                    assert window.export_button.instate(['disabled'])
                    drag(window,.95)
                    wait(window,lambda:window.live_key==window.preview_key())
                    assert cancelled_zero.is_set(),'old 0% native scan did not cancel'
                    assert window.live_component_cache[component_key] is compact
                    assert window.export_button.instate(['!disabled'])
                # The first settled 0% uses native O, not B+positive.
                drag(window,0)
                wait(window,lambda:window.live_key==window.preview_key())
                zero_tile=window.live_tiles['强去星'][0]
                expected=render_reduced_viewport(source,background,0,'strong',zero_tile.size)
                np.testing.assert_array_equal(np.asarray(zero_tile),expected)
                assert window.live_component_cache[component_key] is compact
                with patch.object(app_module,'render_strong_components',wraps=app_module.render_strong_components) as rebuild:
                    drag(window,.95)
                    wait(window,lambda:window.live_key==window.preview_key())
                    assert rebuild.call_count==0,'return from 0% rebuilt positive cache'
                # Prepare default-55 Siril anchors, then cross to C and back.
                drag(window,.55)
                wait(window,lambda:window.live_key==window.preview_key())
                select_mode(window,'仅 Siril')
                drag(window,.75)
                wait(window,lambda:window.live_key==window.preview_key())
                anchor=window.live_anchor_cache
                assert anchor is not None and anchor['domain']==(0.,1.)
                select_mode(window,'强去星')
                assert window.live_anchor_cache is anchor
                select_mode(window,'仅 Siril')
                assert window.live_anchor_cache is anchor
                assert window.live_fast_key is None
                x,y=drag(window,.92,release=False)
                wait(window,lambda:window.live_fast_key==window.preview_key(),5)
                assert window.export_button.instate(['disabled'])
                window.scale.event_generate('<ButtonRelease-1>',x=x,y=y)
                wait(window,lambda:window.live_key==window.preview_key())
                assert window.export_button.instate(['!disabled'])
                select_mode(window,'强去星')
                window.live_component_cache.clear()
                for old_key in list(window.live_frame_cache):
                    if old_key[1]==0 and old_key[6]==('强去星',):
                        window.live_frame_cache.pop(old_key)
                # A settled 0% supersedes a cold positive cache scan.
                started=threading.Event();stopped=threading.Event()
                def cancel_on_zero(*args,**kwargs):
                    started.set()
                    limit=time.monotonic()+8
                    while not kwargs['cancelled']():
                        time.sleep(.01)
                        assert time.monotonic()<limit,'settled 0% did not cancel cold positive'
                    stopped.set()
                    return None
                with patch.object(app_module,'render_strong_components',side_effect=cancel_on_zero):
                    drag(window,.63)
                    wait(window,started.is_set,5)
                    drag(window,0)
                    wait(window,stopped.is_set,5)
                    wait(window,lambda:window.live_key==window.preview_key())
                    assert window.amount.get()==0 and window.export_button.instate(['!disabled'])
                zero_key,zero_tiles=window.live_key,window.live_tiles
                # A transient pass over 0% while the pointer remains down
                # must not discard the positive scan that the user still wants.
                started.clear();stopped.clear();unblock=threading.Event();shared_progress=[]
                native_components=app_module.render_strong_components
                def continue_positive(*args,**kwargs):
                    shared_progress.append(kwargs['progress'])
                    started.set()
                    limit=time.monotonic()+8
                    while not unblock.is_set():
                        if kwargs['cancelled']():
                            stopped.set();return None
                        time.sleep(.01)
                        assert time.monotonic()<limit,'positive worker remained gated'
                    return native_components(*args,**kwargs)
                with patch.object(app_module,'render_strong_components',side_effect=continue_positive):
                    drag(window,.64)
                    wait(window,started.is_set,5)
                    x,y=drag(window,0,release=False)
                    assert window.scale_dragging and not window.live_settled_zero
                    x=round(window.scale.winfo_width()*.80)
                    window.scale.event_generate('<B1-Motion>',x=x,y=y,state=0x100)
                    window.scale.event_generate('<ButtonRelease-1>',x=x,y=y)
                    display_token=window.live_display_token
                    window.events.put(('live',zero_key,zero_tiles,display_token+1,None))
                    shared_progress[0](30,100)
                    pump(window,.13)
                    assert window.live_display_token==display_token, 'stale 0% became an intermediate positive frame'
                    assert window.export_button.instate(['disabled'])
                    assert '缓存' in window.status.get() and '· 0%' not in window.status.get(),window.status.get()
                    assert f'目标 {window.amount.get():.0f}%' in window.status.get(),window.status.get()
                    assert '30%' in window.status.get(),window.status.get()
                    unblock.set()
                    wait(window,lambda:window.live_key==window.preview_key())
                    assert not stopped.is_set(),'transient 0% cancelled useful positive cache'
                    assert window.live_component_cache
            assert stamps==(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
            print({'positive_cache':'B/P only','old_zero_cancelled':True,
                   'zero_native_max_delta':0,'positive_after_zero_rebuilds':0,
                   'cold_positive_settled_zero':'cancelled',
                   'cold_positive_transient_zero':'retained',
                   'siril_anchor_roundtrip':'reused','inputs':'unchanged'})
    finally:
        window.destroy()


if __name__=='__main__':main()
