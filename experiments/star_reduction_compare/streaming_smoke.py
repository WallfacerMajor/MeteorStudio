"""Real Tk event regression for the large-image streaming path on a small fixture."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

import numpy as np
import tifffile
import cv2
from astropy.io import fits

from engine import reduce_siril_preview, reduce_strong_preview


def run(app):
    def pump(seconds=.08):
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            app.update();time.sleep(.01)

    def click(widget):
        window=widget.winfo_toplevel()
        window.attributes('-topmost',True);window.lift();window.focus_force();pump(.08)
        x,y=widget.winfo_width()//2,widget.winfo_height()//2
        assert app.winfo_containing(widget.winfo_rootx()+x,widget.winfo_rooty()+y)==widget
        widget.event_generate('<ButtonPress-1>',x=x,y=y)
        widget.event_generate('<ButtonRelease-1>',x=x,y=y)
        pump(.08)

    def wait_idle():
        deadline=time.monotonic()+35
        while app.running:
            pump(.05)
            assert time.monotonic()<deadline,app.status.get()

    def wait_preview():
        deadline=time.monotonic()+35
        while app.live_key!=app.preview_key():
            pump(.05)
            assert time.monotonic()<deadline,app.status.get()

    def compare_preview_to_saved(saved,view='Siril'):
        wait_preview()
        tile=app.live_tiles[view][0]
        names=app.names()
        pw=max(1,app.canvas.winfo_width()//len(names))
        ph=max(1,app.canvas.winfo_height()-30)
        left=app.center[0]-pw/app.zoom/2
        top=app.center[1]-ph/app.zoom/2
        x0,y0=max(0,int(np.floor(left))),max(0,int(np.floor(top)))
        x1,y1=min(w,int(np.ceil(left+pw/app.zoom))),min(h,int(np.ceil(top+ph/app.zoom)))
        source=np.asarray(saved[y0:y1,x0:x1],np.float32)/65535
        expected=np.rint(cv2.resize(source,tile.size,interpolation=cv2.INTER_AREA if app.zoom<1 else cv2.INTER_LINEAR)*255).astype(np.uint8)
        difference=np.abs(np.asarray(tile).astype(np.int16)-expected.astype(np.int16))
        assert difference.max()<=2,(difference.max(),difference.mean(),app.zoom)

    app.geometry('1200x820+0+0');pump(.25)
    # Exercise the same bounded FITS read/compute pipeline on a small fixture.
    sys.modules[app.__class__.__module__].STREAM_DISPLAY_PIXELS=0
    sys.modules[app.__class__.__module__].MIN_PIPELINE_AVAILABLE=0
    statuses=[]
    app.status.trace_add('write',lambda *_:statuses.append(app.status.get()))
    with tempfile.TemporaryDirectory(prefix='star-stream-ui-',ignore_cleanup_errors=True) as folder:
        root=Path(folder)
        h,w=1630,512
        yy,xx=np.mgrid[:h,:w]
        background=np.full((h,w,3),.15,np.float32)
        original=background+(.7*np.exp(-((xx-240)**2+(yy-800)**2)/30))[...,None]
        original=np.broadcast_to(original,(h,w,3)).copy()
        stars=root/'星点图.fit';starless=root/'无星图.fit'
        fits.writeto(stars,np.flipud(original-background).transpose(2,0,1))
        fits.writeto(starless,np.flipud(background).transpose(2,0,1))
        input_hashes=(hashlib.sha256(stars.read_bytes()).hexdigest(),hashlib.sha256(starless.read_bytes()).hexdigest())
        app.mode_combo.set('强去星')
        app.mode_combo.event_generate('<<ComboboxSelected>>')
        pump(.08)
        assert app.view.get()=='强去星'
        click(app.empty_pair_button)
        with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
            click(app.pair_pick_buttons['starless'])
            click(app.pair_pick_buttons['stars'])
        with patch('engine.STREAM_PAIR_PIXELS',0):
            click(app.pair_import_button)
            wait_idle()
        assert app.live_pair is not None,app.status.get()
        assert app.images['原图'].size==(w,h)
        assert len(app.live_pair[0])==2
        wait_preview()
        assert app.mode.get()=='强去星' and app.live_key==app.preview_key()
        assert app.live_component_cache
        assert json.loads((app.session/'input.json').read_text(encoding='utf-8'))['lazy_fits_pair_version']==1
        assert not (app.session/'input.float32.npy').exists()
        assert not (app.session/'input.tif').exists()
        pair=app.live_pair[0][0][0].pair
        original_reads=[]
        native_read=pair.read
        with patch.object(pair,'read',side_effect=lambda *a,**k:(original_reads.append(a),native_read(*a,**k))[1]):
            app.view.set('原图');app.zoom=.05;app.draw();wait_preview()
            assert not original_reads,'适窗原图不应再扫描全幅 FITS'
        app.fit()
        one=app.images['原图'].resize((1,1),0,(240,800,241,801))
        assert abs(one.getpixel((0,0))[0]-round(original[800,240,0]*255))<=1
        wait_preview()
        read_rows=pair._rows
        def slow_rows(*args):
            time.sleep(.035)
            return read_rows(*args)
        first_band=None;first_band_time=None
        with patch.object(pair,'_rows',side_effect=slow_rows):
            started=time.monotonic()
            app.mode_combo.set('仅 Siril')
            app.mode_combo.event_generate('<<ComboboxSelected>>')
            deadline=time.monotonic()+15
            while app.live_key!=app.preview_key():
                pump(.02)
                bands=app.live_partial_tiles.get('Siril',[])
                if bands and first_band is None:
                    first_band=bands[0]
                    first_band_time=time.monotonic()-started
                    assert app.export_button.instate(['disabled'])
                assert time.monotonic()<deadline,app.status.get()
            full_time=time.monotonic()-started
        assert (first_band is not None and first_band_time<full_time-.05), \
            '原像素精确分段未先于整幅出现'
        exact_tile,_,exact_top=app.live_tiles['Siril'][:3]
        band_image,_,band_top=first_band
        begin=band_top-exact_top
        np.testing.assert_array_equal(np.asarray(band_image),
                                      np.asarray(exact_tile)[begin:begin+band_image.height])
        assert app.view.get()=='Siril'
        app.draw()
        coords=app.scale.coords()
        app.scale.event_generate('<ButtonPress-1>',x=int(coords[0]),y=int(coords[1]))
        app.scale.event_generate('<B1-Motion>',x=app.scale.winfo_width()*3//4,y=int(coords[1]),state=0x100)
        app.scale.event_generate('<ButtonRelease-1>',x=app.scale.winfo_width()*3//4,y=int(coords[1]))
        pump(.3)
        assert app.amount.get()>55
        # Rapid strength changes supersede work already queued or running.
        for fraction in (.92,.95,.92):
            app.scale.event_generate('<ButtonPress-1>',x=int(coords[0]),y=int(coords[1]))
            app.scale.event_generate('<B1-Motion>',x=round(app.scale.winfo_width()*fraction),y=int(coords[1]),state=0x100)
            app.scale.event_generate('<ButtonRelease-1>',x=round(app.scale.winfo_width()*fraction),y=int(coords[1]))
            pump(.02)
        wait_preview()
        assert app.live_key==app.preview_key() and app.export_button.instate(['!disabled'])
        with patch('app.filedialog.asksaveasfilename',return_value=str(root/'中文导出.tif')):
            click(app.export_button)
            wait_idle()
        assert app.export_directory is not None,(app.status.get(),getattr(app,'error_details',''))
        target=app.export_directory/'中文导出.tif'
        assert target.is_file(),app.status.get()
        actual=tifffile.imread(target)
        expected=np.rint(reduce_siril_preview(original,background,app.amount.get()/100)*65535).astype(np.uint16)
        np.testing.assert_allclose(actual,expected,atol=1)
        assert actual.shape==(h,w,3) and actual.dtype==np.uint16
        compare_preview_to_saved(actual)
        app.set_zoom(1);compare_preview_to_saved(actual)
        # Pan and wheel through actual Tk coordinates. Fallback drawing must
        # use cached pixels only; native FITS ROI reads belong to the worker.
        pair=app.live_pair[0][0][0].pair
        ui_thread=threading.get_ident()
        ui_reads=[]
        native_read=pair.read
        def observed_read(*args,**kwargs):
            if threading.get_ident()==ui_thread:ui_reads.append(args)
            return native_read(*args,**kwargs)
        with patch.object(pair,'read',side_effect=observed_read):
            cx=app.canvas.winfo_width()//2;cy=app.canvas.winfo_height()//2
            app.canvas.event_generate('<ButtonPress-1>',x=cx,y=cy)
            app.canvas.event_generate('<B1-Motion>',x=cx,y=cy+24,state=0x100)
            app.canvas.event_generate('<ButtonRelease-1>',x=cx,y=cy+24)
            assert not ui_reads,('pan read FITS on Tk thread',ui_reads)
            assert app.live_key!=app.preview_key() and app.export_button.instate(['disabled'])
            assert app._reproject_live_tile('Siril',app.preview_key(),app.canvas.winfo_width(),
                                            app.canvas.winfo_height()-30) is not None
            pan_geometry=(app.zoom,app.center,app.canvas.winfo_width(),app.canvas.winfo_height())
            wait_preview()
            assert (app.zoom,app.center,app.canvas.winfo_width(),app.canvas.winfo_height())==pan_geometry
            app.canvas.event_generate('<MouseWheel>',x=cx,y=cy,delta=120)
            assert not ui_reads,('wheel read FITS on Tk thread',ui_reads)
            wheel_geometry=(app.zoom,app.center,app.canvas.winfo_width(),app.canvas.winfo_height())
            wait_preview()
            assert (app.zoom,app.center,app.canvas.winfo_width(),app.canvas.winfo_height())==wheel_geometry
            assert app.live_key==app.preview_key() and app.export_button.instate(['!disabled'])
            assert not ui_reads,('delayed UI read FITS',ui_reads)
        compare_preview_to_saved(actual)
        app.fit();compare_preview_to_saved(actual)
        # A top-view selection also selects the matching export algorithm.
        app_module=sys.modules[app.__class__.__module__]
        with patch.object(app_module,'render_strong_components',wraps=app_module.render_strong_components) as rebuilds:
            app.view_combo.set('强去星')
            app.view_combo.event_generate('<<ComboboxSelected>>')
            pump(.1)
            assert app.mode.get()=='强去星' and app.mode_hint.winfo_manager()
            wait_preview()
            assert rebuilds.call_count==0,'回到已缓存视口不应重扫原像素'
        assert app.live_component_cache, '强去星视口缓存未建立'
        assert app.live_key==app.preview_key() and app.export_button.instate(['!disabled'])
        with patch('app.filedialog.asksaveasfilename',return_value=str(root/'强去星中文导出.tif')):
            click(app.export_button)
            wait_idle()
        strong_path=app.export_directory/'强去星中文导出.tif'
        assert strong_path.is_file(),app.status.get()
        strong=tifffile.imread(strong_path)
        expected_strong=np.rint(reduce_strong_preview(original,background,app.amount.get()/100)*65535).astype(np.uint16)
        np.testing.assert_allclose(strong,expected_strong,atol=1)
        with open(app.export_directory/'comparison.json',encoding='utf-8') as handle:
            metadata=json.load(handle)
        assert metadata['method']=='strong-positive-star-attenuation'
        assert metadata['files']==['强去星中文导出.tif']
        compare_preview_to_saved(strong,'强去星')
        app.set_zoom(1);compare_preview_to_saved(strong,'强去星')
        # Switching on the right changes the actual view and export selection.
        app.mode_combo.set('仅 Siril')
        app.mode_combo.event_generate('<<ComboboxSelected>>')
        pump(.1)
        assert app.view.get()=='Siril' and not app.mode_hint.winfo_manager()
        app.view_combo.set('强去星')
        app.view_combo.event_generate('<<ComboboxSelected>>')
        pump(.02)
        previous=app.amount.get()
        app.amount.set(previous-3);app.amount_changed();pump(.02)
        app.amount.set(previous);app.amount_changed();pump(.02)
        wait_preview()
        assert app.export_button.instate(['!disabled']),('cached precise frame left export disabled',app.preview_key())
        # A real scale drag back to an already exact frame must also cancel an
        # intervening request's pending timer and stale status/progress events.
        def drag_strength(x):
            start_x,start_y=app.scale.coords();y=int(start_y)
            app.scale.event_generate('<ButtonPress-1>',x=int(start_x),y=y)
            app.scale.event_generate('<B1-Motion>',x=x,y=y,state=0x100)
            app.scale.event_generate('<ButtonRelease-1>',x=x,y=y)
            pump(.015)
        drag_strength(round(app.scale.winfo_width()*.95));wait_preview()
        exact_key=app.preview_key()
        exact_x=int(app.scale.coords()[0])
        drag_strength(round(app.scale.winfo_width()*.88))
        drag_strength(exact_x)
        assert app.preview_key()==exact_key
        pump(.25)  # Longer than the 60 ms request debounce and 100 ms event poll.
        assert app.live_key==exact_key and app.export_button.instate(['!disabled'])
        assert f'{app.amount.get():.0f}%' in app.status.get() and '· 0%' not in app.status.get(),app.status.get()
        assert any('全幅原图占位' in value and '%' in value for value in statuses)
        assert any('导出 Siril 方案' in value and '%' in value for value in statuses)
        assert input_hashes==(hashlib.sha256(stars.read_bytes()).hexdigest(),hashlib.sha256(starless.read_bytes()).hexdigest())
        single=root/'单张原图.tif'
        tifffile.imwrite(single,np.rint(original*65535).astype(np.uint16),photometric='rgb')
        single_hash=hashlib.sha256(single.read_bytes()).hexdigest()
        # App may be imported as `app` or defined in the executable's
        # `__main__`; patch the actual class module in both launch modes.
        with patch.object(sys.modules[app.__class__.__module__],'STREAM_DISPLAY_PIXELS',0):
            with patch('app.filedialog.askopenfilename',return_value=str(single)):
                click(app.open_button)
                wait_idle()
        assert app.images['原图'].size==(w,h) and not app.live_pair
        assert app.images['原图'].resize((1,1),0,(240,800,241,801)).getpixel((0,0))[0]>200
        click(app.actual_button)
        app.center=(w/2,800.5);app.draw();pump(.08)
        if app.single_exact_key!=app._single_view_key():
            assert '抽样占位' in app.canvas.itemcget(app.canvas_title_ids['原图'],'text')
        # Large standalone TIFFs now show a sampled placeholder before the
        # native-pixel worker settles. The 60 ms debounce plus event poll can
        # outlast this immediate pump, especially inside the packaged EXE.
        deadline=time.monotonic()+35
        while app.single_exact_key!=app._single_view_key():
            pump(.05)
            assert time.monotonic()<deadline,app.status.get()
        assert '原像素精确视口' in app.canvas.itemcget(app.canvas_title_ids['原图'],'text')
        ph=max(1,app.canvas.winfo_height()-30)
        fractional_top=app.center[1]-ph/2
        assert fractional_top!=int(fractional_top)
        first_row=max(0,int(np.floor(fractional_top)))
        local_row=800-first_row
        displayed=app.tk.call(str(app.handles[0]),'get',240,local_row)
        direct=tifffile.imread(single,key=0)[800,240]
        expected_display=tuple(np.rint(direct.astype(np.float32)/65535*255).astype(np.uint8))
        assert tuple(displayed)==expected_display,(displayed,expected_display)
        assert hashlib.sha256(single.read_bytes()).hexdigest()==single_hash
        assert not any(thread.name.startswith(('star-preview-fits-reader', 'star-preview-second-fits')) and thread.is_alive()
                       for thread in threading.enumerate()),'预览读线程仍在运行'
        app.destroy()
    return {'real_tk_pair_import':'passed','lazy_readonly_fits_pair':'passed',
            'pyramid_and_1to1':'passed','real_tk_slider':'passed',
            'tk_pan_wheel_zero_native_read_and_precise_roi':'passed',
            'progressive_exact_band_before_whole':'passed',
            'named_tiled_16bit_export':'passed','input_read_only':'passed',
            'single_tiff_streamed_open':'passed','visible_stage_progress':'passed',
            'rapid_strength_cancellation':'passed','preview_matches_saved_fit_and_1to1':'passed',
            'strong_mode_view_export_sync':'passed','strong_mode_full_16bit_export':'passed',
            'rapid_mode_strength_export_recovers':'passed',
            'bounded_pipeline_reader_cleanup':'passed',
            'reopened_1to1_fractional_viewport_uses_native_pixels':'passed'}


if __name__=='__main__':
    from app import App
    import tkinter as tk
    application=App()
    try:print(json.dumps(run(application),ensure_ascii=False))
    finally:
        try:application.destroy()
        except tk.TclError:pass
