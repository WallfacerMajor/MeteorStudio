"""Real Tk pair import and Siril export using isolated FITS inputs."""
import hashlib
import json
from pathlib import Path
import tempfile
import time
from unittest.mock import patch

import numpy as np
import tifffile
from astropy.io import fits

from engine import Comparison, read_rgb, reduce_siril_preview


def run(app):
    def pump(seconds=.08):
        end=time.monotonic()+seconds
        while time.monotonic()<end:
            app.update()
            time.sleep(.01)

    def click(widget):
        window=widget.winfo_toplevel()
        window.attributes('-topmost',True)
        window.lift();window.focus_force();pump(.05)
        x,y=widget.winfo_width()//2,widget.winfo_height()//2
        assert widget.winfo_ismapped() and x>0 and y>0
        assert app.winfo_containing(widget.winfo_rootx()+x,widget.winfo_rooty()+y)==widget
        widget.event_generate('<ButtonPress-1>',x=x,y=y)
        widget.event_generate('<ButtonRelease-1>',x=x,y=y)
        pump(.05)

    def wait_idle():
        deadline=time.monotonic()+40
        while app.running:
            pump(.05)
            assert time.monotonic()<deadline,app.status.get()

    app.geometry('1100x760+0+0');pump(.25)
    with tempfile.TemporaryDirectory(prefix='star-pair-ui-') as folder:
        root=Path(folder)
        height,width=112,160
        yy,xx=np.mgrid[:height,:width]
        background=np.full((height,width,3),.16,np.float32)
        background[:7]=.27
        background[-9:]=.08
        original=background.copy()
        radius=(xx-75)**2+(yy-53)**2
        original+=np.exp(-radius/72)[...,None]*np.array([.54,.59,.63],np.float32)
        original[10:15,10:30]-=.015
        stars_path,starless_path=root/'stars.fit',root/'starless.fit'
        fits.writeto(stars_path,np.flipud(original-background).transpose(2,0,1))
        fits.writeto(starless_path,np.flipud(background).transpose(2,0,1))
        original_hashes=(hashlib.sha256(stars_path.read_bytes()).hexdigest(),
                         hashlib.sha256(starless_path.read_bytes()).hexdigest())
        assert app.empty_button.winfo_ismapped() and app.empty_pair_button.winfo_ismapped()
        assert app.empty_button.master is app.empty_pair_button.master
        assert app.empty_pair_button.cget('text')=='导入无星图和星点图'
        wrong=root/'wrong.fit'
        fits.writeto(wrong,np.zeros((3,height-1,width),np.float32))
        click(app.empty_pair_button)
        assert app.pair_dialog.title()=='导入无星图和星点图'
        assert app.pair_import_button.instate(['disabled'])
        with patch('app.filedialog.askopenfilename',side_effect=[str(wrong),str(stars_path)]) as picker:
            click(app.pair_pick_buttons['starless'])
            assert app.pair_paths['starless'].get()==str(wrong)
            assert app.pair_import_button.instate(['disabled'])
            click(app.pair_pick_buttons['stars'])
            assert app.pair_import_button.instate(['!disabled'])
            assert '无星图' in picker.call_args_list[0].kwargs['title']
            assert '星点图' in picker.call_args_list[1].kwargs['title']
        click(app.pair_import_button)
        wait_idle()
        assert app.live_pair is None and not app.images
        assert '尺寸' in app.status.get()
        click(app.empty_pair_button)
        with patch('app.filedialog.askopenfilename',side_effect=[str(starless_path),str(stars_path)]) as picker:
            click(app.pair_pick_buttons['starless'])
            click(app.pair_pick_buttons['stars'])
            assert picker.call_count==2
        assert Path(app.pair_paths['starless'].get()).name=='starless.fit'
        assert Path(app.pair_paths['stars'].get()).name=='stars.fit'
        app.pair_paths['stars'].set(str(starless_path))
        click(app.pair_import_button)
        assert app.pair_error.get() and app.pair_dialog.winfo_exists() and not app.running
        app.pair_paths['stars'].set(str(stars_path))
        click(app.pair_import_button)
        wait_idle()
        assert app.starless_source==starless_path and app.source==stars_path
        assert app.filename.cget('text')==f'无星图 {starless_path.name} · 星点图 {stars_path.name}'
        assert app.live_pair is not None and app.export_button.instate(['!disabled'])
        assert app.run_button.instate(['disabled'])
        assert not (app.session/'separate.ssf').exists()
        np.testing.assert_allclose(app.live_pair[0][0][0],original,atol=2e-7)
        deadline=time.monotonic()+8
        while app.live_key!=app.preview_key():
            pump(.05)
            assert time.monotonic()<deadline,app.status.get()
        app.amount.set(68);app.amount_changed();pump(.15)
        with patch('app.filedialog.asksaveasfilename',return_value=str(root/'双星云.tif')):
            click(app.export_button)
            wait_idle()
        assert app.export_directory and (app.export_directory/'双星云.tif').is_file()
        assert (app.session/'pair-import.ssf').exists()
        assert not (app.session/'separate.ssf').exists()
        exported=read_rgb(app.export_directory/'双星云.tif')[0]
        expected=reduce_siril_preview(original,background,.68)
        np.testing.assert_allclose(exported,expected,atol=4/65535)
        assert tifffile.imread(app.export_directory/'双星云.tif').dtype==np.uint16
        metadata=json.loads((app.session/'input.json').read_text(encoding='utf-8'))
        assert metadata['source_mode']=='siril-star-mask'
        assert metadata['starless_source']==str(starless_path)
        assert original_hashes==(hashlib.sha256(stars_path.read_bytes()).hexdigest(),
                                 hashlib.sha256(starless_path.read_bytes()).hexdigest())
        app.mode.set('仅本地方案');app.algorithm_changed()
        app.siril.set(str(root/'missing-siril.exe'))
        app.config.set(str(root/'missing-config.ini'))
        with patch.object(Comparison,'run_siril',side_effect=AssertionError('local export launched Siril')):
            with patch('app.filedialog.asksaveasfilename',return_value=str(root/'本地缩星.tif')):
                click(app.export_button)
                wait_idle()
        assert (app.export_directory/'本地缩星.tif').is_file()
        assert not (app.export_directory/'siril-result.tif').exists()
        session=app.session
        app.load_session(session)
        deadline=time.monotonic()+8
        while app.live_pair is None or app.live_key!=app.preview_key():
            pump(.05)
            assert time.monotonic()<deadline
        assert app.starless_source==starless_path
        photo=root/'single.tif'
        tifffile.imwrite(photo,np.rint(original*65535).astype(np.uint16),photometric='rgb')
        with patch('app.filedialog.askopenfilename',return_value=str(photo)):
            click(app.open_button)
            wait_idle()
        assert app.source==photo and app.starless_source is None
        assert app.run_button.instate(['!disabled']) and app.export_button.instate(['disabled'])
    return {'siril_fits_pair_import':'passed','no_starnet':'passed',
            'real_tk_pair_selection':'passed','live_preview':'passed',
            '16bit_siril_export':'passed','local_export_without_siril':'passed',
            'input_read_only':'passed',
            'invalid_pair_preserves_workspace':'passed',
            'pair_session_restore':'passed','single_photo_switch':'passed'}


if __name__=='__main__':
    from app import App
    application=App()
    try:print(json.dumps(run(application),ensure_ascii=False))
    finally:application.destroy()
