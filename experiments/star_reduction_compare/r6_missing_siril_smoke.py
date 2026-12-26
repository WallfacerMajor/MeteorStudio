"""Real Tk export route check with deliberately absent external Siril settings."""
import hashlib
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from astropy.io import fits

import app as app_module
from engine import reduce_siril_preview
from r2_fast_smoke import click, pump, wait


def main():
    window=app_module.App()
    try:
        window.geometry('1200x820+0+0');pump(window,.25)
        with tempfile.TemporaryDirectory(prefix='star-r6-pair-',ignore_cleanup_errors=True) as folder:
            root=Path(folder);inputs=root/'inputs';outputs=root/'results'
            inputs.mkdir();outputs.mkdir()
            h,w=256,384
            yy,xx=np.mgrid[:h,:w]
            background=np.full((h,w,3),.12,np.float32)
            original=background+(.8*np.exp(-((xx-180)**2+(yy-100)**2)/40))[...,None]
            original=np.broadcast_to(original,background.shape).copy()
            stars=inputs/'stars.fit';starless=inputs/'starless.fit'
            fits.writeto(stars,np.flipud(original-background).transpose(2,0,1))
            fits.writeto(starless,np.flipud(background).transpose(2,0,1))
            stamps=(hashlib.sha256(stars.read_bytes()).digest(),hashlib.sha256(starless.read_bytes()).digest())
            window.mode_combo.set('仅 Siril');window.mode_combo.event_generate('<<ComboboxSelected>>')
            click(window,window.empty_pair_button)
            with patch('app.filedialog.askopenfilename',side_effect=[str(starless),str(stars)]):
                click(window,window.pair_pick_buttons['starless'])
                click(window,window.pair_pick_buttons['stars'])
            with patch('engine.STREAM_PAIR_PIXELS',0):
                click(window,window.pair_import_button)
                wait(window,lambda:not window.running)
                wait(window,lambda:window.live_key==window.preview_key())
                assert window.live_pair[0][0][0].pair is not None
                missing_cli=str(root/'missing-siril-cli.exe')
                missing_config=str(root/'missing-config.ini')
                window.siril.set(missing_cli);window.config.set(missing_config)
                amount=window.amount.get()/100
                expected=np.rint(reduce_siril_preview(original,background,amount)*65535).astype(np.uint16)
                results={}
                for mode in ('仅 Siril','同时计算'):
                    window.mode_combo.set(mode);window.mode_combo.event_generate('<<ComboboxSelected>>')
                    wait(window,lambda:window.live_key==window.preview_key())
                    output=outputs/f'paired-{mode}.tif'
                    with (patch.object(window,'settings',side_effect=AssertionError('native route opened Siril settings')),
                          patch('app.filedialog.asksaveasfilename',return_value=str(output))):
                        click(window,window.export_button)
                        wait(window,lambda:not window.running)
                    destination=window.export_directory
                    assert destination is not None and destination.parent==outputs,window.status.get()
                    metadata=json.loads((destination/'comparison.json').read_text(encoding='utf-8'))
                    assert metadata['siril_backend']=='逐块等价公式',metadata
                    name=output.stem+('-Siril' if mode=='同时计算' else '')+output.suffix
                    target=destination/name
                    assert target.is_file(),(target,window.status.get())
                    with tifffile.TiffFile(target) as image:
                        assert image.pages[0].bitspersample==16
                        actual=image.asarray()
                    np.testing.assert_allclose(actual,expected,atol=1)
                    if mode=='同时计算':
                        assert (destination/(output.stem+'-本地'+output.suffix)).is_file()
                    results[mode]={'backend':metadata['siril_backend'],'dtype':str(actual.dtype),
                                   'max_delta':int(np.max(np.abs(actual.astype(np.int32)-expected.astype(np.int32))))}

                # An in-memory pair has no native-tiled signal. The same real
                # button must still require the external CLI/config.
                plain_session=root/'plain-session';plain_session.mkdir()
                window.live_pair=([(original,background)],None)
                window.session=plain_session
                window.mode_combo.set('仅 Siril');window.mode_combo.event_generate('<<ComboboxSelected>>')
                window.live_key=window.preview_key()
                window.export_button.configure(state='normal')
                previous=window.export_directory
                with (patch.object(window,'settings') as settings_dialog,
                      patch('app.filedialog.asksaveasfilename',side_effect=AssertionError('external route reached file picker'))):
                    click(window,window.export_button)
                settings_dialog.assert_called_once()
                assert '设置 Siril' in window.status.get(),window.status.get()
                assert window.export_directory==previous
                assert not any(plain_session.iterdir())
                assert window.siril.get()==missing_cli and window.config.get()==missing_config
                assert stamps==(hashlib.sha256(stars.read_bytes()).digest(),
                                hashlib.sha256(starless.read_bytes()).digest())
                print({'lazy_exports':results,'external_required_for_plain_pair':True,
                       'settings_unchanged':True,'source_read_only':True})
    finally:
        window.destroy()


if __name__=='__main__':main()
