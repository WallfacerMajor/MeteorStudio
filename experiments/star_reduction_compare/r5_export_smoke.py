"""Real Tk export regression with the bounded LazyFits read-ahead path enabled."""
import json
import sys
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import app as app_module
from streaming_smoke import run


def main():
    window=app_module.App()
    choices=[]
    low_memory='--low-memory' in sys.argv
    actual=app_module.write_reduced_tiff
    def recorded(*args,**kwargs):
        choices.append((args[4],kwargs.get('pipeline_reads',False)))
        return actual(*args,**kwargs)
    try:
        with ExitStack() as stack:
            stack.enter_context(patch.object(app_module,'EXPORT_PIPELINE_PIXELS',0))
            stack.enter_context(patch.object(app_module,'write_reduced_tiff',side_effect=recorded))
            if low_memory:
                stack.enter_context(patch.object(app_module.psutil,'virtual_memory',
                    return_value=SimpleNamespace(available=1024*1048576)))
            report=run(window)
        assert choices and all(enabled!=low_memory for _,enabled in choices),choices
        assert {'siril','strong'} <= {method for method,_ in choices},choices
        report['export_read_ahead_methods']=[method for method,_ in choices]
        report['low_memory_serial_fallback']=low_memory
        print(json.dumps(report,ensure_ascii=False))
    finally:
        try:window.destroy()
        except Exception:pass


if __name__=='__main__':main()
