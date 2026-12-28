"""MeteorStudio's unified Qt workbench."""

import os
import sys


if sys.platform == "win32" and os.path.isdir(os.path.join(sys.prefix, "conda-meta")):
    # Conda's versioned ICU exports can shadow the system ICU expected by Qt.
    # Resolve the system copies before importing Qt or Conda's image libraries.
    import ctypes

    for _library in ("icuuc.dll", "icuin.dll"):
        try:
            ctypes.WinDLL(_library, winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
        except OSError:
            break
