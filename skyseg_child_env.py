"""Limit OpenBLAS reservations in the dedicated Windows SkySeg process."""
from __future__ import annotations

import multiprocessing
import os
import sys


def configure_skyseg_child_openblas() -> bool:
    """Run before NumPy import; preserve an explicitly configured thread count."""
    if (sys.platform != "win32"
            or multiprocessing.current_process().name != "MeteorStudio-SkySeg"
            or "OPENBLAS_NUM_THREADS" in os.environ):
        return False
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    return True
