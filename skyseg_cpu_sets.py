"""Optional Windows CPU Set placement for long-lived SkySeg children.

Failure is deliberately silent: scheduling hints must never affect inference.
"""
from __future__ import annotations

import sys


def preferred_cpu_set_ids(worker_index: int, worker_count: int) -> list[int]:
    """Choose two distinct fast physical cores per child, respecting affinity."""
    if sys.platform != "win32":
        return []
    try:
        import ctypes
        import struct

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        get_sets = kernel.GetSystemCpuSetInformation
        get_sets.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                             ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_uint32]
        get_sets.restype = ctypes.c_int
        get_mask = kernel.GetProcessAffinityMask
        get_mask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t),
                             ctypes.POINTER(ctypes.c_size_t)]
        get_mask.restype = ctypes.c_int
        current = kernel.GetCurrentProcess()
        get_default = kernel.GetProcessDefaultCpuSets
        get_default.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                                ctypes.POINTER(ctypes.c_uint32)]
        get_default.restype = ctypes.c_int
        existing = ctypes.c_uint32()
        if not get_default(current, None, 0, ctypes.byref(existing)) or existing.value:
            return []
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        if not get_mask(current, ctypes.byref(process_mask), ctypes.byref(system_mask)):
            return []
        # Honour an existing application/user affinity restriction without
        # trying to second-guess why it was set.
        if process_mask.value != system_mask.value:
            return []
        required = ctypes.c_uint32()
        get_sets(None, 0, ctypes.byref(required), current, 0)
        if not required.value or required.value > 1024 * 1024:
            return []
        buffer = ctypes.create_string_buffer(required.value)
        if not get_sets(buffer, required.value, ctypes.byref(required), current, 0):
            return []
        records = []
        raw = buffer.raw
        pos = 0
        while pos + 20 <= required.value:
            size, kind = struct.unpack_from("<II", raw, pos)
            if size < 21 or pos + size > required.value:
                return []
            if kind == 0:
                cpu_id = struct.unpack_from("<I", raw, pos + 8)[0]
                group = struct.unpack_from("<H", raw, pos + 12)[0]
                logical, core = raw[pos + 14], raw[pos + 15]
                efficiency, flags = raw[pos + 18], raw[pos + 19]
                # Only group 0 maps to the GetProcessAffinityMask value.
                if (group == 0 and (process_mask.value & (1 << logical))
                        and not (flags & 0b1) and (not (flags & 0b10) or (flags & 0b100))):
                    records.append((cpu_id, core, efficiency))
            pos += size
        classes = {record[2] for record in records}
        if len(classes) < 2:
            return []
        fast = max(classes)
        cores = sorted({record[1] for record in records if record[2] == fast})
        if len(cores) < 2 * worker_count or not 0 <= worker_index < worker_count:
            return []
        selected = set(cores[worker_index * 2:worker_index * 2 + 2])
        return [cpu_id for cpu_id, core, cls in records
                if cls == fast and core in selected]
    except (AttributeError, OSError, ValueError, OverflowError):
        return []


def prefer_fast_cores(worker_index: int, worker_count: int) -> bool:
    """Apply a reversible process-local soft hint; never change priority."""
    ids = preferred_cpu_set_ids(worker_index, worker_count)
    if not ids:
        return False
    try:
        import ctypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        set_sets = kernel.SetProcessDefaultCpuSets
        set_sets.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32]
        set_sets.restype = ctypes.c_int
        values = (ctypes.c_uint32 * len(ids))(*ids)
        return bool(set_sets(kernel.GetCurrentProcess(), values, len(ids)))
    except (AttributeError, OSError, ValueError):
        return False
