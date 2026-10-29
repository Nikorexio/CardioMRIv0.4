"""Process memory without extra packages.

``peak_rss_mb`` is the peak resident set of this process: on Windows the
``PeakWorkingSetSize`` of ``GetProcessMemoryInfo`` (the counter psutil reports
as ``peak_wset``), elsewhere ``ru_maxrss``.  ``current_rss_mb`` is the current
working set.  ``None`` when the counter cannot be read.
"""
from __future__ import annotations

import ctypes
import sys


class _Counters(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def _windows_counters() -> _Counters | None:
    counters = _Counters()
    counters.cb = ctypes.sizeof(_Counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    # the pseudo-handle is (HANDLE)-1: it must be passed as a pointer-sized value
    get_info = kernel32.K32GetProcessMemoryInfo
    get_info.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Counters), ctypes.c_ulong]
    get_info.restype = ctypes.c_int
    if not get_info(kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        return None
    return counters


def peak_rss_mb() -> float | None:
    try:
        if sys.platform == "win32":
            counters = _windows_counters()
            return None if counters is None else counters.PeakWorkingSetSize / 1024 ** 2
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KiB on Linux
    except Exception:  # pragma: no cover - platform specific
        return None


def current_rss_mb() -> float | None:
    try:
        if sys.platform == "win32":
            counters = _windows_counters()
            return None if counters is None else counters.WorkingSetSize / 1024 ** 2
        return None
    except Exception:  # pragma: no cover
        return None
