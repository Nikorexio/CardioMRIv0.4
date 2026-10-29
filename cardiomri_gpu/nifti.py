"""Dependency-free NIfTI-1 reader.

The archived CPU run (``A_D_CPU_reproduction_20260903/scripts/final_fixedroi_cpu.py``)
parsed NIfTI headers by hand instead of depending on ``nibabel``.  We keep that
property -- the GPU pipeline must be runnable with nothing but torch/numpy --
but write it out readably and validate the header fields we rely on.
"""
from __future__ import annotations

import gzip
import struct
from pathlib import Path

import numpy as np

# NIfTI datatype code -> numpy dtype
_DTYPE = {
    2: np.uint8, 4: np.int16, 8: np.int32, 16: np.float32, 64: np.float64,
    256: np.int8, 512: np.uint16, 768: np.uint32, 1024: np.int64, 1280: np.uint64,
}

_HEADER_BYTES = 352


def read_nifti(path: str | Path) -> tuple[np.ndarray, tuple[float, ...]]:
    """Return ``(array, spacing)`` for a ``.nii`` / ``.nii.gz`` file.

    ``array`` keeps the on-disk (Fortran) axis order, so a short-axis stack has
    its slice axis last -- exactly what the CPU pipeline assumed.  ``spacing``
    is ``pixdim[1:ndim+1]`` in millimetres.
    """
    path = Path(path)
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as handle:
        header = handle.read(_HEADER_BYTES)
        if len(header) < _HEADER_BYTES:
            raise ValueError(f"{path}: truncated NIfTI header")
        sizeof_hdr_le = struct.unpack("<I", header[:4])[0]
        endian = "<" if sizeof_hdr_le == 348 else ">"
        if struct.unpack(endian + "I", header[:4])[0] != 348:
            raise ValueError(f"{path}: not a NIfTI-1 file (sizeof_hdr != 348)")
        dims = struct.unpack(endian + "8h", header[40:56])
        shape = tuple(int(d) for d in dims[1:dims[0] + 1])
        datatype = struct.unpack(endian + "h", header[70:72])[0]
        if datatype not in _DTYPE:
            raise ValueError(f"{path}: unsupported NIfTI datatype {datatype}")
        pixdim = struct.unpack(endian + "8f", header[76:108])
        vox_offset = int(struct.unpack(endian + "f", header[108:112])[0])
        scl_slope = struct.unpack(endian + "f", header[112:116])[0]
        scl_inter = struct.unpack(endian + "f", header[116:120])[0]
        handle.seek(vox_offset)
        raw = handle.read()

    count = int(np.prod(shape)) if shape else 0
    dtype = np.dtype(_DTYPE[datatype]).newbyteorder(endian)
    array = np.frombuffer(raw, dtype=dtype, count=count).reshape(shape, order="F")
    if scl_slope not in (0.0, 1.0) or scl_inter != 0.0:
        array = array.astype(np.float32) * (scl_slope if scl_slope else 1.0) + scl_inter
    spacing = tuple(float(p) for p in pixdim[1:len(shape) + 1])
    return np.ascontiguousarray(array), spacing
