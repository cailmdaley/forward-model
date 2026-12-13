import numpy as np


def add_fields(arr, add_dtype):
    """Copy of structured array ``arr`` with zero-filled extra fields (esutil.numpy_util.add_fields)."""
    dt = np.dtype(arr.dtype.descr + [d for d in np.dtype(add_dtype).descr if d[0] not in arr.dtype.names])
    out = np.zeros(arr.shape, dtype=dt)
    for name in arr.dtype.names:
        out[name] = arr[name]
    return out
