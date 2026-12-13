import numpy as np

IMAGE_INFO_TYPES = ["image", "weight", "seg", "bmask", "bkg"]


def get_image_info_struct(nimage, path_len, image_id_len=None, wcs_len=None, ext_len=None, extra_dtype=None):
    """The MEDS image_info table layout (meds.util), zero-filled."""
    dt = []
    for ctype in IMAGE_INFO_TYPES:
        dt += [(f"{ctype}_path", f"U{path_len}"), (f"{ctype}_ext", f"U{ext_len}" if ext_len else "i2")]
    dt += [("image_id", f"U{image_id_len}" if image_id_len else "i8"), ("image_flags", "i8"),
           ("magzp", "f4"), ("scale", "f4"), ("position_offset", "f8")]
    if wcs_len is not None:
        dt += [("wcs", f"U{wcs_len}")]
    if extra_dtype is not None:
        dt += list(np.dtype(extra_dtype).descr)
    return np.zeros(nimage, dtype=dt)
