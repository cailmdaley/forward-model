"""des-pizza-cutter, unchanged except that a Piff model may carry the image-header WCS.

pizza-cutter loads every Piff model through _load_piff_pixmappy, which requires the model's
WCS to be pixmappy, DES's astrometric solution stored in their Piff files. Ours are fitted on
the CP header TPV WCS (the config's wcs_type is image), and pizza-cutter's draw path already
handles a non-pixmappy WCS by drawing into an image with the header WCS's local Jacobian
(_se_image.py, get_psf_image). This replaces the loader with one that skips only the type check.
usage: same arguments as des-pizza-cutter
"""
import os
import runpy
import sys
from functools import lru_cache

from pizza_cutter.des_pizza_cutter import _se_image
from pizza_cutter.des_pizza_cutter._piff_tools import get_piff_psf  # noqa: F401  (as _se_image uses)


@lru_cache(maxsize=_se_image.BIG_IMAGE_CACHE_SIZE)
def _load_piff_header_wcs(piff_path, chipnum):
    psf = _se_image.get_piff_psf(os.path.expandvars(piff_path))
    return psf, psf.wcs[chipnum]


_se_image._load_piff_pixmappy = _load_piff_header_wcs
sys.argv[0] = "des-pizza-cutter"
runpy.run_path(os.path.join(os.path.dirname(sys.executable), "des-pizza-cutter"), run_name="__main__")
