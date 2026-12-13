"""Rekey Piff models fitted as chip 0 to their CCD number, which pizza-cutter draws them with.

Models fitted before run_piff_tile.py set input.chipnum (r and i of DES0226-0416) are otherwise
identical; this rewrites them in place and draws bit-identically. Idempotent.
usage: python rekey_piff_chipnum.py TILE BAND
"""
import sys

import piff
import yaml
import os
DATA = os.environ.get("IP_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))  # IP_DATA: the patch stream works in $SLURM_TMPDIR

tile, band = sys.argv[1:3]
info = yaml.safe_load(open(f"{DATA}/{tile}/info/{tile}_{band}_info.yaml"))
n = 0
for s in info["src_info"]:
    if not s.get("piff_path"):
        continue
    psf = piff.read(s["piff_path"])
    if list(psf.wcs) == [s["ccdnum"]]:
        continue
    assert list(psf.wcs) == [0], (s["piff_path"], list(psf.wcs))
    psf.wcs = {s["ccdnum"]: psf.wcs[0]}
    for st in psf.stars:
        st.data.properties["chipnum"] = s["ccdnum"]
    psf.write(s["piff_path"])
    n += 1
print(f"{tile} {band}: rekeyed {n} models")
