"""Cut every column of a DES Y6 public HDF5 catalogue down to a sky box, by HTTP range reads.

The release files are read from the OSN mirror; each dataset is read whole (contiguous,
uncompressed) and filtered on ra/dec, so nothing but the region is written.

  python extract_region.py metadetect OUTDIR RA0 RA1 DEC0 DEC1
  python extract_region.py metadetect_notomo OUTDIR RA0 RA1 DEC0 DEC1
  python extract_region.py piff       OUTDIR RA0 RA1 DEC0 DEC1
"""
import concurrent.futures as cf
import json
import os
import sys
import time

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests

sys.path.insert(0, "/project/6001537/cmurray/external/des_y6/scripts")
from httpfile import HTTPFile  # noqa: E402

BASE = "https://ncsa1.osn.mghpcc.org/phy240006-bucket01/despublic/y6a2_files/"
URLS = {
    "metadetect": BASE + "y6_psf/final_version/metadetect_2024-11-07.hdf5",
    # every object passing DES's cuts, with or without a tomographic bin: the reference for counts
    "metadetect_notomo": BASE + "y6_psf/final_version/metadetect_notomo2024-11-07.hdf5",
    "piff": BASE + "y6_psf/piff_y6a2_v3_public_final.h5",
}
S = requests.Session()
POOL = cf.ThreadPoolExecutor(8)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get_range(url, a, b, tries=30):
    for k in range(tries):
        try:
            r = S.get(url, headers={"Range": f"bytes={a}-{b - 1}"}, timeout=(20, 120))
            if r.status_code == 206 and len(r.content) == b - a:
                return r.content
            err = f"{r.status_code} {len(r.content)}"
        except Exception as e:
            err = repr(e)
        log("retry", k, a, b, err)
        time.sleep(min(60, 2 ** k))
    raise IOError(f"range {a}-{b} failed")


def read_ds(url, ds):
    off, nbytes = ds.id.get_offset(), ds.id.get_storage_size()
    if off is None or ds.chunks is not None or ds.compression is not None:
        return ds[:]
    step = 64 << 20
    parts = [(off + s, off + min(nbytes, s + step)) for s in range(0, nbytes, step)]
    buf = b"".join(POOL.map(lambda p: get_range(url, *p), parts))
    return np.frombuffer(buf, dtype=ds.dtype, count=ds.shape[0])


def leaf_groups(g, prefix=""):
    """Yield (path, group) for every group whose members are all datasets."""
    subs = [k for k in g if isinstance(g[k], h5py.Group)]
    if not subs:
        yield prefix.strip("/"), g
    for k in subs:
        yield from leaf_groups(g[k], f"{prefix}/{k}")


def main():
    which, out = sys.argv[1], sys.argv[2]
    ra0, ra1, dec0, dec1 = map(float, sys.argv[3:7])
    url = URLS[which]
    os.makedirs(out, exist_ok=True)
    f = h5py.File(HTTPFile(url, block=256 * 1024), "r")
    summary = {"url": url, "box": [ra0, ra1, dec0, dec1], "groups": {}}
    t0 = time.time()
    for path, g in leaf_groups(f):
        names = [k for k in g if isinstance(g[k], h5py.Dataset) and g[k].ndim == 1]
        racol = "ra" if "ra" in names else "RA"
        deccol = "dec" if "dec" in names else "DEC"
        ra = read_ds(url, g[racol]).astype(float)
        dec = read_ds(url, g[deccol]).astype(float)
        sel = (ra >= ra0) & (ra < ra1) & (dec >= dec0) & (dec < dec1)
        n = int(sel.sum())
        arrs = {racol: ra[sel], deccol: dec[sel]}
        del ra, dec
        for c in names:
            if c in arrs:
                continue
            a = read_ds(url, g[c])
            if a.shape[0] != sel.shape[0]:
                continue
            a = a[sel]
            arrs[c] = a.astype(str) if a.dtype.kind == "S" else a.astype(a.dtype.newbyteorder("="))
        fn = os.path.join(out, f"{which}_{path.replace('/', '_')}.parquet")
        pq.write_table(pa.table(arrs), fn, compression="zstd")
        summary["groups"][path] = {"rows_total": int(sel.size), "rows_box": n, "columns": len(arrs)}
        log(path, n, "of", sel.size, f"{time.time() - t0:.0f}s")
    json.dump(summary, open(os.path.join(out, f"{which}_summary.json"), "w"), indent=1)
    log("done", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
