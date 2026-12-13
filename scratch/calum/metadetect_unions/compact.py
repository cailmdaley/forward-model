"""Shrink finished run_tile.py outputs in place, so 416 production tiles fit the scratch quota (~240 MB -> ~1/5).

Rows: kept if mfrac < 0.1 and at least one measurement has flags == 0, S/N > 8 and T/T_psf > 0.4 — a strict superset
of every selection in build_cat.CUTS (S/N > 10, T/T_psf > 0.5 or more), which are re-applied per type at load, so no analysis result changes.
Columns: the ones build_cat, compare and sim_m read, plus errors and covariances; the per-model flag breakdowns,
PSF-fit shapes, masks and band strings are dropped. Tables CELLS and EPOCHS are kept whole.
A compacted file carries COMPACT = T in its primary header and is skipped on later passes.

Usage: python compact.py RUNDIR [--watch N]   (with --watch, repeat every 120 s until N files are compacted)
"""
from __future__ import annotations

import argparse
import glob
import os
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

MODELS = ("gauss", "pgauss", "wmom")
PER_MODEL = ("flags", "s2n", "T", "T_err", "T_ratio", "band_flux", "band_flux_err", "g_1", "g_2",
             "g_cov_0", "g_cov_1", "g_cov_2", "g_cov_3")
COMMON = ("mfrac", "sx_row_noshear", "sx_col_noshear", "psfrec_T", "psfrec_g_1", "psfrec_g_2", "ra", "dec",
          "tile_x", "tile_y", "cell_i", "cell_j", "cell_ne", "cell_sigma")
KEEP = [f"{m}_{c}" for m in MODELS for c in PER_MODEL] + list(COMMON)


def compact(path: Path) -> tuple[int, int]:
    with fits.open(path, memmap=False) as h:
        if h[0].header.get("COMPACT"):
            return 0, 0
        out = [fits.PrimaryHDU(header=h[0].header)]
        out[0].header["COMPACT"] = True
        for hdu in h[1:]:
            d = hdu.data
            if hdu.name in ("CELLS", "EPOCHS") or d is None or len(d) == 0:
                out.append(hdu.copy())
                continue
            ok = d["mfrac"] < 0.1
            anym = np.zeros(len(d), bool)
            for m in MODELS:
                anym |= (d[f"{m}_flags"] == 0) & (d[f"{m}_s2n"] > 8) & (d[f"{m}_T_ratio"] > 0.4)
            ok &= anym
            cols = [c for c in hdu.columns if c.name in KEEP]
            sub = d[ok]
            new = fits.BinTableHDU.from_columns(
                fits.ColDefs([fits.Column(name=c.name, format=c.format, array=sub[c.name]) for c in cols]),
                name=hdu.name)
            out.append(new)
    before = path.stat().st_size
    tmp = path.with_suffix(".fits.ctmp")
    fits.HDUList(out).writeto(tmp, overwrite=True)
    os.replace(tmp, path)
    return before, path.stat().st_size


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rundir")
    ap.add_argument("--watch", type=int, default=0)
    args = ap.parse_args()
    done = set()
    while True:
        for f in sorted(glob.glob(str(Path(args.rundir) / "*_*.fits"))):
            p = Path(f)
            if p in done or time.time() - p.stat().st_mtime < 30:
                continue
            b, a = compact(p)
            done.add(p)
            if b:
                print(f"{p.name}: {b / 1e6:.0f} MB -> {a / 1e6:.0f} MB", flush=True)
        if len(done) >= args.watch:
            break
        time.sleep(120)
    print(f"{len(done)} files compact", flush=True)


if __name__ == "__main__":
    main()
