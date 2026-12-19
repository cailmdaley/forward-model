#!/usr/bin/env python3
"""Curiosity Delta Burst 23 (Stage 1): Fetch Euclid DR1 Wide North MER+Morphology
VIS orientations (position_angle, ellipticity, sersic_angle, axis_ratio, sersic_index)
overlapping DESI DR1 NGC (RA in [120, 270], Dec in [0, 80], I_E < 21.5).

STRICT COMPLIANCE:
- Euclid DR1 Wide ONLY (`catalogue.mer_catalogue_wide_survey` + `catalogue.mer_morphology_wide_survey`).
- ZERO Euclid Q1, ZERO real UNIONS shear catalogues.
- Cleans up ESA SAS server-side jobs immediately after download.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from astropy.io import fits
from astroquery.esa.euclid import EuclidClass
import numpy as np
import pandas as pd

CRED_FILE = os.environ.get("EUCLID_SAS_CREDENTIALS", "/home/cmurray/.euclid_sas_credentials")
OUT_DIR = Path("/project/6001537/cmurray/holiday_watershed/delta/burst23_dr1_chunks")

# 5 balanced chunks covering all of Euclid DR1 Wide North overlapping DESI DR1 NGC (~1.46M rows at I_E < 21.5)
CHUNKS = [
    ("dr1_north_c0", 120.0, 155.0, 60.0, 80.0),
    ("dr1_north_c1", 155.0, 188.0, 60.0, 80.0),
    ("dr1_north_c2", 188.0, 215.0, 40.0, 80.0),
    ("dr1_north_c3", 215.0, 270.0, 40.0, 80.0),
    ("dr1_north_c4", 120.0, 260.0, 0.0, 60.0),
]

SELECT_COLS = """
    m.object_id,
    m.right_ascension,
    m.declination,
    m.tile_index,
    m.ellipticity,
    m.position_angle,
    m.position_angle_err,
    m.semimajor_axis,
    m.fwhm,
    m.kron_radius,
    m.point_like_prob,
    m.det_quality_flag,
    m.deblended_flag,
    m.blended_prob,
    m.flux_vis_2fwhm_aper,
    m.flux_h_2fwhm_aper,
    m.flux_y_2fwhm_aper,
    m.flux_j_2fwhm_aper,
    mo.sersic_angle,
    mo.sersic_angle_err,
    mo.sersic_sersic_vis_axis_ratio,
    mo.sersic_sersic_vis_index,
    mo.sersic_sersic_vis_radius,
    mo.sersic_visnir_flags
"""


def fits_to_df(fits_path: Path) -> pd.DataFrame:
    with fits.open(fits_path, memmap=False) as hdul:
        data = hdul[1].data
        out: dict[str, np.ndarray] = {}
        for col in data.names:
            arr = np.asarray(data[col])
            if arr.dtype.byteorder in (">", "!"):
                arr = arr.byteswap().view(arr.dtype.newbyteorder("="))
            lc = col.lower()
            if lc in ("right_ascension", "declination", "object_id", "tile_index"):
                out[lc] = arr
            elif arr.dtype == np.float64:
                out[lc] = arr.astype(np.float32)
            else:
                out[lc] = arr
    return pd.DataFrame(out)


def fetch_chunk(idx: int) -> None:
    name, ra0, ra1, dec0, dec1 = CHUNKS[idx]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_pq = OUT_DIR / f"{name}.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 10_000:
        n = len(pd.read_parquet(out_pq, columns=["object_id"]))
        print(f"[{name}] already cached: {n:,} rows -> {out_pq}", flush=True)
        return

    client = EuclidClass(environment="IDR")
    client.login(credentials_file=CRED_FILE)
    print(f"[{name}] logged in; querying RA[{ra0},{ra1}) Dec[{dec0},{dec1})", flush=True)

    adql = (
        f"SELECT {SELECT_COLS} "
        f"FROM catalogue.mer_catalogue_wide_survey AS m "
        f"JOIN catalogue.mer_morphology_wide_survey AS mo ON m.object_id = mo.object_id "
        f"WHERE m.right_ascension >= {ra0} AND m.right_ascension < {ra1} "
        f"AND m.declination >= {dec0} AND m.declination < {dec1} "
        f"AND m.vis_det = 1 AND m.spurious_flag = 0 "
        f"AND m.point_like_prob < 0.2 AND m.flux_vis_2fwhm_aper > 9.12"
    )
    tmp_dir = Path(os.environ.get("SLURM_TMPDIR", "/tmp"))
    tmp_fits = tmp_dir / f"{name}_{os.getpid()}.tmp.fits"
    for attempt in range(4):
        try:
            t0 = time.time()
            if tmp_fits.exists():
                tmp_fits.unlink()
            job = client.launch_job_async(
                adql, output_format="fits", dump_to_file=True, output_file=str(tmp_fits)
            )
            try:
                client.remove_jobs([job.jobid])
            except Exception as exc:
                print(f"[{name}] warn remove_jobs: {exc}", flush=True)
            df = fits_to_df(tmp_fits)
            df.to_parquet(out_pq, index=False)
            tmp_fits.unlink(missing_ok=True)
            print(
                f"[{name}] saved {len(df):,} rows ({out_pq.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s",
                flush=True,
            )
            return
        except Exception as exc:
            print(f"[{name}] attempt {attempt + 1} failed: {exc}", flush=True)
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Failed to fetch chunk {name}")


if __name__ == "__main__":
    idx = int(sys.argv[1])
    fetch_chunk(idx)
