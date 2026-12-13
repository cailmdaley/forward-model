"""UNIONS (CFIS) exposure-level property maps from public CADC metadata, checked against UNIONS itself.

1. MegaCam focal plane: the camera built from one exposure's public FITS
   headers, placed at other exposures' pointings, against those exposures'
   own per-CCD WCS (a sample of 22 exposures over 2017-2024, both bands).
2. Air mass from the CAOM telescope elevation against the header `AIRMASS`.
3. Maps of exposure count, total exposure time and mean air mass (nside 1024,
   rendered at 16384, streamed by region), with areas against Gwyn et al.
   (2025, arXiv:2503.13783, Table 2) and the exposure-time statistics against
   their text.
4. Footprint against the 19,672-tile UNIONS DR6 five-band tile list.
5. Exposure time against the empirical depth of the UNIONS DR6 catalogue
   (199 deg^2 patch): the median GAaP flux error per nside-256 pixel.

Inputs (cached under /scratch/cdaley/narcissus-campaign/survey-maps/data/cadc):
`cfis_{r,u}_planes.csv` from `query_cfis_exposures`, `headers/<odometer>p.hdr`
from `https://www.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/<odometer>p.fits.fz?fhead=true`.

Run: sbatch --account=<account> --cpus-per-task=4 --mem=32G --time=01:00:00 \
       slurm/run.sh python scripts/validate_unions_exposures.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import fitsio
import hpgeom as hpg
import jax
import numpy as np

from narcissus import skymaps
from narcissus.surveys.unions_exposures import cfis_exposure_table, megacam_camera, read_cfis_exposures
from narcissus.surveys.unions_tiles import tile_centers

jax.config.update("jax_enable_x64", True)

CADC = Path("/scratch/cdaley/narcissus-campaign/survey-maps/data/cadc")
UNIONS = Path("/scratch/cdaley/unions-nz")
OUT = Path("/scratch/cdaley/narcissus-campaign/survey-maps/unions")
REFERENCE = "2074312"
NSIDE, NSIDE_RENDER = 1024, 16384


def pct(x, q=(1, 10, 50, 90, 99)):
    return [float(v) for v in np.percentile(x, q)]


def _headers(path):
    from astropy.io import fits

    blocks, cards = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith("END") and line[3:].strip() == "":
            blocks.append(fits.Header.fromstring("\n".join(cards), sep="\n"))
            cards = []
        else:
            cards.append(line)
    return blocks


def camera_check(camera, exposures):
    """Corner offsets between the reference camera and each sampled exposure's own WCS, arcsec."""
    from astropy.wcs import WCS

    by_id = {int(e): i for band in exposures for i, e in enumerate(exposures[band]["exp_id"])}
    band_of = {int(e): band for band in exposures for e in exposures[band]["exp_id"]}
    offsets, residuals, shifts, airmass, extras = [], [], [], [], []
    for path in sorted((CADC / "headers").glob("*p.hdr")):
        exp = int(path.name[:-5])
        if exp not in by_id:
            continue
        band = band_of[exp]
        i = by_id[exp]
        h = _headers(path)
        ra0, dec0 = exposures[band]["ra"][i], exposures[band]["dec"][i]
        model_ra, model_dec, _ = skymaps.project_camera(camera, np.array([ra0]), np.array([dec0]))
        dxy = []
        for k, hk in enumerate(h[1:]):
            (x0, x1), (y0, y1) = (tuple(int(v) for v in p.split(":")) for p in hk["DATASEC"].strip("[]").split(","))
            ra, dec = WCS(hk, naxis=2).all_pix2world(
                np.array([x0 - 0.5, x1 + 0.5, x1 + 0.5, x0 - 0.5]), np.array([y0 - 0.5, y0 - 0.5, y1 + 0.5, y1 + 0.5]), 1)
            dxy.append(np.stack([(model_ra[k] - ra) * np.cos(np.radians(dec)), model_dec[k] - dec], axis=-1) * 3600.0)
        dxy = np.concatenate(dxy)
        offsets.append(np.hypot(*dxy.T))
        # A rigid shift of the whole focal plane is a pointing offset; what remains is the camera model.
        shift = dxy.mean(axis=0)
        shifts.append(np.hypot(*shift))
        residuals.append(np.hypot(*(dxy - shift).T))
        p = h[0]
        airmass.append((float(p["AIRMASS"]), float(exposures[band]["airmass"][i])))
        extras.append({"exp": exp, "band": band, "mjd": float(p["MJD-OBS"]), "PHOT_C": float(p.get("PHOT_C", np.nan)),
                       "SPOZPMED": float(p.get("SPOZPMED", np.nan)), "DIMM_median": float(p.get("WDSEEMED", np.nan)),
                       "MASS_median": float(p.get("WMSEEMED", np.nan))})
    offsets = np.concatenate(offsets)
    residuals = np.concatenate(residuals)
    am = np.array(airmass)
    return {"n_exposures": len(extras), "corner_offset_arcsec": pct(offsets), "corner_offset_max_arcsec": float(offsets.max()),
            "pointing_shift_arcsec": pct(np.array(shifts)),
            "corner_offset_after_shift_arcsec": pct(residuals), "corner_offset_after_shift_max_arcsec": float(residuals.max()),
            "airmass_header_minus_caom": pct(am[:, 0] - am[:, 1]),
            "header_extras": extras,
            "fraction_with_dimm_seeing": float(np.mean([e["DIMM_median"] > 0 for e in extras])),
            "fraction_with_mass_seeing": float(np.mean([e["MASS_median"] > 0 for e in extras]))}


def band_maps(band, exposures, camera):
    table, ra, dec = cfis_exposure_table(exposures, camera, band=band)
    exptime = np.asarray(table["exptime"], dtype=float)
    airmass = np.asarray(table["airmass"], dtype=float)
    t0 = time.perf_counter()
    parts = []
    for cov in skymaps.ccd_coverage_by_region(ra, dec, nside=NSIDE, nside_render=NSIDE_RENDER, nside_region=8):
        parts.append({
            "pixels": cov.pixels,
            "fracarea": cov.fracarea.astype(np.float32),
            "nexp": np.asarray(skymaps.coverage_sum(cov, np.ones_like(exptime)), dtype=np.float32),
            "exptime": np.asarray(skymaps.coverage_sum(cov, exptime), dtype=np.float32),
            "airmass": np.asarray(skymaps.coverage_mean(cov, airmass), dtype=np.float32),
        })
    maps = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    seconds = time.perf_counter() - t0
    np.savez_compressed(OUT / f"cfis_{band}_nside{NSIDE}.npz", **maps)
    # A 4 x 2 deg window at nside 8192 to show the dither pattern and the chip gaps.
    centre = np.c_[ra.mean(axis=1), dec.mean(axis=1)]
    near = (np.abs(centre[:, 0] - 185.0) < 3.0) & (np.abs(centre[:, 1] - 40.0) < 2.0)
    zoom = skymaps.ccd_coverage(ra[near], dec[near], nside=8192, nside_render=65536)
    np.savez_compressed(OUT / f"cfis_{band}_zoom_nside8192.npz", pixels=zoom.pixels,
                        nexp=np.asarray(skymaps.coverage_sum(zoom, np.ones(int(near.sum()))), dtype=np.float32))
    pix_area = hpg.nside_to_pixel_area(NSIDE, degrees=True)
    covered = maps["fracarea"] * pix_area
    t = exposures["exptime"]
    return maps, {
        "n_exposures": int(t.size), "n_ccd_rows": int(len(table)), "maps_seconds": seconds,
        "mjd_range": [float(exposures["mjd"].min()), float(exposures["mjd"].max())],
        "exptime_s": {"mean": float(t.mean()), "percentiles": pct(t),
                      "most_common": [[float(v), int(c)] for v, c in zip(*np.unique(np.round(t), return_counts=True))
                                      if c > 0.03 * t.size]},
        "area_deg2_covered": float(covered.sum()),
        "area_deg2_nexp_ge": {str(n): float(covered[maps["nexp"] >= n - 1e-3].sum()) for n in (1, 2, 3)},
        "nexp_percentiles_in_covered": pct(maps["nexp"][maps["fracarea"] > 0.99]),
        "airmass_percentiles": pct(maps["airmass"]),
    }


def footprint_check(maps):
    names = [Path(line.strip()).parent.name.replace("UNIONS.", "") for line in
             (UNIONS / "meta" / "dr6_ugriz_tiles.txt").read_text().splitlines() if line.strip()]
    ra, dec = tile_centers(names)
    res = {"n_tiles": len(names)}
    for band, m in maps.items():
        pix = hpg.angle_to_pixel(NSIDE, ra, dec, nest=True)
        pos = np.clip(np.searchsorted(m["pixels"], pix), 0, m["pixels"].size - 1)
        hit = m["pixels"][pos] == pix
        nexp = np.where(hit, m["nexp"][pos], 0.0)
        missing = nexp < 1 - 1e-3
        res[band] = {"missing_tiles_ra_percentiles": pct(ra[missing]) if missing.any() else None,
                     "missing_tiles_dec_percentiles": pct(dec[missing]) if missing.any() else None,
                     "fraction_tiles_nexp_ge1": float(np.mean(nexp >= 1 - 1e-3)),
                     "fraction_tiles_nexp_ge2": float(np.mean(nexp >= 2 - 1e-3)),
                     "fraction_tiles_nexp_ge3": float(np.mean(nexp >= 3 - 1e-3)),
                     "tile_centre_nexp_percentiles": pct(nexp)}
    return res


def depth_check(maps):
    """Empirical 5-sigma GAaP depth per nside-256 pixel of the DR6 patch against total exposure time."""
    import pyarrow.parquet as pq

    cols = ["ALPHA_J2000", "DELTA_J2000", "Flag"] + [f"{k}_GAAP_{b}" for b in "ur" for k in ("MAG", "FLUX", "FLUXERR")]
    table = pq.read_table(UNIONS / "staged" / "unions_dr6_patch.parquet", columns=cols)
    keep = table.column("Flag").to_numpy() == 0
    t = {c: table.column(c).to_numpy()[keep] for c in cols}
    nside = 256
    pix = hpg.angle_to_pixel(nside, t["ALPHA_J2000"], t["DELTA_J2000"], nest=True)
    res = {}
    for band, m in maps.items():
        f, fe, mag = (t[f"{k}_GAAP_{band}"] for k in ("FLUX", "FLUXERR", "MAG"))
        ok = (f > 0) & (fe > 0) & np.isfinite(mag) & (mag < 50)
        zp = float(np.median(mag[ok] + 2.5 * np.log10(f[ok])))
        depth_obj = zp - 2.5 * np.log10(5.0 * fe[ok])
        p = pix[ok]
        order = np.argsort(p)
        p, d = p[order], depth_obj[order]
        starts = np.flatnonzero(np.r_[True, p[1:] != p[:-1]])
        counts = np.diff(np.r_[starts, p.size])
        med = np.array([np.median(d[s:s + c]) for s, c in zip(starts, counts)])
        upix = p[starts]
        # Exposure time at nside 256: mean of the nside-1024 map over each parent.
        parent = m["pixels"] >> 4
        w = m["fracarea"]
        inside = np.isin(parent, upix)
        num = np.bincount(np.searchsorted(upix, parent[inside]), weights=(w * m["exptime"])[inside], minlength=upix.size)
        den = np.bincount(np.searchsorted(upix, parent[inside]), weights=w[inside], minlength=upix.size)
        good = (counts >= 200) & (den > 15.5)
        texp = num[good] / den[good]
        x = 1.25 * np.log10(texp)
        y = med[good]
        slope, icpt = np.polyfit(x, y, 1)
        res[band] = {"zeropoint_gaap": zp, "n_pixels": int(good.sum()),
                     "depth5_percentiles": pct(y), "exptime_percentiles": pct(texp),
                     "slope_depth_vs_1.25log10T": float(slope), "pearson_r": float(np.corrcoef(x, y)[0, 1]),
                     "depth_scatter_mag": float(np.std(y))}
        np.savez_compressed(OUT / f"depth_vs_exptime_{band}.npz", texp=texp, depth=y)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    exposures = {b: read_cfis_exposures(CADC / f"cfis_{b}_planes.csv") for b in ("r", "u")}
    camera = megacam_camera(CADC / "headers" / f"{REFERENCE}p.hdr")
    res = {"camera": {"n_ccd": int(camera.corners.shape[0]), "naxis": [camera.naxis1, camera.naxis2],
                      "pixel_scale_arcsec": camera.pixel_scale, "size_deg": camera.size},
           "camera_check": camera_check(camera, exposures)}
    maps = {}
    for band in ("r", "u"):
        maps[band], res[band] = band_maps(band, exposures[band], camera)
        print(band, json.dumps(res[band]), flush=True)
    res["footprint_dr6_tiles"] = footprint_check(maps)
    res["depth_vs_exptime_dr6_patch"] = depth_check(maps)
    Path("results").mkdir(exist_ok=True)
    Path("results/unions_exposures_validation.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "camera_check"}, indent=1))


if __name__ == "__main__":
    main()
