"""Validate `narcissus.survey.skymaps` against the Legacy Surveys, dustmaps, the extinction package and SF11.

Checks, each written to `validation/results/skymaps_validation.json`:

1. Per-CCD point-source depth: the Gaussian and Moffat noise-equivalent-area
   models of `flux_ivar` against the Legacy Surveys DR9 `gausspsfdepth` and
   PSFEx-based `psfdepth` columns (BASS g, r; MzLS z).
2. Property maps: `ccd_coverage` + `coverage_sum` on the DR9 north CCD tables
   against the published DESI `pixweight-1-dark` HEALPix maps (nside 256):
   PSFDEPTH_G/R/Z, PSFSIZE_G/R/Z, FRACAREA, for both the area-mean depth that
   `property_maps` reports and the per-position median that `pixweight` uses.
3. SFD reddening: `sfd_ebv` against `dustmaps` at random positions, and the
   pixel-averaged HEALPix map against the LAMBDA HEALPix SFD map and pixweight EBV.
4. Extinction: `fitzpatrick99` against `extinction` and `dust_extinction`, and
   `extinction_coefficient` through survey bandpasses against Schlafly &
   Finkbeiner (2011) Table 6 and the Legacy Surveys DR9 coefficients.
5. Uniform randoms: Poisson statistics of counts per pixel.

Data (paths below; downloads in docs/tools/skymaps.md):
  LS DR9 ccds-annotated-{90prime,mosaic}-dr9.fits.gz, pixweight-1-dark.fits,
  SFD_dust_4096_{ngp,sgp}.fits, lambda_sfd_ebv.fits.
Needs `dustmaps`, `extinction`, `dust_extinction`, `speclite` on PYTHONPATH.

Run: sbatch --account=<account> --cpus-per-task=4 --mem=24G --time=01:00:00 \
       validation/slurm/run.sh python validation/validate_skymaps.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import fitsio
import hpgeom as hpg
import jax
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from narcissus.survey import skymaps
from narcissus.survey.surveys.legacy_surveys import read_legacy_ccds

jax.config.update("jax_enable_x64", True)
plt.style.use("docs/assets/narcissus.mplstyle")

DATA = Path("/scratch/cdaley/narcissus-campaign/survey-maps/data")
LS = DATA / "ls"
DUST = DATA / "dust"
REFS = DATA / "refs"
TABLES = {"g": "ccds-annotated-90prime-dr9.fits.gz", "r": "ccds-annotated-90prime-dr9.fits.gz",
          "z": "ccds-annotated-mosaic-dr9.fits.gz"}
NSIDE_PW = 256
OUT: dict = {}


def pct(x, q=(1, 16, 50, 84, 99)):
    return [float(v) for v in np.percentile(x, q)]


def ccd_depths():
    """1. Per-CCD Gaussian / Moffat depth against LS gausspsfdepth and psfdepth."""
    res = {}
    for band, table in TABLES.items():
        t = fitsio.read(LS / table, columns=["filter", "ccd_cuts", "sig1", "fwhm", "pixscale_mean",
                                             "psfdepth", "gausspsfdepth"], lower=True)
        t = t[(t["filter"].astype(str) == band) & (t["ccd_cuts"] == 0)]
        t = t[np.isfinite(t["psfdepth"]) & (t["psfdepth"] > 0) & (t["sig1"] > 0) & (t["fwhm"] > 0)]
        sig1, fwhm, scale = (np.asarray(t[c], dtype=float) for c in ("sig1", "fwhm", "pixscale_mean"))

        def depth(beta):
            ivar = skymaps.flux_ivar(22.5, sig1**2, psf_fwhm=fwhm * scale, pixel_scale=scale, psf_beta=beta)
            return np.asarray(skymaps.depth_mag(ivar))

        gauss = depth(None)
        psfdepth = np.asarray(t["psfdepth"], dtype=float)
        beta = brentq(lambda b: np.median(depth(b) - psfdepth), 1.6, 200.0)
        res[band] = {
            "n_ccd": int(len(t)),
            "gauss_minus_ls_gausspsfdepth_mag": pct(gauss - t["gausspsfdepth"]),
            "gauss_minus_ls_psfdepth_mag": pct(gauss - psfdepth),
            "moffat_beta_matching_psfdepth": float(beta),
            "moffat_minus_ls_psfdepth_mag": pct(depth(beta) - psfdepth),
        }
        res[band]["_hist"] = (gauss - psfdepth, depth(beta) - psfdepth)
    return res


def pixweight_maps():
    """2. Coverage-based maps against the DESI pixweight maps."""
    pw = fitsio.read(LS / "pixweight-1-dark.fits", ext=1)
    res, figdata = {}, {}
    cover = {}
    for band, table in TABLES.items():
        cols, ra, dec = read_legacy_ccds(str(LS / table), band=band)
        psf_ivar = (cols["psf_norm"] / np.sqrt(cols["noise_var"])) ** 2
        t0 = time.perf_counter()
        cov = skymaps.ccd_coverage(ra, dec, nside=NSIDE_PW, nside_render=32768)
        t_cov = time.perf_counter() - t0
        mean_ivar = np.asarray(skymaps.coverage_sum(cov, psf_ivar))
        fwhm = np.asarray(skymaps.coverage_mean(cov, cols["psf_fwhm"], weights=psf_ivar))
        # Legacy Surveys PSFSIZE is the FWHM of the Gaussian with the same PSF norm as the PSFEx model.
        fwhm_eq = 2.0 * np.sqrt(2.0 * np.log(2.0)) * cols["pixel_scale"] / (2.0 * np.sqrt(np.pi) * cols["psf_norm"])
        fwhm_eq = np.asarray(skymaps.coverage_mean(cov, fwhm_eq, weights=psf_ivar))
        # Per-position median over each nside-256 pixel, as pixweight computes it, from a
        # coverage at nside 4096 whose pixel values are the depth at each fine position.
        fine = skymaps.ccd_coverage(ra, dec, nside=4096, nside_render=4096)
        fine_ivar = np.asarray(skymaps.coverage_sum(fine, psf_ivar))
        parent = fine.pixels >> 8
        order = np.lexsort((fine_ivar, parent))
        par_sorted, ivar_sorted = parent[order], fine_ivar[order]
        starts = np.flatnonzero(np.r_[True, par_sorted[1:] != par_sorted[:-1]])
        counts = np.diff(np.r_[starts, par_sorted.size])
        med = 0.5 * (ivar_sorted[starts + (counts - 1) // 2] + ivar_sorted[starts + counts // 2])
        med_pix = par_sorted[starts]
        cover[band] = (cov.pixels, cov.fracarea)

        B = band.upper()
        pw_pix = np.asarray(pw["HPXPIXEL"])
        sel_pw = np.isin(pw_pix, cov.pixels)
        pw_sub = pw[sel_pw]
        idx = np.searchsorted(cov.pixels, pw_sub["HPXPIXEL"])
        midx = np.searchsorted(med_pix, pw_sub["HPXPIXEL"])
        _, dec_c = hpg.pixel_to_angle(NSIDE_PW, pw_sub["HPXPIXEL"])
        good = (cov.fracarea[idx] > 0.99) & (pw_sub["FRACAREA"] > 0.95) & (pw_sub[f"PSFDEPTH_{B}"] > 0) & (dec_c > 33.0)
        to_mag = lambda iv: 22.5 - 2.5 * np.log10(5.0 / np.sqrt(iv))  # noqa: E731
        d_mean = to_mag(mean_ivar[idx][good]) - to_mag(pw_sub[f"PSFDEPTH_{B}"][good])
        d_med = to_mag(med[midx][good]) - to_mag(pw_sub[f"PSFDEPTH_{B}"][good])
        d_fwhm = fwhm[idx][good] - pw_sub[f"PSFSIZE_{B}"][good]
        d_fwhm_eq = fwhm_eq[idx][good] - pw_sub[f"PSFSIZE_{B}"][good]
        res[band] = {
            "n_ccd": int(ra.shape[0]),
            "coverage_seconds": t_cov,
            "n_pixels_compared": int(good.sum()),
            "mean_ivar_minus_pixweight_mag": pct(d_mean),
            "median_ivar_minus_pixweight_mag": pct(d_med),
            "psf_fwhm_minus_pixweight_psfsize_arcsec": pct(d_fwhm),
            "psfnorm_equivalent_fwhm_minus_pixweight_psfsize_arcsec": pct(d_fwhm_eq),
        }
        figdata[band] = (d_mean, d_med, to_mag(pw_sub[f"PSFDEPTH_{B}"][good]), to_mag(med[midx][good]))
        if band == "r":
            np.savez_compressed("validation/results/skymaps_bass_r_nside256.npz", pixels=cov.pixels,
                                psfdepth=mean_ivar.astype(np.float32), pixweight_pixels=pw_sub["HPXPIXEL"],
                                pixweight_psfdepth=pw_sub[f"PSFDEPTH_{B}"].astype(np.float32))
    # FRACAREA: pixweight counts randoms with coverage in all three bands.
    pix = cover["g"][0]
    for b in ("r", "z"):
        pix = np.intersect1d(pix, cover[b][0])
    pw_pix = np.asarray(pw["HPXPIXEL"])
    sel = np.isin(pw_pix, pix)
    _, dec_c = hpg.pixel_to_angle(NSIDE_PW, pw_pix[sel])
    min_frac = np.min([cover[b][1][np.searchsorted(cover[b][0], pw_pix[sel])] for b in "grz"], axis=0)
    interior = dec_c > 33.5
    res["fracarea_min_over_bands_minus_pixweight"] = pct((min_frac - pw["FRACAREA"][sel])[interior])
    return res, figdata


def dust():
    """3. SFD reddening against dustmaps, the LAMBDA HEALPix SFD map and pixweight EBV."""
    from astropy.coordinates import SkyCoord
    from dustmaps.sfd import SFDQuery

    rng = np.random.default_rng(0)
    n = 200_000
    ra = rng.uniform(0, 360, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    ours = skymaps.sfd_ebv(ra, dec, ngp=str(DUST / "SFD_dust_4096_ngp.fits"), sgp=str(DUST / "SFD_dust_4096_sgp.fits"))
    ref = SFDQuery(map_dir=str(DUST))(SkyCoord(ra, dec, unit="deg"))
    res = {"vs_dustmaps_max_abs_mag": float(np.max(np.abs(ours - ref))),
           "vs_dustmaps_max_rel": float(np.max(np.abs(ours - ref) / ref))}

    nside = 512
    evaluate = lambda a, d: skymaps.sfd_ebv(  # noqa: E731
        a, d, ngp=str(DUST / "SFD_dust_4096_ngp.fits"), sgp=str(DUST / "SFD_dust_4096_sgp.fits"))
    t0 = time.perf_counter()
    ours_map = skymaps.pixel_average(evaluate, nside, oversample=4)
    res["healpix_512_seconds"] = time.perf_counter() - t0
    lam = skymaps.read_healpix_template(str(DUST / "lambda_sfd_ebv.fits"), nside=nside)
    good = lam > 0
    rel = ours_map[good] / lam[good] - 1.0
    res["healpix_512_vs_lambda_rel"] = pct(rel)
    low = good & (lam < 0.1)
    res["healpix_512_vs_lambda_rel_ebv_lt_0p1"] = pct(ours_map[low] / lam[low] - 1.0)

    pw = fitsio.read(LS / "pixweight-1-dark.fits", ext=1, columns=["HPXPIXEL", "EBV", "FRACAREA"])
    pw = pw[(pw["FRACAREA"] > 0.95)]
    m256 = skymaps.pixel_average(evaluate, NSIDE_PW, oversample=16, pixels=pw["HPXPIXEL"], nest=True)
    res["healpix_256_vs_pixweight_ebv_rel"] = pct(m256 / pw["EBV"] - 1.0)
    return res, (ours_map, lam)


def _ck_sed(name, logg):
    t = fitsio.read(REFS / name, ext=1)
    return np.asarray(t["WAVELENGTH"], dtype=float), np.asarray(t[logg], dtype=float)


def _svo_filter(name):
    t = np.loadtxt(REFS / "filters" / f"{name.replace('/', '_')}.dat")
    return t[:, 0], t[:, 1]


def extinction():
    """4. F99 curve, the SF11 recipe and the UNIONS bands."""
    import astropy.units as u
    import extinction as ext_pkg
    import speclite.filters
    from dust_extinction.parameter_averages import F99

    wave = np.geomspace(1150.0, 30000.0, 2000)
    ours = np.asarray(skymaps.fitzpatrick99(wave, r_v=3.1))
    res = {"vs_extinction_max_rel": float(np.max(np.abs(ours / ext_pkg.fitzpatrick99(wave, 3.1, 3.1) - 1))),
           "vs_dust_extinction_max_rel": float(np.max(np.abs(ours / (F99(Rv=3.1)(wave * u.AA) * 3.1) - 1)))}
    # The normalisation SF11 imply for true reddening: N x A_1um(SFD's law) / A_1um(F99).
    k1 = float(skymaps.fitzpatrick99(np.array([1.0e4]), r_v=3.1)[0])
    res["f99_a1um_per_ebv"] = k1
    res["sfd_a1um_per_ebv"] = (0.574 - 0.527 / 3.1) * 3.315 / 1.015
    res["implied_true_to_sfd"] = 0.78 * res["sfd_a1um_per_ebv"] / k1

    sf11 = {"sdss2010-u": 4.239, "sdss2010-g": 3.303, "sdss2010-r": 2.285, "sdss2010-i": 1.698, "sdss2010-z": 1.263,
            "decam2014-g": 3.237, "decam2014-r": 2.176, "decam2014-i": 1.595, "decam2014-z": 1.217, "decam2014-Y": 1.058,
            "panstarrs-g": 3.172, "panstarrs-r": 2.271, "panstarrs-i": 1.682, "panstarrs-z": 1.322, "panstarrs-y": 1.087,
            "bessell-V": 2.742}
    ls_dr9 = {"BASS-g": 3.214, "BASS-r": 2.165, "MzLS-z": 1.211}
    ck_lam, ck_flux = _ck_sed("ckm10_7000.fits", "g45")
    h, c, k = 6.62607015e-27, 2.99792458e10, 1.380649e-16
    rows = {}
    for name, ref in {**sf11, **ls_dr9}.items():
        f = speclite.filters.load_filter(name)
        lam = np.asarray(f.wavelength)
        bb = lam**-5 / np.expm1(h * c / (lam * 1e-8 * k * 7000.0))
        ck = np.interp(lam, ck_lam, ck_flux)
        r_ck = float(skymaps.extinction_coefficient(lam, f.response, sed=ck))
        r_bb = float(skymaps.extinction_coefficient(lam, f.response, sed=bb))
        rows[name] = {"reference": ref, "R_ck7000": r_ck, "R_bb7000": r_bb,
                      "rel_diff_ck7000": r_ck / ref - 1.0, "rel_diff_bb7000": r_bb / ref - 1.0}
    table6 = [n for n in sf11 if n != "bessell-V"]
    for key in ("ck7000", "bb7000"):
        d = np.array([rows[n][f"rel_diff_{key}"] for n in table6])
        res[f"table6_rel_diff_{key}_mean"] = float(d.mean())
        res[f"table6_rel_diff_{key}_rms"] = float(np.sqrt(np.mean(d**2)))
        res[f"table6_rel_diff_{key}_max"] = float(np.max(np.abs(d)))
    res["sf11_bands"] = rows
    # Broad-band E(B-V) of the 7000 K model through Bessell B and V per unit F99 (monochromatic) E(B-V).
    true = {}
    for name in ("bessell-B", "bessell-V"):
        f = speclite.filters.load_filter(name)
        lam = np.asarray(f.wavelength)
        true[name] = float(skymaps.extinction_coefficient(
            lam, f.response, sed=np.interp(lam, ck_lam, ck_flux), normalization=k1 / res["sfd_a1um_per_ebv"]))
    res["broadband_ebv_per_f99_ebv_7000k"] = true["bessell-B"] - true["bessell-V"]

    # UNIONS bands (SVO total-throughput curves), SF11 recipe with the 7000 K model.
    unions = {}
    for name in ("CFHT/MegaCam.u", "CFHT/MegaCam.r", "PAN-STARRS/PS1.i", "PAN-STARRS/PS1.z", "Subaru/HSC.g", "Subaru/HSC.z"):
        lam, thr = _svo_filter(name)
        unions[name] = float(skymaps.extinction_coefficient(lam, thr, sed=np.interp(lam, ck_lam, ck_flux)))
    res["unions_bands_sf11_recipe"] = unions
    # Cross-check against a published HSC calculation that uses a different recipe:
    # F99 A/E(B-V) at E(B-V) = 1 for a 5500 K, log g = 4 model (Draco/Bootes I paper, arXiv:2609.16476);
    # "ours" here is the plain F99 coefficient of that recipe, without any SFD rescaling.
    ck55_lam, ck55_flux = _ck_sed("ckp00_5500.fits", "g40")
    published = {"Subaru/HSC.g": 3.111, "Subaru/HSC.r": 2.238, "Subaru/HSC.i": 1.603}
    hsc = {}
    for name, ref in published.items():
        if not (REFS / "filters" / f"{name.replace('/', '_')}.dat").exists():
            continue
        lam, thr = _svo_filter(name)
        sed = np.interp(lam, ck55_lam, ck55_flux)
        r = float(skymaps.extinction_coefficient(lam, thr, sed=sed, ebv_sfd=1.0,
                                                 normalization=k1 / res["sfd_a1um_per_ebv"]))  # true F99 A/E(B-V)
        hsc[name] = {"ours": r, "published": ref, "rel_diff": r / ref - 1.0}
    res["hsc_true_reddening_recipe"] = hsc
    return res


def randoms():
    """5. Poisson statistics of uniform randoms per pixel."""
    nside = 64
    pixels = np.sort(hpg.query_circle(nside, 180.0, 30.0, 20.0, nest=True))
    ra, dec = skymaps.uniform_randoms(pixels, nside=nside, density=50.0, key=jax.random.key(4))
    pix = hpg.angle_to_pixel(nside, ra, dec, nest=True)
    counts = np.bincount(np.searchsorted(pixels, pix), minlength=pixels.size)
    lam = 50.0 * hpg.nside_to_pixel_area(nside, degrees=True)
    # Sub-pixel uniformity: counts in the 4 children of each pixel.
    child = hpg.angle_to_pixel(nside * 2, ra, dec, nest=True) & 3
    return {"n": int(ra.size), "expected_per_pixel": lam, "mean_per_pixel": float(counts.mean()),
            "var_over_mean": float(counts.var() / counts.mean()), "child_fractions": (np.bincount(child) / ra.size).tolist(),
            "all_inside": bool(np.all(np.isin(pix, pixels)))}


def stars():
    """7. Gaia stellar density (12 <= G < 17, DESI point-source cut, binned by the Gaia archive) against pixweight STARDENS.

    The same ADQL query was run on Gaia DR2 and DR3; DESI's DR9 targeting used DR2.
    """
    pw = fitsio.read(LS / "pixweight-1-dark.fits", ext=1, columns=["HPXPIXEL", "STARDENS", "FRACAREA"])
    pw = pw[pw["FRACAREA"] > 0.95]
    res = {"pixweight_stardens_percentiles": pct(pw["STARDENS"]), "n_pixels": int(pw.size)}
    dens = {}
    for release in ("dr2", "dr3"):
        counts = np.loadtxt(DATA / "gaia" / f"gaia_{release}_g12_17_hpx8.csv", delimiter=",", skiprows=1)
        dens[release] = skymaps.gaia_star_density(counts[:, 0].astype(np.int64), counts[:, 1], level=8,
                                                  nside=NSIDE_PW, nest=True)
        ratio = dens[release][pw["HPXPIXEL"]] / pw["STARDENS"]
        res[release] = {"n_stars": float(counts[:, 1].sum()), "ratio_to_pixweight": pct(ratio),
                        "fraction_identical": float(np.mean(np.isclose(ratio, 1.0, rtol=1e-6)))}
    # The same G range without the point-source cut separates the cut from the photometry.
    for release in ("dr2", "dr3"):
        counts = np.loadtxt(DATA / "gaia" / f"gaia_{release}_g12_17_nocut_hpx8.csv", delimiter=",", skiprows=1)
        dens[f"{release}_nocut"] = skymaps.gaia_star_density(counts[:, 0].astype(np.int64), counts[:, 1], level=8,
                                                             nside=NSIDE_PW, nest=True)
    sel = pw["HPXPIXEL"]
    res["dr3_over_dr2_in_footprint"] = {
        "with_point_source_cut": float(dens["dr3"][sel].sum() / dens["dr2"][sel].sum()),
        "without_cut": float(dens["dr3_nocut"][sel].sum() / dens["dr2_nocut"][sel].sum()),
        "fraction_passing_cut_dr2": float(dens["dr2"][sel].sum() / dens["dr2_nocut"][sel].sum()),
        "fraction_passing_cut_dr3": float(dens["dr3"][sel].sum() / dens["dr3_nocut"][sel].sum()),
    }
    # How DR3 differs from DR2 as a function of density.
    r32 = dens["dr3"][sel] / dens["dr2"][sel]
    edges = np.percentile(pw["STARDENS"], [0, 25, 50, 75, 100])
    res["dr3_over_dr2_by_density_quartile"] = [
        float(np.median(r32[(pw["STARDENS"] >= lo) & (pw["STARDENS"] <= hi)])) for lo, hi in zip(edges[:-1], edges[1:])]
    return res


def synthetic():
    """6. A synthetic MegaCam-like survey: maps for the figure, and the coverage pattern."""
    camera = skymaps.camera_grid(9, 4, naxis1=2048, naxis2=4612, pixel_scale=0.187, gap=(13.0, 80.0))
    ra, dec, _ = skymaps.dither_pointings((150.0, 160.0), (20.0, 26.0), field=camera.size, n_pass=3)
    survey = skymaps.observe(ra, dec, camera, key=jax.random.key(7), band="r", exptime=200.0, zeropoint=26.2,
                             exposures_per_night=40)
    t0 = time.perf_counter()
    cov = skymaps.ccd_coverage(survey.ra, survey.dec, nside=4096, nside_render=2**16)
    maps = skymaps.property_maps(cov, survey.exposures, psf_beta=4.5)
    t = time.perf_counter() - t0
    maps = {k: np.asarray(v) for k, v in maps.items()}
    np.savez_compressed("validation/results/skymaps_synthetic_maps.npz", pixels=cov.pixels,
                        psfdepth_mag=maps["psfdepth_mag"].astype(np.float32))
    ra_c, dec_c = hpg.pixel_to_angle(4096, cov.pixels, nest=True)
    inner = (ra_c > 151.5) & (ra_c < 158.5) & (dec_c > 21.5) & (dec_c < 24.5)
    return {"n_exposures": int(ra.size), "n_ccd_rows": int(len(survey.exposures)), "maps_seconds": t,
            "inner_nexp_percentiles": pct(maps["nexp"][inner]),
            "inner_psfdepth_mag_percentiles": pct(maps["psfdepth_mag"][inner]),
            "inner_fracarea_percentiles": pct(maps["fracarea"][inner]),
            "seeing_percentiles_arcsec": pct(np.asarray(survey.exposures["psf_fwhm"]))}


def main():
    t0 = time.perf_counter()
    OUT["ccd_depth"] = ccd_depths()
    hist = {b: OUT["ccd_depth"][b].pop("_hist") for b in TABLES}
    OUT["pixweight"], figpw = pixweight_maps()
    OUT["dust"], (sfd_ours, sfd_lambda) = dust()
    OUT["extinction"] = extinction()
    OUT["randoms"] = randoms()
    OUT["synthetic"] = synthetic()
    OUT["stars"] = stars()
    OUT["total_seconds"] = time.perf_counter() - t0
    Path("validation/results").mkdir(exist_ok=True)
    Path("validation/results/skymaps_validation.json").write_text(json.dumps(OUT, indent=1))
    ccd_bins, pw_bins = np.linspace(-0.4, 0.6, 81), np.linspace(-0.15, 0.15, 121)
    np.savez_compressed("validation/results/skymaps_validation_hist.npz", ccd_bins=ccd_bins, pw_bins=pw_bins,
                        **{f"ccd_{b}_{k}": np.histogram(v, ccd_bins)[0] for b in TABLES
                           for k, v in zip(("gauss", "moffat"), hist[b])},
                        **{f"pw_{b}_{k}": np.histogram(v, pw_bins)[0] for b in TABLES
                           for k, v in zip(("mean", "median"), figpw[b][:2])})
    print(json.dumps(OUT, indent=1))


if __name__ == "__main__":
    main()
