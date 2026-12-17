"""End-to-end synthetic closure test of `narcissus.observe` (`pixels` oracle vs `emulated`).

Renders clustered galaxies across synthetic tiles with varying depth and seeing
using `observe.pixels.observe` (`coadd="python"`, `measure="sep"`), fits a
`TransferModel` (detection, photometry/size/SNR, shapes, and paired-arm shear
response), evaluates `observe.emulated.observe` on held-out tiles, runs
noise-cancelling 90-degree-rotated sheared pairs for high-precision shear
response closure (`SE <= 0.02`), and checks curved-sky HEALPix `C_ell` closure
via `fields.sht`.

Run with:
    OMP_NUM_THREADS=2 python scripts/validate_observe_closure.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

from astropy.io import fits
from astropy.wcs import WCS
import ducc0
import galsim
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.contracts import ExposureMetadata, ExposureTable, InstrumentConfig, Spin2Convention
from narcissus.fields import sht
from narcissus.observe import closure, emulated, pixels, transfer
from narcissus.survey.surveys.unions_conditions import (
    BAND_R,
    OVERSCAN_X,
    PsfExField,
    PsfExModel,
    UnionsTileConditions,
)

jax.config.update("jax_enable_x64", True)

SCALE_ARCSEC = 0.187
ZP = 30.0
SHEAR_STEP = 0.03
E_PSF = np.array([0.015, -0.010], dtype=np.float64)
RESULTS_PATH = Path("results/observe_closure_synthetic.json")


def _point_source_depth_5sig(noise_var: float, psf_fwhm: float) -> float:
    sigma_px = (psf_fwhm / 2.35482) / SCALE_ARCSEC
    f_5sig_adu = 5.0 * np.sqrt(noise_var * 4.0 * np.pi * sigma_px**2)
    return float(ZP - 2.5 * np.log10(f_5sig_adu))


def _make_tile_survey(
    tile_id: str, *, nx: int, ny: int, ra0: float, dec0: float, noise_var: float, psf_fwhm: float
) -> tuple[UnionsTileConditions, WCS]:
    scale_deg = SCALE_ARCSEC / 3600.0
    cards = [
        ("NAXIS", 2), ("NAXIS1", nx), ("NAXIS2", ny), ("EQUINOX", 2000.0), ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"), ("CUNIT1", "deg"), ("CRVAL1", ra0), ("CRPIX1", 0.5 * (nx + 1)),
        ("CD1_1", -scale_deg), ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"), ("CUNIT2", "deg"), ("CRVAL2", dec0), ("CRPIX2", 0.5 * (ny + 1)),
        ("CD2_1", 0.0), ("CD2_2", scale_deg),
        ("PHOTZP", ZP), ("FSCALE", 1.0), ("GAIN", 1.6),
    ]
    hdr_str = fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    corners = wcs.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
    ra_min, ra_max = float(corners[:, 0].min()), float(corners[:, 0].max())
    dec_min, dec_max = float(corners[:, 1].min()), float(corners[:, 1].max())

    psf_sky = galsim.Moffat(beta=3.5, fwhm=psf_fwhm, flux=1.0).shear(g1=float(E_PSF[0]), g2=float(E_PSF[1]))
    eff = galsim.Convolve([psf_sky, galsim.Pixel(SCALE_ARCSEC)])
    stamp = eff.drawImage(nx=41, ny=41, scale=SCALE_ARCSEC, method="no_pixel", dtype=np.float64).array
    stamp /= stamp.sum()
    psf_model = PsfExModel(
        basis=stamp[None, :, :], poldeg1=0, polzero1=0.0, polscal1=1.0,
        polzero2=0.0, polscal2=1.0, psf_samp=1.0, accepted=50, chi2=1.0,
    )
    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array([1], dtype=np.int64), "ccd_id": np.array([0], dtype=np.int32), "band": [BAND_R],
            "ra_min": np.array([ra_min]), "ra_max": np.array([ra_max]),
            "dec_min": np.array([dec_min]), "dec_max": np.array([dec_max]),
            "wcs_header": [hdr_str], "naxis1": np.array([nx], dtype=np.int32), "naxis2": np.array([ny], dtype=np.int32),
            "pixel_scale": np.array([SCALE_ARCSEC], dtype=np.float32),
            "trim_offset_x": np.array([-float(OVERSCAN_X)], dtype=np.float32),
            "trim_offset_y": np.array([0.0], dtype=np.float32),
            "zeropoint": np.array([ZP], dtype=np.float32), "exptime": np.array([300.0], dtype=np.float32),
            "sky_bg": np.array([200.0], dtype=np.float32), "noise_var": np.array([noise_var], dtype=np.float32),
            "gain": np.array([1.6], dtype=np.float32), "blank_sky_var_ratio": np.array([1.0], dtype=np.float32),
            "saturation_adu": np.array([50000.0], dtype=np.float32), "airmass": np.array([1.1], dtype=np.float32),
            "zenith_pa": np.array([0.0], dtype=np.float32), "mjd": np.array([59000.0]),
            "mask_flags": np.array([0], dtype=np.int32),
            "image_path": [""], "weight_path": [""], "mask_path": [""], "noise_corr_path": [""],
            "amp_gains": [[1.6, 1.6]], "gain_is_empirical": np.array([False]),
            "amp_split_x": np.array([nx // 2], dtype=np.int32),
        },
        metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}, survey="synthetic"),
    )
    psf_field = PsfExField(exposures=exposures, models={(1, 0): psf_model})
    inst = InstrumentConfig(
        name="synthetic_cam", pixel_scale=SCALE_ARCSEC, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0
    )
    return (
        UnionsTileConditions(
            tile_id=tile_id, tile_header=hdr_str, tile_naxis1=nx, tile_naxis2=ny, tile_center=(ra0, dec0),
            exposure_ids=(1,), spin2=Spin2Convention.IAU, instrument=inst, exposures=exposures,
            psf_true=psf_field, psf_model=psf_field,
        ),
        wcs,
    )


def _sample_tile_catalog(
    wcs: WCS, nx: int, ny: int, n_gal: int, rng: np.random.Generator, *, margin: int = 24, clustered: bool = True
) -> dict[str, np.ndarray]:
    if clustered:
        ng = 32
        kk = np.hypot(np.fft.fftfreq(ng)[:, None] * ng, np.fft.rfftfreq(ng)[None, :] * ng)
        pk = np.where(kk > 0, (np.maximum(kk, 1.0) / 2.5) ** (-1.5) * np.exp(-0.5 * (kk / 8.0) ** 2), 0.0)
        field = np.fft.irfft2((rng.normal(size=kk.shape) + 1j * rng.normal(size=kk.shape)) * np.sqrt(pk), s=(ng, ng))
        field = field / max(float(field.std()), 1e-6)
        dens = np.exp(0.75 * field - 0.5 * 0.75**2)
        cells = rng.choice(ng * ng, size=n_gal, p=(dens / dens.sum()).ravel())
        cy, cx = np.divmod(cells, ng)
        xs = margin + (cx + rng.random(n_gal)) * ((nx - 2 * margin) / ng)
        ys = margin + (cy + rng.random(n_gal)) * ((ny - 2 * margin) / ng)
    else:
        xs = rng.uniform(margin, nx - margin, n_gal)
        ys = rng.uniform(margin, ny - margin, n_gal)
    ra, dec = wcs.all_pix2world(xs, ys, 0)
    mag = rng.uniform(19.5, 25.0, n_gal)
    hlr = np.clip(rng.lognormal(np.log(0.45), 0.35, n_gal), 0.18, 1.3)
    e_int = np.clip(rng.normal(0.0, 0.22, (n_gal, 2)), -0.65, 0.65)
    gamma = rng.normal(0.0, 0.04, (n_gal, 2))
    cat = {
        "ra": ra.astype(np.float64), "dec": dec.astype(np.float64), "mag": mag.astype(np.float64),
        "hlr": hlr.astype(np.float64), "e_int": e_int.astype(np.float64), "gamma": gamma.astype(np.float64),
        "kappa": np.zeros(n_gal, dtype=np.float64),
    }
    nb = transfer.neighbour_features(ra, dec, mag, ra, dec, mag, radius_arcsec=5.0, exclude_arcsec=1e-4)
    cat.update({k: v.astype(np.float64) for k, v in nb.items()})
    return cat


def _concat_dicts(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _run_tiles(
    n_tiles: int, n_per_tile: int, *, nx: int, seed_offset: int, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    truth_parts, cond_parts, ora_parts = [], [], []
    for i in range(n_tiles):
        noise_var = float(rng.uniform(15.0, 75.0))
        psf_fwhm = float(rng.uniform(0.55, 0.90))
        depth = _point_source_depth_5sig(noise_var, psf_fwhm)
        survey, wcs = _make_tile_survey(
            f"tile_{seed_offset}_{i}", nx=nx, ny=nx, ra0=150.0 + 0.1 * i, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
        )
        cat = _sample_tile_catalog(wcs, nx, nx, n_per_tile, rng)
        c_hat = pixels.observe(cat, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=seed_offset + i)
        truth_parts.append(cat)
        cond_parts.append({"depth": np.full(n_per_tile, depth), "psf_fwhm": np.full(n_per_tile, psf_fwhm)})
        ora_parts.append(c_hat)
    return _concat_dicts(truth_parts), _concat_dicts(cond_parts), _concat_dicts(ora_parts)


def _run_ring_pair_arms(
    n_tiles: int, n_per_tile: int, *, seed_offset: int, rng: np.random.Generator
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, dict[str, np.ndarray]]]:
    """Run noise-cancelling 90-degree-rotated sheared pairs (`1p`, `1m`, `2p`, `2m`) with shared noise seeds."""
    arm_shears = {
        "1p": np.array([SHEAR_STEP, 0.0]), "1m": np.array([-SHEAR_STEP, 0.0]),
        "2p": np.array([0.0, SHEAR_STEP]), "2m": np.array([0.0, -SHEAR_STEP]),
    }
    truth_parts, cond_parts = [], []
    arm_parts: dict[str, list[dict[str, np.ndarray]]] = {k: [] for k in arm_shears}

    for i in range(n_tiles):
        noise_var = float(rng.uniform(15.0, 75.0))
        psf_fwhm = float(rng.uniform(0.55, 0.90))
        depth = _point_source_depth_5sig(noise_var, psf_fwhm)
        survey, wcs = _make_tile_survey(
            f"arm_{seed_offset}_{i}", nx=512, ny=512, ra0=160.0 + 0.1 * i, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
        )
        base = _sample_tile_catalog(wcs, 512, 512, n_per_tile, rng)
        for rot, sign in enumerate((1.0, -1.0)):
            c_rot = {**base, "e_int": sign * base["e_int"]}
            truth_parts.append(c_rot)
            cond_parts.append({"depth": np.full(n_per_tile, depth), "psf_fwhm": np.full(n_per_tile, psf_fwhm)})
            tile_seed = seed_offset + 2 * i + rot
            for name, gvec in arm_shears.items():
                c_arm = {**c_rot, "gamma": np.broadcast_to(gvec, (n_per_tile, 2)).copy()}
                arm_parts[name].append(
                    pixels.observe(c_arm, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep"}, seed=tile_seed)
                )

    return _concat_dicts(truth_parts), _concat_dicts(cond_parts), {k: _concat_dicts(v) for k, v in arm_parts.items()}


def _run_healpix_clustered_holdout(
    rng: np.random.Generator, *, nside: int = 32, lmax: int = 64, n_pix: int = 100, mean_per_tile: float = 40.0
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Render synthetic tiles centered on `n_pix` curved-sky HEALPix pixels modulated by a lognormal density field."""
    base = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = 12 * nside * nside
    ells = np.arange(lmax + 1, dtype=np.float64)
    cl_in = np.where(ells >= 2, 1.2e-2 * (np.maximum(ells, 1.0) / 10.0) ** (-1.1) * np.exp(-0.5 * (ells / 40.0) ** 2), 0.0)
    ell_idx, m_idx = sht.alm_ell_m(lmax)
    z = np.where(m_idx == 0, rng.normal(size=len(ell_idx)), (rng.normal(size=len(ell_idx)) + 1j * rng.normal(size=len(ell_idx))) / np.sqrt(2.0))
    alm = jnp.asarray(z * np.sqrt(cl_in[ell_idx]))
    gfield = np.asarray(sht.alm2map(alm, nside=nside, lmax=lmax), dtype=np.float64)
    gfield = gfield / max(float(gfield.std()), 1e-6)

    ang = base.pix2ang(np.arange(npix, dtype=np.int64))
    pix_ra, pix_dec = np.degrees(ang[:, 1]), 90.0 - np.degrees(ang[:, 0])
    fp = np.flatnonzero((pix_ra >= 145.0) & (pix_ra <= 165.0) & (pix_dec >= -10.0) & (pix_dec <= 10.0))[:n_pix]
    dens = np.exp(0.75 * gfield[fp] - 0.5 * 0.75**2)
    counts = np.maximum(rng.poisson(mean_per_tile * dens / dens.mean()), 5)

    noise_var, psf_fwhm = 35.0, 0.70
    depth = _point_source_depth_5sig(noise_var, psf_fwhm)
    truth_parts, cond_parts, ora_parts = [], [], []
    for i, (pix_id, n_gal) in enumerate(zip(fp, counts)):
        survey, wcs = _make_tile_survey(
            f"hp_{pix_id}", nx=256, ny=256, ra0=float(pix_ra[pix_id]), dec0=float(pix_dec[pix_id]),
            noise_var=noise_var, psf_fwhm=psf_fwhm,
        )
        cat = _sample_tile_catalog(wcs, 256, 256, int(n_gal), rng, margin=20, clustered=False)
        c_hat = pixels.observe(
            cat, {"survey": survey, "band": BAND_R, "coadd": "python", "measure": "sep", "selection": {"mag": (None, 23.5)}},
            seed=7000 + i,
        )
        truth_parts.append(cat)
        cond_parts.append({"depth": np.full(int(n_gal), depth), "psf_fwhm": np.full(int(n_gal), psf_fwhm)})
        ora_parts.append(c_hat)
    return _concat_dicts(truth_parts), _concat_dicts(cond_parts), _concat_dicts(ora_parts)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(2026)

    # 1. Training tiles (16 x 250 = 4,000 galaxies) + 12 ring-pair shear-arm tiles (12 x 2 x 250 = 6,000 galaxies).
    n_arm_tiles, n_arm_per_tile = 12, 250
    c_tr, cond_tr, ora_tr = _run_tiles(16, 250, nx=512, seed_offset=100, rng=rng)
    c_arm_tr, cond_arm_tr, ora_arm_tr = _run_ring_pair_arms(n_arm_tiles, n_arm_per_tile, seed_offset=5000, rng=rng)
    t_render = time.time() - t0

    ok_arm_tr = (
        (ora_arm_tr["1p"]["p_det"] > 0.5) & (ora_arm_tr["1m"]["p_det"] > 0.5)
        & (ora_arm_tr["2p"]["p_det"] > 0.5) & (ora_arm_tr["2m"]["p_det"] > 0.5)
        & np.isfinite(ora_arm_tr["1p"]["e"][:, 0]) & np.isfinite(ora_arm_tr["1m"]["e"][:, 0])
        & np.isfinite(ora_arm_tr["2p"]["e"][:, 1]) & np.isfinite(ora_arm_tr["2m"]["e"][:, 1])
    )
    print(
        f"Rendered {len(c_tr['mag'])} train galaxies ({int((ora_tr['p_det'] > 0.5).sum())} det) "
        f"and {int(ok_arm_tr.sum())} paired train shear-arm galaxies in {t_render:.1f} s",
        flush=True,
    )

    # 2. Fit TransferModel on the pixel-oracle outputs.
    t_fit0 = time.time()
    in_names = ("mag", "hlr", "depth", "psf_fwhm", "blend_flux", "blend_dmag", "blend_dist")
    inp_tr = {k: jnp.asarray(c_tr[k] if k in c_tr else cond_tr[k], dtype=jnp.float32) for k in in_names}
    det_tr = ora_tr["p_det"] > 0.5
    keys = jax.random.split(jax.random.key(0), 4)

    det_layer = transfer.fit_detection(inp_tr, jnp.asarray(det_tr), key=keys[0], hidden=(64, 64), steps=2500, batch_size=1024)
    ok_meas = det_tr & np.isfinite(ora_tr["mag"]) & np.isfinite(ora_tr["hlr"]) & np.isfinite(ora_tr["snr"])
    meas_layer = transfer.fit_measurement(
        {k: v[ok_meas] for k, v in inp_tr.items()},
        {k: jnp.asarray(ora_tr[k][ok_meas], dtype=jnp.float32) for k in ("mag", "hlr", "snr")},
        key=keys[1], n_components=4, hidden=(64, 64), steps=3000, batch_size=1024,
    )
    ok_sh = det_tr & np.isfinite(ora_tr["e"][:, 0]) & np.isfinite(ora_tr["e"][:, 1])
    shapes_layer = transfer.fit_shapes(
        {k: v[ok_sh] for k, v in inp_tr.items()},
        jnp.asarray(c_tr["e_int"][ok_sh], dtype=jnp.float32),
        jnp.broadcast_to(jnp.asarray(E_PSF, dtype=jnp.float32), (int(ok_sh.sum()), 2)),
        jnp.asarray(ora_tr["e"][ok_sh], dtype=jnp.float32),
        key=keys[2], hidden=(32, 32), steps=2000, batch_size=1024,
    )
    arm_inp_tr = {k: jnp.asarray((c_arm_tr[k] if k in c_arm_tr else cond_arm_tr[k])[ok_arm_tr], dtype=jnp.float32) for k in in_names}
    arm_ep_tr = jnp.asarray(np.column_stack([ora_arm_tr["1p"]["e"][ok_arm_tr, 0], ora_arm_tr["2p"]["e"][ok_arm_tr, 1]]), dtype=jnp.float32)
    arm_em_tr = jnp.asarray(np.column_stack([ora_arm_tr["1m"]["e"][ok_arm_tr, 0], ora_arm_tr["2m"]["e"][ok_arm_tr, 1]]), dtype=jnp.float32)
    resp_layer = transfer.fit_shear_response(
        arm_inp_tr, arm_ep_tr, arm_em_tr, step=SHEAR_STEP, key=keys[3], hidden=(16, 16), steps=800, batch_size=512
    )
    model = transfer.TransferModel(det_layer, meas_layer, shapes_layer, resp_layer)
    t_fit = time.time() - t_fit0
    print(f"Fitted TransferModel in {t_fit:.1f} s", flush=True)

    # 3. Held-out multi-tile test (6 x 250 = 1,500 galaxies) for completeness, calibration, residuals, trends.
    c_te, cond_te, ora_te = _run_tiles(6, 250, nx=512, seed_offset=900, rng=rng)
    cond_emu_te = {"transfer": model, "e_psf": E_PSF, **cond_te}
    lat_te = emulated.draw_latents(jax.random.key(77), cond_emu_te, len(c_te["mag"]), dtype=jnp.float64)
    emu_te = {k: np.asarray(v) for k, v in emulated.observe(c_te, cond_emu_te, lat_te).items()}

    # 4. Held-out noise-cancelling 90-degree-rotated shear pairs (12 x 2 x 250 = 6,000 galaxies).
    c_arm_te, cond_arm_te, ora_arm_te = _run_ring_pair_arms(n_arm_tiles, n_arm_per_tile, seed_offset=8000, rng=rng)
    cond_emu_arm = {"transfer": model, "e_psf": E_PSF, **cond_arm_te}
    lat_arm = emulated.draw_latents(jax.random.key(88), cond_emu_arm, len(c_arm_te["mag"]), dtype=jnp.float64)
    emu_arm_te = {}
    for name, gvec in (("1p", [SHEAR_STEP, 0.0]), ("1m", [-SHEAR_STEP, 0.0]), ("2p", [0.0, SHEAR_STEP]), ("2m", [0.0, -SHEAR_STEP])):
        c_a = {**c_arm_te, "gamma": np.broadcast_to(np.asarray(gvec), (len(c_arm_te["mag"]), 2))}
        emu_arm_te[name] = {k: np.asarray(v) for k, v in emulated.observe(c_a, cond_emu_arm, lat_arm).items()}

    mag_edges = np.linspace(19.5, 25.0, 12)
    rep_multi = closure.closure(
        ora_te, emu_te,
        bins={"mag": mag_edges, "calibration": 10, "conditions": 6, "ell": 6},
        truth=c_te,
        conditions={"depth": cond_te["depth"], "psf_fwhm": cond_te["psf_fwhm"], "blend_flux": c_te["blend_flux"]},
        oracle_arms=ora_arm_te, emulated_arms=emu_arm_te, shear_step=SHEAR_STEP,
    )

    # Evaluate emulated R_gamma on the exact oracle-matched (detected & valid HSM) subset to separate
    # HSM-failure sample weighting from shear-response regression accuracy, plus tile-level SEs for R_total and R_sel.
    emu_arm_on_ora = {
        k: {"e": emu_arm_te[k]["e"], "weight": (np.isfinite(ora_arm_te[k]["e"][:, 0]) & (ora_arm_te[k]["weight"] > 0)).astype(float)}
        for k in emu_arm_te
    }
    emu_on_ora_sr = closure._paired_arm_response(emu_arm_on_ora, SHEAR_STEP)

    stride = 2 * n_arm_per_tile
    rt_ora_tiles, rg_ora_tiles = [], []
    for ti in range(n_arm_tiles):
        sl = slice(ti * stride, (ti + 1) * stride)
        sub = {k: {ck: cv[sl] for ck, cv in v.items()} for k, v in ora_arm_te.items()}
        r_t = closure._paired_arm_response(sub, SHEAR_STEP)
        rt_ora_tiles.append(r_t["R_total"])
        rg_ora_tiles.append(r_t["R_gamma"])
    rt_ora_se = float(np.std(rt_ora_tiles, ddof=1) / math.sqrt(n_arm_tiles))
    rsel_ora_se = float(np.std(np.asarray(rt_ora_tiles) - np.asarray(rg_ora_tiles), ddof=1) / math.sqrt(n_arm_tiles))

    # 5. Held-out curved-sky HEALPix clustered footprint (100 tiles on nside=32, mag < 23.5).
    c_hp, cond_hp, ora_hp = _run_healpix_clustered_holdout(rng, nside=32, lmax=64, n_pix=100, mean_per_tile=40.0)
    cond_emu_hp = {"transfer": model, "e_psf": E_PSF, "selection": {"mag": (None, 23.5)}, **cond_hp}
    lat_hp = emulated.draw_latents(jax.random.key(99), cond_emu_hp, len(c_hp["mag"]), dtype=jnp.float64)
    emu_hp = {k: np.asarray(v) for k, v in emulated.observe(c_hp, cond_emu_hp, lat_hp).items()}
    rep_hp = closure.closure(ora_hp, emu_hp, bins={"mag": mag_edges, "calibration": 10, "ell": 5}, truth=c_hp, nside=32, lmax=64)

    sr = rep_multi["shear_response"]
    aps = rep_hp["angular_power_spectrum"]
    summary = {
        "counts": {
            "train_galaxies": int(len(c_tr["mag"])),
            "train_detected": int(det_tr.sum()),
            "train_hsm_measured": int(ok_sh.sum()),
            "train_shear_arm_matched": int(ok_arm_tr.sum()),
            "test_multi_tile": int(len(c_te["mag"])),
            "test_shear_arm_galaxies": int(len(c_arm_te["mag"])),
            "test_shear_arm_matched": int(sr["n_both_oracle"]),
            "test_healpix_clustered": int(len(c_hp["mag"])),
        },
        "timing_s": {
            "render_train": round(t_render, 2), "fit": round(t_fit, 2), "total": round(time.time() - t0, 2)
        },
        "completeness": {
            "oracle_fraction": round(rep_multi["completeness"]["oracle_fraction"], 4),
            "emulated_fraction": round(rep_multi["completeness"]["emulated_fraction"], 4),
            "max_abs_diff": round(rep_multi["completeness"]["max_abs_diff"], 4),
        },
        "calibration": {
            "auc": round(rep_multi["calibration"]["auc"], 4),
            "ece": round(rep_multi["calibration"]["ece"], 4),
            "brier": round(rep_multi["calibration"]["brier"], 4),
        },
        "residuals": {
            col: {
                "oracle_median": round(r["oracle_median"], 4),
                "emulated_median": round(r["emulated_median"], 4),
                "median_diff": round(r["median_diff"], 4),
                "oracle_width": round(r["oracle_width"], 4),
                "emulated_width": round(r["emulated_width"], 4),
                "width_rel_diff": round(r["width_rel_diff"], 4),
            }
            for col, r in rep_multi["residuals"].items()
        },
        "shear_response": {
            "shear_step": SHEAR_STEP,
            "oracle_R_gamma": round(sr["oracle_R"], 4),
            "oracle_R_gamma_err": round(sr["oracle_R_err"], 4),
            "emulated_R_gamma": round(sr["emulated_R"], 4),
            "emulated_R_gamma_err": round(sr["emulated_R_err"], 4),
            "R_gamma_diff": round(sr["diff"], 4),
            "emulated_R_gamma_on_oracle_matched": round(emu_on_ora_sr["R_gamma"], 4),
            "emulated_R_gamma_on_oracle_matched_err": round(emu_on_ora_sr["R_gamma_err"], 4),
            "oracle_R_total": round(sr["oracle_R_total"], 4),
            "oracle_R_total_err": round(rt_ora_se, 4),
            "emulated_R_total": round(sr["emulated_R_total"], 4),
            "oracle_R_sel": round(sr["oracle_R_sel"], 4),
            "oracle_R_sel_err": round(rsel_ora_se, 4),
            "emulated_R_sel": round(sr["emulated_R_sel"], 4),
        },
        "condition_density_max_abs_diff": {
            k: round(v["max_abs_diff"], 4) for k, v in rep_multi["condition_density"].items()
        },
        "healpix_clustered_mag_lt_23p5": {
            "nside": aps["nside"],
            "oracle_selected_fraction": round(rep_hp["completeness"]["oracle_fraction"], 4),
            "emulated_selected_fraction": round(rep_hp["completeness"]["emulated_fraction"], 4),
            "clustered": aps["clustered"],
            "mean_cl_ratio": round(aps["mean_ratio"], 4),
            "r_corr_min": round(float(np.nanmin(aps["r_corr"])), 4),
            "r_corr_max": round(float(np.nanmax(aps["r_corr"])), 4),
        },
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
