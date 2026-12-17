"""End-to-end synthetic closure test of `narcissus.observe` (`pixels` oracle vs `emulated`).

Renders clustered galaxies across synthetic tiles with varying depth and seeing
using `observe.pixels.observe` (C++ GalSim injection + inverse-variance stack +
`sep` SExtractor + GalSim HSM shapes + `measure.match`), fits a `TransferModel`
(detection, measured photometry/size/SNR, shapes, and paired-arm shear
response), evaluates `observe.emulated.observe` on held-out clustered tiles,
and reports every diagnostic from `observe.closure.closure`.

Run with:
    OMP_NUM_THREADS=2 python scripts/validate_observe_closure.py
"""

from __future__ import annotations

import json
from pathlib import Path
import time

from astropy.io import fits
from astropy.wcs import WCS
import galsim
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.contracts import (
    ExposureMetadata,
    ExposureTable,
    InstrumentConfig,
    Spin2Convention,
)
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
RESULTS_PATH = Path("results/observe_closure_synthetic.json")


def _point_source_depth_5sig(noise_var: float, psf_fwhm: float) -> float:
    """Approximate 5-sigma point-source AB depth for a Gaussian PSF of `psf_fwhm` arcsec."""
    sigma_px = (psf_fwhm / 2.35482) / SCALE_ARCSEC
    n_eff_pix = 4.0 * np.pi * sigma_px**2
    f_5sig_adu = 5.0 * np.sqrt(noise_var * n_eff_pix)
    return float(ZP - 2.5 * np.log10(f_5sig_adu))


def _make_tile_survey(
    tile_id: str,
    *,
    nx: int,
    ny: int,
    ra0: float,
    dec0: float,
    noise_var: float,
    psf_fwhm: float,
    psf_e1: float = 0.015,
    psf_e2: float = -0.01,
) -> tuple[UnionsTileConditions, WCS]:
    scale_deg = SCALE_ARCSEC / 3600.0
    cards = [
        ("NAXIS", 2),
        ("NAXIS1", nx),
        ("NAXIS2", ny),
        ("EQUINOX", 2000.0),
        ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"),
        ("CUNIT1", "deg"),
        ("CRVAL1", ra0),
        ("CRPIX1", 0.5 * (nx + 1)),
        ("CD1_1", -scale_deg),
        ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"),
        ("CUNIT2", "deg"),
        ("CRVAL2", dec0),
        ("CRPIX2", 0.5 * (ny + 1)),
        ("CD2_1", 0.0),
        ("CD2_2", scale_deg),
        ("PHOTZP", ZP),
        ("FSCALE", 1.0),
        ("GAIN", 1.6),
    ]
    hdr_str = fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    corners = wcs.all_pix2world([[0, 0], [nx - 1, 0], [0, ny - 1], [nx - 1, ny - 1]], 0)
    ra_min, ra_max = float(corners[:, 0].min()), float(corners[:, 0].max())
    dec_min, dec_max = float(corners[:, 1].min()), float(corners[:, 1].max())

    psf_sky = galsim.Moffat(beta=3.5, fwhm=psf_fwhm, flux=1.0).shear(g1=psf_e1, g2=psf_e2)
    eff = galsim.Convolve([psf_sky, galsim.Pixel(SCALE_ARCSEC)])
    stamp = eff.drawImage(nx=41, ny=41, scale=SCALE_ARCSEC, method="no_pixel", dtype=np.float64).array
    stamp /= stamp.sum()
    psf_model = PsfExModel(
        basis=stamp[None, :, :],
        poldeg1=0,
        polzero1=0.0,
        polscal1=1.0,
        polzero2=0.0,
        polscal2=1.0,
        psf_samp=1.0,
        accepted=50,
        chi2=1.0,
    )
    exposures = ExposureTable.from_columns(
        {
            "exp_id": np.array([1], dtype=np.int64),
            "ccd_id": np.array([0], dtype=np.int32),
            "band": [BAND_R],
            "ra_min": np.array([ra_min], dtype=np.float64),
            "ra_max": np.array([ra_max], dtype=np.float64),
            "dec_min": np.array([dec_min], dtype=np.float64),
            "dec_max": np.array([dec_max], dtype=np.float64),
            "wcs_header": [hdr_str],
            "naxis1": np.array([nx], dtype=np.int32),
            "naxis2": np.array([ny], dtype=np.int32),
            "pixel_scale": np.array([SCALE_ARCSEC], dtype=np.float32),
            "trim_offset_x": np.array([-float(OVERSCAN_X)], dtype=np.float32),
            "trim_offset_y": np.array([0.0], dtype=np.float32),
            "zeropoint": np.array([ZP], dtype=np.float32),
            "exptime": np.array([300.0], dtype=np.float32),
            "sky_bg": np.array([200.0], dtype=np.float32),
            "noise_var": np.array([noise_var], dtype=np.float32),
            "gain": np.array([1.6], dtype=np.float32),
            "blank_sky_var_ratio": np.array([1.0], dtype=np.float32),
            "saturation_adu": np.array([50000.0], dtype=np.float32),
            "airmass": np.array([1.1], dtype=np.float32),
            "zenith_pa": np.array([0.0], dtype=np.float32),
            "mjd": np.array([59000.0], dtype=np.float64),
            "mask_flags": np.array([0], dtype=np.int32),
            "image_path": [""],
            "weight_path": [""],
            "mask_path": [""],
            "noise_corr_path": [""],
            "amp_gains": [[1.6, 1.6]],
            "gain_is_empirical": np.array([False], dtype=np.bool_),
            "amp_split_x": np.array([nx // 2], dtype=np.int32),
        },
        metadata=ExposureMetadata(spin2=Spin2Convention.IAU, seed_manifest={"shot_noise": 1, "background": 2}, survey="synthetic"),
    )
    psf_field = PsfExField(exposures=exposures, models={(1, 0): psf_model})
    inst = InstrumentConfig(
        name="synthetic_cam", pixel_scale=SCALE_ARCSEC, bands=(BAND_R,), detection_bands=(BAND_R,), edge_buffer_px=0
    )
    survey = UnionsTileConditions(
        tile_id=tile_id,
        tile_header=hdr_str,
        tile_naxis1=nx,
        tile_naxis2=ny,
        tile_center=(ra0, dec0),
        exposure_ids=(1,),
        spin2=Spin2Convention.IAU,
        instrument=inst,
        exposures=exposures,
        psf_true=psf_field,
        psf_model=psf_field,
    )
    return survey, wcs


def _sample_clustered_catalog(
    wcs: WCS,
    nx: int,
    ny: int,
    n_gal: int,
    rng: np.random.Generator,
    *,
    margin: int = 24,
    sigma_ln: float = 0.75,
) -> dict[str, np.ndarray]:
    """Draw a clustered galaxy truth catalogue inside `[margin, nx - margin] x [margin, ny - margin]`."""
    ng = 32
    k1 = np.fft.fftfreq(ng) * ng
    k2 = np.fft.rfftfreq(ng) * ng
    kk = np.hypot(k1[:, None], k2[None, :])
    pk = np.where(kk > 0, (np.maximum(kk, 1.0) / 2.5) ** (-1.5) * np.exp(-0.5 * (kk / 8.0) ** 2), 0.0)
    z_k = (rng.normal(size=kk.shape) + 1j * rng.normal(size=kk.shape)) * np.sqrt(pk)
    field = np.fft.irfft2(z_k, s=(ng, ng))
    field = field / max(float(field.std()), 1e-6)
    dens = np.exp(sigma_ln * field - 0.5 * sigma_ln**2)
    prob = (dens / dens.sum()).ravel()

    cells = rng.choice(ng * ng, size=n_gal, p=prob)
    cy, cx = np.divmod(cells, ng)
    xs = margin + (cx + rng.random(n_gal)) * ((nx - 2 * margin) / ng)
    ys = margin + (cy + rng.random(n_gal)) * ((ny - 2 * margin) / ng)
    ra, dec = wcs.all_pix2world(xs, ys, 0)

    mag = rng.uniform(19.5, 25.0, n_gal)
    hlr = np.clip(rng.lognormal(np.log(0.45), 0.35, n_gal), 0.18, 1.3)
    e1_int = np.clip(rng.normal(0.0, 0.22, n_gal), -0.65, 0.65)
    e2_int = np.clip(rng.normal(0.0, 0.22, n_gal), -0.65, 0.65)
    gamma1 = rng.normal(0.0, 0.05, n_gal)
    gamma2 = rng.normal(0.0, 0.05, n_gal)
    kappa = np.zeros(n_gal)

    cat = {
        "ra": ra.astype(np.float64),
        "dec": dec.astype(np.float64),
        "mag": mag.astype(np.float64),
        "hlr": hlr.astype(np.float64),
        "e1_int": e1_int.astype(np.float64),
        "e2_int": e2_int.astype(np.float64),
        "gamma1": gamma1.astype(np.float64),
        "gamma2": gamma2.astype(np.float64),
        "kappa": kappa.astype(np.float64),
    }
    nb = transfer.neighbour_features(ra, dec, mag, ra, dec, mag, radius_arcsec=5.0, exclude_arcsec=1e-4)
    cat.update({k: v.astype(np.float64) for k, v in nb.items()})
    return cat


def _run_tiles(
    n_tiles: int,
    n_per_tile: int,
    *,
    nx: int,
    seed_offset: int,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, np.ndarray]]:
    truth_parts, cond_parts, ora_parts = [], [], []
    for i in range(n_tiles):
        noise_var = float(rng.uniform(15.0, 75.0))
        psf_fwhm = float(rng.uniform(0.55, 0.90))
        depth = _point_source_depth_5sig(noise_var, psf_fwhm)
        survey, wcs = _make_tile_survey(
            f"tile_{seed_offset}_{i}",
            nx=nx,
            ny=nx,
            ra0=150.0 + 0.1 * i,
            dec0=2.0,
            noise_var=noise_var,
            psf_fwhm=psf_fwhm,
        )
        cat = _sample_clustered_catalog(wcs, nx, nx, n_per_tile, rng)
        c_hat = pixels.observe(cat, {"survey": survey, "band": BAND_R}, seed=seed_offset + i)
        truth_parts.append(cat)
        cond_parts.append(
            {
                "depth": np.full(n_per_tile, depth, dtype=np.float64),
                "psf_fwhm": np.full(n_per_tile, psf_fwhm, dtype=np.float64),
                "psf_e1": np.full(n_per_tile, 0.015, dtype=np.float64),
                "psf_e2": np.full(n_per_tile, -0.01, dtype=np.float64),
            }
        )
        ora_parts.append(c_hat)

    cat_all = {k: np.concatenate([p[k] for p in truth_parts]) for k in truth_parts[0]}
    cond_all = {k: np.concatenate([p[k] for p in cond_parts]) for k in cond_parts[0]}
    ora_all = {k: np.concatenate([p[k] for p in ora_parts]) for k in ora_parts[0]}
    return cat_all, cond_all, ora_all


def _run_shear_arms(n_tiles: int, n_per_tile: int, rng: np.random.Generator):
    """Run paired sheared arms (+-SHEAR_STEP in g1 and g2) with common seeds for `fit_shear_response`."""
    inp_parts, ep_parts, em_parts = [], [], []
    for i in range(n_tiles):
        noise_var = float(rng.uniform(15.0, 75.0))
        psf_fwhm = float(rng.uniform(0.55, 0.90))
        depth = _point_source_depth_5sig(noise_var, psf_fwhm)
        survey, wcs = _make_tile_survey(
            f"arm_{i}", nx=512, ny=512, ra0=160.0 + 0.1 * i, dec0=2.0, noise_var=noise_var, psf_fwhm=psf_fwhm
        )
        base = _sample_clustered_catalog(wcs, 512, 512, n_per_tile, rng)
        arms = {}
        for name, (g1, g2) in (
            ("1p", (SHEAR_STEP, 0.0)),
            ("1m", (-SHEAR_STEP, 0.0)),
            ("2p", (0.0, SHEAR_STEP)),
            ("2m", (0.0, -SHEAR_STEP)),
        ):
            c_arm = {**base, "gamma1": np.full(n_per_tile, g1), "gamma2": np.full(n_per_tile, g2)}
            arms[name] = pixels.observe(c_arm, {"survey": survey, "band": BAND_R}, seed=5000 + i)
        ok = (
            (arms["1p"]["p_det"] > 0.5)
            & (arms["1m"]["p_det"] > 0.5)
            & (arms["2p"]["p_det"] > 0.5)
            & (arms["2m"]["p_det"] > 0.5)
            & np.isfinite(arms["1p"]["e1"])
            & np.isfinite(arms["1m"]["e1"])
            & np.isfinite(arms["2p"]["e2"])
            & np.isfinite(arms["2m"]["e2"])
        )
        inp_parts.append(
            {
                "mag": base["mag"][ok],
                "hlr": base["hlr"][ok],
                "depth": np.full(int(ok.sum()), depth),
                "psf_fwhm": np.full(int(ok.sum()), psf_fwhm),
                "blend_flux": base["blend_flux"][ok],
                "blend_dmag": base["blend_dmag"][ok],
                "blend_dist": base["blend_dist"][ok],
            }
        )
        ep_parts.append(np.column_stack([arms["1p"]["e1"][ok], arms["2p"]["e2"][ok]]))
        em_parts.append(np.column_stack([arms["1m"]["e1"][ok], arms["2m"]["e2"][ok]]))

    inps = {k: np.concatenate([p[k] for p in inp_parts]) for k in inp_parts[0]}
    return inps, np.concatenate(ep_parts), np.concatenate(em_parts)


def main() -> None:
    t0 = time.time()
    rng = np.random.default_rng(2026)

    # 1. Render training tiles (16 tiles x 250 galaxies = 4,000 galaxies) + 4 paired shear-arm tiles.
    c_tr, cond_tr, ora_tr = _run_tiles(16, 250, nx=512, seed_offset=100, rng=rng)
    arm_inp, arm_ep, arm_em = _run_shear_arms(4, 200, rng)
    t_render = time.time() - t0
    print(
        f"Rendered {len(c_tr['mag'])} training galaxies ({int((ora_tr['p_det'] > 0.5).sum())} detected) "
        f"and {len(arm_ep)} paired shear-arm galaxies in {t_render:.1f} s",
        flush=True,
    )

    # 2. Fit TransferModel on the pixel-oracle matched table.
    t_fit0 = time.time()
    in_names = ("mag", "hlr", "depth", "psf_fwhm", "blend_flux", "blend_dmag", "blend_dist")
    inp_tr = {k: jnp.asarray(c_tr[k] if k in c_tr else cond_tr[k], dtype=jnp.float32) for k in in_names}
    det_tr = ora_tr["p_det"] > 0.5
    keys = jax.random.split(jax.random.key(0), 4)

    det_layer = transfer.fit_detection(
        inp_tr, jnp.asarray(det_tr), key=keys[0], hidden=(64, 64), steps=2500, batch_size=1024
    )
    ok_meas = det_tr & np.isfinite(ora_tr["mag"]) & np.isfinite(ora_tr["hlr"]) & np.isfinite(ora_tr["snr"])
    inp_meas = {k: v[ok_meas] for k, v in inp_tr.items()}
    out_meas = {
        "mag": jnp.asarray(ora_tr["mag"][ok_meas], dtype=jnp.float32),
        "hlr": jnp.asarray(ora_tr["hlr"][ok_meas], dtype=jnp.float32),
        "snr": jnp.asarray(ora_tr["snr"][ok_meas], dtype=jnp.float32),
    }
    meas_layer = transfer.fit_measurement(
        inp_meas, out_meas, key=keys[1], n_components=4, hidden=(64, 64), steps=3000, batch_size=1024
    )
    ok_sh = det_tr & np.isfinite(ora_tr["e1"]) & np.isfinite(ora_tr["e2"])
    inp_sh = {k: v[ok_sh] for k, v in inp_tr.items()}
    e_int_tr = jnp.asarray(np.column_stack([c_tr["e1_int"][ok_sh], c_tr["e2_int"][ok_sh]]), dtype=jnp.float32)
    e_psf_tr = jnp.asarray(np.column_stack([cond_tr["psf_e1"][ok_sh], cond_tr["psf_e2"][ok_sh]]), dtype=jnp.float32)
    e_obs_tr = jnp.asarray(np.column_stack([ora_tr["e1"][ok_sh], ora_tr["e2"][ok_sh]]), dtype=jnp.float32)
    shapes_layer = transfer.fit_shapes(
        inp_sh, e_int_tr, e_psf_tr, e_obs_tr, key=keys[2], hidden=(32, 32), steps=2000, batch_size=1024
    )
    arm_inp_j = {k: jnp.asarray(arm_inp[k], dtype=jnp.float32) for k in in_names}
    resp_layer = transfer.fit_shear_response(
        arm_inp_j,
        jnp.asarray(arm_ep, dtype=jnp.float32),
        jnp.asarray(arm_em, dtype=jnp.float32),
        step=SHEAR_STEP,
        key=keys[3],
        hidden=(32, 32),
        steps=1500,
        batch_size=512,
    )
    model = transfer.TransferModel(det_layer, meas_layer, shapes_layer, resp_layer)
    t_fit = time.time() - t_fit0
    print(f"Fitted TransferModel in {t_fit:.1f} s", flush=True)

    # 3. Held-out multi-tile test (6 tiles x 250 = 1,500 galaxies) for completeness, calibration, residuals, shear, depth/seeing.
    c_te, cond_te, ora_te = _run_tiles(6, 250, nx=512, seed_offset=900, rng=rng)
    cond_emu_te = {"transfer": model, **cond_te}
    lat_te = emulated.draw_latents(jax.random.key(77), cond_emu_te, len(c_te["mag"]), dtype=jnp.float64)
    emu_te = {k: np.asarray(v) for k, v in emulated.observe(c_te, cond_emu_te, lat_te).items()}

    mag_edges = np.linspace(19.5, 25.0, 12)
    rep_multi = closure.closure(
        ora_te,
        emu_te,
        bins={"mag": mag_edges, "calibration": 10, "conditions": 6, "ell": 6},
        truth=c_te,
        conditions={"depth": cond_te["depth"], "psf_fwhm": cond_te["psf_fwhm"], "blend_flux": c_te["blend_flux"]},
    )

    # 4. Held-out single large clustered tile (1024 x 1024, 1,200 clustered galaxies) for angular power spectrum closure.
    survey_cl, wcs_cl = _make_tile_survey("clustered_holdout", nx=1024, ny=1024, ra0=155.0, dec0=2.0, noise_var=35.0, psf_fwhm=0.70)
    depth_cl = _point_source_depth_5sig(35.0, 0.70)
    c_cl = _sample_clustered_catalog(wcs_cl, 1024, 1024, 1200, rng, margin=28, sigma_ln=0.85)
    ora_cl = pixels.observe(c_cl, {"survey": survey_cl, "band": BAND_R, "selection": {"mag": (None, 23.5)}}, seed=999)
    cond_emu_cl = {
        "transfer": model,
        "depth": depth_cl,
        "psf_fwhm": 0.70,
        "psf_e1": 0.015,
        "psf_e2": -0.01,
        "selection": {"mag": (None, 23.5)},
    }
    lat_cl = emulated.draw_latents(jax.random.key(88), cond_emu_cl, len(c_cl["mag"]), dtype=jnp.float64)
    emu_cl = {k: np.asarray(v) for k, v in emulated.observe(c_cl, cond_emu_cl, lat_cl).items()}
    rep_cl = closure.closure(ora_cl, emu_cl, bins={"mag": mag_edges, "calibration": 10, "ell": 5}, truth=c_cl, ngrid=32)

    summary = {
        "n_train": int(len(c_tr["mag"])),
        "n_train_detected": int(det_tr.sum()),
        "n_shear_arm_pairs": int(len(arm_ep)),
        "n_test_multi_tile": int(len(c_te["mag"])),
        "n_test_clustered_tile": int(len(c_cl["mag"])),
        "timing_s": {"render_train": t_render, "fit": t_fit, "total": time.time() - t0},
        "multi_tile_closure": rep_multi,
        "clustered_tile_mag_lt_23p5_closure": rep_cl,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Multi-tile held-out closure (1,500 galaxies, varying depth & PSF) ===")
    print(f"Completeness max |diff|: {rep_multi['completeness']['max_abs_diff']:.4f} "
          f"(ora {rep_multi['completeness']['oracle_fraction']:.4f} vs emu {rep_multi['completeness']['emulated_fraction']:.4f})")
    print(f"Calibration: AUC={rep_multi['calibration']['auc']:.4f}, ECE={rep_multi['calibration']['ece']:.4f}, "
          f"Brier={rep_multi['calibration']['brier']:.4f}")
    for col, r in rep_multi["residuals"].items():
        print(f"Residual {col}: median_ora={r['oracle_median']:+.4f}, median_emu={r['emulated_median']:+.4f} "
              f"(diff={r['median_diff']:+.4f}); width_ora={r['oracle_width']:.4f}, width_emu={r['emulated_width']:.4f} "
              f"(rel={r['width_rel_diff']:+.3f})")
    sr = rep_multi["shear_response"]
    print(f"Shear response: R_ora={sr['oracle_R']:.4f} +/- {sr['oracle_R_err']:.4f}, "
          f"R_emu={sr['emulated_R']:.4f} +/- {sr['emulated_R_err']:.4f} (diff={sr['diff']:+.4f})")
    for cname, cd in rep_multi["condition_density"].items():
        print(f"Condition density {cname}: max |diff|={cd['max_abs_diff']:.4f}")
    aps = rep_cl["angular_power_spectrum"]
    print("\n=== Clustered held-out tile (1,200 galaxies, mag < 23.5 selection) ===")
    print(f"Selected fraction: ora={rep_cl['completeness']['oracle_fraction']:.4f}, "
          f"emu={rep_cl['completeness']['emulated_fraction']:.4f}")
    print(f"Angular C_ell: clustered={aps['clustered']}, mean_ratio={aps['mean_ratio']:.3f}, "
          f"ratios={[round(x, 3) if np.isfinite(x) else None for x in aps['ratio']]}, "
          f"r_corr={[round(x, 3) if np.isfinite(x) else None for x in aps['r_corr']]}")


if __name__ == "__main__":
    main()
