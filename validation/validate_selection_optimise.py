"""Selection optimisation through the DES Y6 transfer emulator, with held-out Balrog oracle closure.

Demonstrates end-to-end gradient-based sample-selection optimisation for cosmic shear:
  1. Smooth per-bin sample properties (`narcissus.observe.selection.selected_sample`)
     through `des_y6_metadetect.npz` using exact 3D MDN quadrature (Genz-Cholesky /
     Gauss-Legendre) and exact forward-mode JVPs for magnification and shear selection
     response.
  2. 15-parameter cosmic-shear Fisher forecast (`narcissus.cosmology.spectra.angular_cls`,
     Gaussian covariance, `jax.jacfwd`) marginalised over cosmology, NLA intrinsic
     alignments, redshift shifts, and multiplicative shear biases with selection-dependent
     priors calibrated to DES Y6.
  3. Gradient check comparing `jax.grad` of `sigma(S8)` against brute-force hard-cut
     sampled scans along `mag_i_max`, `s2n_min`, and `T_ratio_min`.
  4. Gradient optimisation (L-BFGS-B) of (a) global cuts `(mag_i_max, s2n_min, T_ratio_min)`
     from two distinct starts, and (b) a 9-parameter smooth per-object weight
     `w(mag_i, s2n, T_ratio)`.
  5. Oracle closure applying every selection as a hard cut / exact weight to the held-out
     DES Y6 Balrog table (`test.npz` + `fiducial_arm_{1p,1m,2p,2m}` + COSMOS2020/spec-z
     redshifts), with delete-one-region jackknife and paired-arm influence-function errors.
  6. Failure demonstration: running the same global-cut optimisation with fixed
     (selection-independent) nuisance priors walks to the faint, low-S/N, small-size edge.

Subcommands (run through Slurm from the repository root):
  prepare     build cached training-sky optimisation population and held-out Balrog oracle
  gradcheck   1D brute-force hard-cut scan vs smooth autodiff gradients
  optimise    global-cut (2 starts), per-object weight, and fixed-prior failure optimisations
  closure     held-out Balrog oracle closure for fiducial, optimised, and failure selections
  plot        draw all study figures in docs/figures/ from validation/results/selection_optimisation.json
  all         run prepare, gradcheck, optimise, closure, plot in order
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import time

import numpy as np

SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/cdaley"))
TRANSFER_WORK = SCRATCH / "narcissus-campaign" / "transfer" / "work"
TRANSFER_STAGED = SCRATCH / "narcissus-campaign" / "transfer" / "staged"
DESY6_STAGED = SCRATCH / "desy6" / "staged"
DESY6_SOM = SCRATCH / "desy6" / "som_outputs"
WORK = SCRATCH / "narcissus-campaign" / "selection-optimise" / "work"

RESULTS = Path("validation/results")
FIGURES = Path("docs/figures")
OUT_JSON = RESULTS / "selection_optimisation.json"

BANDS = "griz"
ZP = 30.0
SOFT_TRUE = 1.0
SOFT_MEAS = 10.0
SHEAR_STEP = 0.01

# DES Y6 cosmic-shear survey constants
DES_AREA_DEG2 = 4031.0
DES_FSKY = DES_AREA_DEG2 / (4.0 * math.pi * (180.0 / math.pi) ** 2)
DES_N_TOTAL_ARCMIN2 = 139_662_173.0 / (DES_AREA_DEG2 * 3600.0)  # 9.624 arcmin^-2
ARCMIN2_PER_SR = (180.0 * 60.0 / math.pi) ** 2

# Redshift histogram grid and multipole bins for Fisher forecast
Z_EDGES = np.linspace(0.0, 2.5, 51)
ELL_EDGES = np.geomspace(30.0, 1500.0, 21)
ELL_CENTERS = np.round(0.5 * (ELL_EDGES[:-1] + ELL_EDGES[1:])).astype(np.int64)
ELL_MODES = np.array(
    [DES_FSKY * float(np.sum(2 * np.arange(int(round(a)), int(round(b))) + 1)) for a, b in zip(ELL_EDGES[:-1], ELL_EDGES[1:])],
    dtype=np.float64,
)

# Selection-dependent nuisance prior coefficients (hand-set, anchored to DES Y6 published
# sigma_dz = [0.012, 0.009, 0.009, 0.025] and sigma_m = [0.006, 0.007, 0.006, 0.012]).
PRIOR_SIGMA_Z0 = 0.008
PRIOR_C_Z = 0.010
PRIOR_M_Z0 = 23.0
PRIOR_DM_Z = 0.75

PRIOR_SIGMA_M0 = 0.003
PRIOR_C_PSF = 0.010    # corresponds to 0.5% PSF size error * (0.5 / T_ratio) * 2
PRIOR_C_SNR = 0.016    # low-S/N noise & blending calibration uncertainty

# Cut domain bounds for constrained optimisation (inside DES Y6 emulator training domain)
CUT_LO = np.array([21.5, 10.02, 0.505], dtype=np.float64)
CUT_HI = np.array([24.7, 50.0, 2.50], dtype=np.float64)
FIDUCIAL_CUT = np.array([24.7, 10.02, 0.505], dtype=np.float64)

N_OPT_POP = 60_000
N_SOM_DRAWS = 8
N_BINS = 4


def _jax():
    import jax

    jax.config.update("jax_enable_x64", True)
    return jax


def _luptitude_np(flux, soft):
    return ZP - 2.5 * np.log10(soft) - 2.5 / np.log(10.0) * np.arcsinh(flux / (2.0 * soft))


def _flux_from_luptitude_np(mag, soft):
    return 2.0 * soft * np.sinh((ZP - 2.5 * np.log10(soft) - mag) * np.log(10.0) / 2.5)


def _key(ra, dec):
    a = np.ascontiguousarray(ra, np.float64).view(np.uint64)
    b = np.ascontiguousarray(dec, np.float64).view(np.uint64)
    return a * np.uint64(0x9E3779B97F4A7C15) ^ (b + np.uint64(0x632BE59BD9B4E019))


def _assign_des_w_grid(s2n, t_ratio, w_grid):
    xc = np.clip(s2n, 10.0, 300.0)
    yc = np.clip(t_ratio, 0.5, 5.0)
    ix = np.minimum((np.log10(xc / 10.0) / (np.log10(30.0) / 20)).astype(np.int64), 19)
    iy = np.minimum((np.log10(yc / 0.5) / (np.log10(10.0) / 20)).astype(np.int64), 19)
    return w_grid[ix, iy]


def _load_wide_som():
    from narcissus.redshift import calibration as rz
    import jax.numpy as jnp

    wsom_code = np.load(DESY6_SOM / "wide_som_des_rec.npy")
    rwg = np.load(DESY6_STAGED / "wide" / "response_and_weight_grids.npz")
    cell_to_bin = np.argmax(rwg["pchat_des_wR"], axis=0).astype(np.int8)
    som = rz.SOM(
        code=jnp.asarray(wsom_code),
        shape=(32, 32),
        center=jnp.zeros(4, dtype=jnp.float32),
        scale=jnp.ones(4, dtype=jnp.float32),
        metric="asinh",
        wrap=False,
    )
    return som, cell_to_bin, rwg["w_grid_20"]


def _assign_som_bins(som, cell_to_bin, flux, flux_err):
    from narcissus.redshift import calibration as rz

    assign_kw = dict(min_error=0.02, ln_scale_sigma=0.4, ln_scale_step=0.03, max_sigma=3.0)
    n = len(flux)
    out = np.empty(n, dtype=np.int8)
    for s in range(0, n, 250_000):
        e = min(s + 250_000, n)
        c, _ = rz.assign_som(
            som,
            np.asarray(flux[s:e], dtype=np.float32),
            errors=np.asarray(flux_err[s:e], dtype=np.float32),
            batch_size=8192,
            **assign_kw,
        )
        out[s:e] = cell_to_bin[np.asarray(c)]
    return out


def _emulate_bin_probs(model, inputs_np, som, cell_to_bin, n_draws=N_SOM_DRAWS, seed=100):
    jax = _jax()
    import jax.numpy as jnp
    from narcissus.observe import transfer

    n = len(inputs_np["mag_i"])
    true_flux = np.stack([_flux_from_luptitude_np(inputs_np[f"mag_{b}"].astype(np.float64), SOFT_TRUE) for b in BANDS], axis=-1)
    true_lup10 = _luptitude_np(true_flux, SOFT_MEAS)
    inp_j = {k: jnp.asarray(inputs_np[k], dtype=jnp.float64) for k in model.measurement.input_names}
    samp_fn = jax.jit(lambda inp, u, z: transfer.sample_measurement(model.measurement, inp, u, z))
    k_out = len(model.measurement.output_names)
    probs = np.zeros((n, N_BINS), dtype=np.float64)
    for d_i in range(n_draws):
        ku, kz = jax.random.split(jax.random.key(seed + d_i))
        u = jax.random.uniform(ku, (n,), dtype=jnp.float64)
        z = jax.random.normal(kz, (n, k_out), dtype=jnp.float64)
        # Chunked sampling for memory safety
        eflux = np.empty((n, 4), dtype=np.float32)
        eferr = np.empty((n, 4), dtype=np.float32)
        for s in range(0, n, 16_384):
            e = min(s + 16_384, n)
            sub_inp = {k: v[s:e] for k, v in inp_j.items()}
            res = samp_fn(sub_inp, u[s:e], z[s:e])
            for bi, b in enumerate(BANDS):
                eflux[s:e, bi] = _flux_from_luptitude_np(true_lup10[s:e, bi] + np.asarray(res[f"dmag_{b}"]), SOFT_MEAS)
                eferr[s:e, bi] = 10.0 ** np.asarray(res[f"log_flux_err_{b}"])
        bins = _assign_som_bins(som, cell_to_bin, eflux, eferr)
        probs[np.arange(n), bins] += 1.0 / n_draws
    return probs


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def prepare() -> None:
    """Build cached training-sky optimisation population and held-out Balrog oracle table."""
    import healpy as hp

    t0 = time.perf_counter()
    WORK.mkdir(parents=True, exist_ok=True)
    _jax()
    from narcissus.observe import transfer

    model = transfer.load(TRANSFER_WORK / "des_y6_metadetect.npz")
    in_names = list(model.detection.input_names)
    som, cell_to_bin, w_grid = _load_wide_som()

    # Load deep-field redshift lookup: prefer spec-z, fall back to COSMOS2020 z_best.
    deep = np.load(DESY6_STAGED / "deep_y3.npz")
    cz = np.load(DESY6_STAGED / "cosmos2020_matched.npz")
    sz = np.load(DESY6_STAGED / "specz_matched.npz")
    z_deep = np.full(len(deep["id"]), np.nan, dtype=np.float64)
    z_deep[cz["deep_idx"]] = cz["z_best"]
    z_deep[sz["deep_idx"]] = sz["z_spec"]
    did = deep["id"].astype(np.int64)
    d_ord = np.argsort(did)
    did_s = did[d_ord]
    z_deep_s = z_deep[d_ord]

    # Index fiducial_injections once for exact (ra, dec) -> deep id & N_inj lookup.
    inj_ra = np.load(TRANSFER_STAGED / "fiducial_injections" / "ra.npy", mmap_mode="r")
    inj_dec = np.load(TRANSFER_STAGED / "fiducial_injections" / "dec.npy", mmap_mode="r")
    inj_id = np.load(TRANSFER_STAGED / "fiducial_injections" / "id.npy", mmap_mode="r")
    uid, cnt = np.unique(np.asarray(inj_id), return_counts=True)
    print(f"Loaded deep redshifts and {len(uid):,} unique injection IDs ({time.perf_counter()-t0:.1f}s)", flush=True)

    k_inj = _key(np.asarray(inj_ra), np.asarray(inj_dec))
    ord_inj = np.argsort(k_inj)
    ks_inj = k_inj[ord_inj]
    inj_id_arr = np.asarray(inj_id)
    del k_inj

    def match_z_and_weight(ra, dec):
        kt = _key(ra, dec)
        pos = np.clip(np.searchsorted(ks_inj, kt), 0, len(ks_inj) - 1)
        ok = ks_inj[pos] == kt
        idx = ord_inj[pos]
        ids = np.where(ok, inj_id_arr[idx], -1).astype(np.int64)
        pu = np.clip(np.searchsorted(uid, ids), 0, len(uid) - 1)
        ninj = np.where(uid[pu] == ids, cnt[pu], 1).astype(np.float64)
        pd = np.clip(np.searchsorted(did_s, ids), 0, len(did_s) - 1)
        has_d = ok & (did_s[pd] == ids)
        z = np.where(has_d, z_deep_s[pd], np.nan)
        return z, 1.0 / ninj, kt

    # 1. Held-out Balrog oracle from test.npz (disjoint 20% sky regions).
    te = np.load(TRANSFER_WORK / "test.npz")
    z_te, w_te, kt_te = match_z_and_weight(te["ra"], te["dec"])
    keep_te = np.isfinite(z_te) & (z_te > 0.0) & (z_te < Z_EDGES[-1])
    rows_te = np.flatnonzero(keep_te)
    print(f"test.npz redshift-matched: {len(rows_te):,} / {len(z_te):,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    det_full = te["detected"]
    det_map = np.full(len(det_full), -1, dtype=np.int64)
    det_map[np.flatnonzero(det_full)] = np.arange(det_full.sum(), dtype=np.int64)
    det_te = det_full[rows_te]
    dpos = det_map[rows_te[det_te]]

    n_ora = len(rows_te)
    meas_mag_i = np.full(n_ora, np.nan, dtype=np.float32)
    meas_s2n = np.full(n_ora, np.nan, dtype=np.float32)
    meas_tr = np.full(n_ora, np.nan, dtype=np.float32)
    e_obs = np.full((n_ora, 2), np.nan, dtype=np.float32)
    som_bin = np.full(n_ora, -1, dtype=np.int8)
    w_des = np.full(n_ora, np.nan, dtype=np.float32)

    # Assign true-photometry fallback SOM bin for all rows (used only for the ~4% of sheared-arm
    # detections that crossed the detection threshold and are absent from the noshear catalogue).
    true_flux_ora = np.stack(
        [_flux_from_luptitude_np(te[f"mag_{b}"][rows_te].astype(np.float64), SOFT_TRUE) for b in BANDS], axis=-1
    ).astype(np.float32)
    med_ferr = np.broadcast_to(
        np.median(np.stack([10.0 ** te[f"out_log_flux_err_{b}"][dpos] for b in BANDS], axis=-1), axis=0).astype(np.float32),
        true_flux_ora.shape,
    )
    arm_bin = _assign_som_bins(som, cell_to_bin, true_flux_ora, med_ferr)

    o_flux = te["meas_flux"][dpos].astype(np.float32)
    o_ferr = np.stack([10.0 ** te[f"out_log_flux_err_{b}"][dpos] for b in BANDS], axis=-1).astype(np.float32)
    meas_mag_i[det_te] = _luptitude_np(o_flux[:, 2].astype(np.float64), SOFT_TRUE).astype(np.float32)
    meas_s2n[det_te] = te["meas_s2n"][dpos]
    meas_tr[det_te] = te["meas_T_ratio"][dpos]
    e_obs[det_te] = te["e_obs"][dpos]
    som_bin[det_te] = _assign_som_bins(som, cell_to_bin, o_flux, o_ferr)
    arm_bin[det_te] = som_bin[det_te]
    w_des[det_te] = _assign_des_w_grid(meas_s2n[det_te], meas_tr[det_te], w_grid).astype(np.float32)

    # Match all 4 sheared arms for exact metadetect R_gamma & R_sel on held-out oracle.
    kt_ora = kt_te[rows_te]
    arm_arrays = {}
    for arm in ("1p", "1m", "2p", "2m"):
        ad = TRANSFER_STAGED / f"fiducial_arm_{arm}"
        ka = _key(np.asarray(np.load(ad / "ra.npy", mmap_mode="r")), np.asarray(np.load(ad / "dec.npy", mmap_mode="r")))
        oa = np.argsort(ka)
        kas = ka[oa]
        pa = np.clip(np.searchsorted(kas, kt_ora), 0, len(kas) - 1)
        ma = kas[pa] == kt_ora
        ia = oa[pa[ma]]
        comp = 0 if arm[0] == "1" else 1
        g_a = np.full(n_ora, np.nan, dtype=np.float32)
        s_a = np.full(n_ora, np.nan, dtype=np.float32)
        t_a = np.full(n_ora, np.nan, dtype=np.float32)
        g_a[ma] = np.asarray(np.load(ad / "g.npy", mmap_mode="r"))[ia, comp]
        s_a[ma] = np.asarray(np.load(ad / "s2n.npy", mmap_mode="r"))[ia]
        t_a[ma] = np.asarray(np.load(ad / "T_ratio.npy", mmap_mode="r"))[ia]
        arm_arrays[f"arm_{arm}_g"] = g_a
        arm_arrays[f"arm_{arm}_s2n"] = s_a
        arm_arrays[f"arm_{arm}_tr"] = t_a
        del ka, oa, kas
        print(f"  matched arm {arm}: {ma.sum():,} rows ({time.perf_counter()-t0:.1f}s)", flush=True)

    region = hp.ang2pix(16, te["ra"][rows_te], te["dec"][rows_te], lonlat=True).astype(np.int32)
    np.savez(
        WORK / "oracle_test.npz",
        z=z_te[rows_te].astype(np.float32),
        pop_weight=w_te[rows_te].astype(np.float64),
        detected=det_te,
        meas_mag_i=meas_mag_i,
        true_mag_i=te["mag_i"][rows_te].astype(np.float32),
        meas_s2n=meas_s2n,
        meas_T_ratio=meas_tr,
        e_obs=e_obs,
        som_bin=som_bin,
        arm_bin=arm_bin,
        w_des=w_des,
        region=region,
        **arm_arrays,
    )
    print(f"Saved oracle_test.npz ({n_ora:,} rows, {len(np.unique(region))} sky regions) ({time.perf_counter()-t0:.1f}s)", flush=True)

    # Also save a 60k held-out emulator population for direct same-sky emulator vs oracle check.
    rng = np.random.default_rng(2026)
    sub_te = np.sort(rng.choice(rows_te, N_OPT_POP, replace=False))
    inp_te_sub = {k: te[k][sub_te].astype(np.float32) for k in in_names}
    bp_te = _emulate_bin_probs(model, inp_te_sub, som, cell_to_bin, n_draws=N_SOM_DRAWS, seed=300)
    np.savez(
        WORK / "emu_test_pop.npz",
        z=z_te[sub_te].astype(np.float32),
        pop_weight=w_te[sub_te].astype(np.float64),
        bin_prob=bp_te.astype(np.float32),
        **inp_te_sub,
    )
    print(f"Saved emu_test_pop.npz ({N_OPT_POP:,} rows) ({time.perf_counter()-t0:.1f}s)", flush=True)
    del te

    # 2. Training-sky optimisation population from train.npz (completely disjoint from held-out sky).
    tr = np.load(TRANSFER_WORK / "train.npz")
    # Subsample 2M rows of train.npz first for fast matching, then pick N_OPT_POP redshift-matched rows.
    sub_tr_cand = np.sort(rng.choice(len(tr["ra"]), 2_000_000, replace=False))
    z_tr, w_tr, _ = match_z_and_weight(tr["ra"][sub_tr_cand], tr["dec"][sub_tr_cand])
    ok_tr = np.isfinite(z_tr) & (z_tr > 0.0) & (z_tr < Z_EDGES[-1])
    pick = np.sort(rng.choice(np.flatnonzero(ok_tr), N_OPT_POP, replace=False))
    rows_tr = sub_tr_cand[pick]
    inp_tr = {k: tr[k][rows_tr].astype(np.float32) for k in in_names}
    bp_tr = _emulate_bin_probs(model, inp_tr, som, cell_to_bin, n_draws=N_SOM_DRAWS, seed=100)

    # Calibrate density_scale so DES Y6 fiducial cuts match DES Y6's 9.624 arcmin^-2 total density.
    import jax.numpy as jnp
    from narcissus.observe import selection

    pop_tr = {**inp_tr, "z": z_tr[pick].astype(np.float32), "pop_weight": w_tr[pick], "bin_prob": bp_tr}
    cond_cal = _make_cut_cond(density_scale=1.0, n_quad=4)
    fid_sample = selection.selected_sample(jnp.asarray(FIDUCIAL_CUT, dtype=jnp.float64), model, pop_tr, cond_cal)
    fid_frac_tot = float(jnp.sum(fid_sample["fraction"]))
    density_scale = DES_N_TOTAL_ARCMIN2 / fid_frac_tot

    np.savez(
        WORK / "opt_pop.npz",
        z=z_tr[pick].astype(np.float32),
        pop_weight=w_tr[pick].astype(np.float64),
        bin_prob=bp_tr.astype(np.float32),
        density_scale=np.asarray(density_scale, dtype=np.float64),
        **inp_tr,
    )
    print(f"Saved opt_pop.npz ({N_OPT_POP:,} rows, fid_frac={fid_frac_tot:.5f}, density_scale={density_scale:.3f} arcmin^-2) "
          f"({time.perf_counter()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# Model, cuts, per-object weight, priors, and Fisher forecast
# ---------------------------------------------------------------------------


def _lup10_from_mag1_jax(mag1):
    import jax.numpy as jnp

    flux = 2.0 * SOFT_TRUE * jnp.sinh((ZP - 2.5 * math.log10(SOFT_TRUE) - mag1) * math.log(10.0) / 2.5)
    return ZP - 2.5 * math.log10(SOFT_MEAS) - 2.5 / math.log(10.0) * jnp.arcsinh(flux / (2.0 * SOFT_MEAS))


def _mag1_from_lup10_jax(lup10):
    import jax.numpy as jnp

    lup_safe = jnp.clip(lup10, 10.0, 40.0)
    flux = 2.0 * SOFT_MEAS * jnp.sinh((ZP - 2.5 * math.log10(SOFT_MEAS) - lup_safe) * math.log(10.0) / 2.5)
    return ZP - 2.5 * math.log10(SOFT_TRUE) - 2.5 / math.log(10.0) * jnp.arcsinh(flux / (2.0 * SOFT_TRUE))


def _meas_observables_jax(y, inp):
    import jax.numpy as jnp

    true_lup10_i = _lup10_from_mag1_jax(inp["mag_i"])[:, None, None]
    mag_i = _mag1_from_lup10_jax(true_lup10_i + y["dmag_i"])
    s2n = 10.0 + 10.0 ** jnp.clip(y["log_s2n"], -5.0, 5.0)
    t_ratio = 0.5 + 10.0 ** jnp.clip(y["log_T_ratio"], -5.0, 3.0)
    return mag_i, s2n, t_ratio


def _summary_fn(y, inp):
    import jax.numpy as jnp

    mag_i, s2n, t_ratio = _meas_observables_jax(y, inp)
    return {
        "faint_cost": jnp.exp(jnp.clip((mag_i - PRIOR_M_Z0) / PRIOR_DM_Z, -10.0, 6.0)),
        "inv_s2n": 10.0 / s2n,
        "inv_T_ratio": 0.5 / t_ratio,
        "mean_mag_i": mag_i,
    }


def _cuts_fn(phi, inp):
    """Map `phi = [mag_i_max, s2n_min, T_ratio_min]` to MDN output bounds."""
    import jax.numpy as jnp

    mag_max, s2n_min, tr_min = phi[0], phi[1], phi[2]
    dmag_hi = _lup10_from_mag1_jax(mag_max) - _lup10_from_mag1_jax(inp["mag_i"])
    s2n_lo = jnp.log10(jnp.maximum(s2n_min - 10.0, 1e-4))
    tr_lo = jnp.log10(jnp.maximum(tr_min - 0.5, 1e-4))
    return {
        "dmag_i": (None, dmag_hi),
        "log_s2n": (s2n_lo, None),
        "log_T_ratio": (tr_lo, None),
    }


def _weight_poly_fn(y, phi, inp):
    """Smooth positive 9-parameter quadratic log-weight in `(mag_i, log10(s2n), log10(T_ratio))`."""
    import jax.numpy as jnp

    mag_i, s2n, t_ratio = _meas_observables_jax(y, inp)
    u1 = (mag_i - 23.0) / 1.0
    u2 = jnp.log10(s2n / 20.0)
    u3 = jnp.log10(t_ratio)
    log_w = (
        phi[0] * u1
        + phi[1] * u2
        + phi[2] * u3
        + phi[3] * u1 * u1
        + phi[4] * u2 * u2
        + phi[5] * u3 * u3
        + phi[6] * u1 * u2
        + phi[7] * u1 * u3
        + phi[8] * u2 * u3
    )
    return jnp.exp(6.0 * jnp.tanh(log_w / 6.0))


def _weight_poly_np(mag_i, s2n, t_ratio, phi):
    u1 = (mag_i - 23.0) / 1.0
    u2 = np.log10(np.maximum(s2n, 10.001) / 20.0)
    u3 = np.log10(np.maximum(t_ratio, 0.501))
    log_w = (
        phi[0] * u1
        + phi[1] * u2
        + phi[2] * u3
        + phi[3] * u1 * u1
        + phi[4] * u2 * u2
        + phi[5] * u3 * u3
        + phi[6] * u1 * u2
        + phi[7] * u1 * u3
        + phi[8] * u2 * u3
    )
    return np.exp(6.0 * np.tanh(log_w / 6.0))


def _make_cut_cond(density_scale: float, *, n_quad: int = 4, chunk_size: int = 4096):
    import jax.numpy as jnp

    return {
        "z_edges": jnp.asarray(Z_EDGES, dtype=jnp.float64),
        "density_scale": jnp.asarray(density_scale, dtype=jnp.float64),
        "cuts_fn": _cuts_fn,
        "summary_fn": _summary_fn,
        "outputs": ("dmag_i", "log_s2n", "log_T_ratio"),
        "n_quad": n_quad,
        "chunk_size": chunk_size,
    }


def _make_weight_cond(density_scale: float, *, n_quad: int = 4, chunk_size: int = 4096):
    import jax.numpy as jnp

    fid_cut = jnp.asarray(FIDUCIAL_CUT, dtype=jnp.float64)
    return {
        "z_edges": jnp.asarray(Z_EDGES, dtype=jnp.float64),
        "density_scale": jnp.asarray(density_scale, dtype=jnp.float64),
        "cuts_fn": lambda _phi, inp: _cuts_fn(fid_cut, inp),
        "weight_fn": _weight_poly_fn,
        "summary_fn": _summary_fn,
        "outputs": ("dmag_i", "log_s2n", "log_T_ratio"),
        "n_quad": n_quad,
        "chunk_size": chunk_size,
    }


def _prior_widths(moments):
    import jax.numpy as jnp

    sig_dz = jnp.sqrt(PRIOR_SIGMA_Z0**2 + (PRIOR_C_Z * moments["faint_cost"]) ** 2)
    sig_m = jnp.sqrt(
        PRIOR_SIGMA_M0**2
        + (PRIOR_C_PSF * moments["inv_T_ratio"]) ** 2
        + (PRIOR_C_SNR * moments["inv_s2n"]) ** 2
    )
    return sig_dz, sig_m


def _make_fisher_fn():
    """Return `fisher_sigma_s8(nz, n_eff, sigma_e, R_total, sig_dz, sig_m) -> scalar`."""
    import jax
    import jax.numpy as jnp
    from narcissus.cosmology import spectra, theory

    z_mid = jnp.asarray(0.5 * (Z_EDGES[:-1] + Z_EDGES[1:]), dtype=jnp.float64)
    ii, jj = np.triu_indices(N_BINS)
    n_modes = jnp.asarray(ELL_MODES, dtype=jnp.float64)
    theta0 = jnp.array(
        [0.785, 0.30, 0.69, 0.965, 0.048, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=jnp.float64,
    )
    cosmo_prior = jnp.array([1e4, 1e4, 0.05, 0.05, 0.005, 2.0, 3.0], dtype=jnp.float64)

    def fisher_sigma_s8(nz, n_eff, sigma_e, r_total, sig_dz, sig_m):
        noise_b = (sigma_e / jnp.maximum(r_total, 1e-4)) ** 2 / (jnp.maximum(n_eff, 1e-6) * ARCMIN2_PER_SR)

        def data_vec(theta):
            s8, om, h, ns, ob, a_ia, eta_ia = (
                theta[0], theta[1], theta[2], theta[3], theta[4], theta[5], theta[6]
            )
            dz = theta[7:11]
            m = theta[11:15]
            cosmo = theory.Cosmology(
                omega_m=om, omega_b=ob, h=h, n_s=ns, sigma_8=s8 / jnp.sqrt(om / 0.3), A_s=None, m_nu=0.06
            )
            nz_s = spectra.shift_stretch_nz(z_mid, nz, shift=dz)
            cl = spectra.angular_cls(
                cosmo,
                [spectra.WeakLensing(z_mid, nz_s, a1=a_ia, eta1=eta_ia)],
                ELL_CENTERS,
                theory.nonlinear_matter_power,
                ell_limber=-1,
            )
            scale = (1.0 + m)[:, None] * (1.0 + m)[None, :]
            return (cl * scale[:, :, None])[ii, jj, :]

        cl0 = data_vec(theta0)
        J = jax.jacfwd(data_vec)(theta0)
        c_tot = (
            jnp.zeros((N_BINS, N_BINS, len(ELL_CENTERS)), dtype=jnp.float64)
            .at[ii, jj, :]
            .set(cl0)
            .at[jj, ii, :]
            .set(cl0)
        )
        c_tot = c_tot + jnp.diag(noise_b)[:, :, None]
        cov = (
            c_tot[ii[:, None], ii[None, :]] * c_tot[jj[:, None], jj[None, :]]
            + c_tot[ii[:, None], jj[None, :]] * c_tot[jj[:, None], ii[None, :]]
        ) / n_modes[None, None, :]

        def one_ell(j_l, c_l):
            return j_l.T @ jnp.linalg.solve(c_l, j_l)

        F = jnp.sum(jax.vmap(one_ell, in_axes=(1, 2))(J, cov), axis=0)
        prior_sig = jnp.concatenate([cosmo_prior, sig_dz, sig_m])
        F = F + jnp.diag(1.0 / prior_sig**2)
        return jnp.sqrt(jnp.linalg.inv(F)[0, 0])

    return fisher_sigma_s8


def _load_pop(path: Path):
    import jax.numpy as jnp

    d = np.load(path)
    pop = {k: jnp.asarray(d[k], dtype=jnp.float64) for k in d.files if k != "density_scale"}
    ds = float(d["density_scale"]) if "density_scale" in d.files else None
    return pop, ds


def _load_results() -> dict:
    if OUT_JSON.exists():
        return json.loads(OUT_JSON.read_text())
    return {}


def _save_results(res: dict) -> None:
    RESULTS.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(res, indent=2))


# ---------------------------------------------------------------------------
# gradcheck: brute-force hard-cut scan vs smooth autodiff gradients
# ---------------------------------------------------------------------------


def _ensure_density_scale(model, pop, density_scale):
    import jax.numpy as jnp
    from narcissus.observe import selection

    if density_scale is not None and math.isfinite(density_scale) and density_scale > 0.0:
        return density_scale
    cond_cal = _make_cut_cond(density_scale=1.0, n_quad=4)
    cond_cal["cache"] = selection.prepare_sample_cache(model, pop, cond_cal)
    fid_sample = selection.selected_sample(jnp.asarray(FIDUCIAL_CUT, dtype=jnp.float64), model, pop, cond_cal)
    fid_frac = float(jnp.sum(fid_sample["fraction"]))
    return DES_N_TOTAL_ARCMIN2 / fid_frac


def gradcheck() -> None:
    """Compare smooth `selected_sample` + `jax.grad` against hard-cut sampled scans."""
    t0 = time.perf_counter()
    jax = _jax()
    import jax.numpy as jnp
    from narcissus.observe import selection, transfer

    model = transfer.load(TRANSFER_WORK / "des_y6_metadetect.npz")
    pop, density_scale = _load_pop(WORK / "opt_pop.npz")
    density_scale = _ensure_density_scale(model, pop, density_scale)
    # Use 20k objects for fast 32-draw Monte Carlo hard-cut scanning, exact same subset for smooth check.
    n_sub = 20_000
    pop_s = {k: v[:n_sub] for k, v in pop.items()}
    cond = _make_cut_cond(density_scale, n_quad=4, chunk_size=4096)
    cond["cache"] = selection.prepare_sample_cache(model, pop_s, cond)
    fisher_fn = _make_fisher_fn()

    def smooth_obj(phi):
        s = selection.selected_sample(phi, model, pop_s, cond)
        sig_dz, sig_m = _prior_widths(s["moments"])
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m)

    smooth_vg = jax.jit(jax.value_and_grad(smooth_obj))
    fisher_jit = jax.jit(fisher_fn)

    # Pre-draw 32 hard-cut realizations (detection + measurement) on pop_s!
    n_draws = 32
    inp_s = {k: pop_s[k] for k in model.detection.input_names}
    p_det = np.asarray(transfer.detection_probability(model.detection, inp_s))
    xr = (transfer._stack(inp_s, model.response.input_names) - model.response.mean) / model.response.scale
    r_obj = np.asarray(transfer._mlp(model.response.params, xr)[:, 0])
    xsh = (transfer._stack(inp_s, model.shapes.input_names) - model.shapes.mean) / model.shapes.scale
    a_obj, _, log_sig = transfer._shape_coefficients(model.shapes.params, xsh)
    e_abs = np.asarray(inp_s["e_abs"])
    var_e_obj = 0.5 * (np.asarray(a_obj) ** 2) * (e_abs**2) + np.exp(np.asarray(log_sig)) ** 2
    true_lup10_i = np.asarray(_lup10_from_mag1_jax(inp_s["mag_i"]))
    w_pop = np.asarray(pop_s["pop_weight"])
    w_pop_tot = float(w_pop.sum())
    bp = np.asarray(pop_s["bin_prob"])
    z_np = np.asarray(pop_s["z"])
    z_idx = np.clip(np.searchsorted(Z_EDGES, z_np, side="right") - 1, 0, len(Z_EDGES) - 2)
    dz = np.diff(Z_EDGES)

    # Also evaluate smooth R_sel on the same subset to supply consistent R_sel in hard-cut scan
    # (and verify smooth vs hard-cut counts, sigma_e, nz, R_gamma, moments, and sigma(S8)).
    samp_fn = jax.jit(lambda u, z: transfer.sample_measurement(model.measurement, inp_s, u, z))
    k_out = len(model.measurement.output_names)
    draws_det = np.empty((n_draws, n_sub), dtype=bool)
    draws_mag = np.empty((n_draws, n_sub), dtype=np.float32)
    draws_s2n = np.empty((n_draws, n_sub), dtype=np.float32)
    draws_tr = np.empty((n_draws, n_sub), dtype=np.float32)
    for d_i in range(n_draws):
        kd, ku, kz = jax.random.split(jax.random.key(500 + d_i), 3)
        draws_det[d_i] = np.asarray(jax.random.uniform(kd, (n_sub,), dtype=jnp.float64)) < p_det
        s_m = samp_fn(
            jax.random.uniform(ku, (n_sub,), dtype=jnp.float64),
            jax.random.normal(kz, (n_sub, k_out), dtype=jnp.float64),
        )
        draws_mag[d_i] = np.asarray(_mag1_from_lup10_jax(true_lup10_i + np.asarray(s_m["dmag_i"])), dtype=np.float32)
        draws_s2n[d_i] = (10.0 + 10.0 ** np.clip(np.asarray(s_m["log_s2n"]), -5.0, 5.0)).astype(np.float32)
        draws_tr[d_i] = (0.5 + 10.0 ** np.clip(np.asarray(s_m["log_T_ratio"]), -5.0, 3.0)).astype(np.float32)
    print(f"Prepared {n_draws} hard-cut draws on {n_sub:,} objects ({time.perf_counter()-t0:.1f}s)", flush=True)

    def hard_eval(phi_np, r_sel_ref):
        m_max, s_min, t_min = phi_np
        vals = np.empty(n_draws, dtype=np.float64)
        for d_i in range(n_draws):
            keep = draws_det[d_i] & (draws_mag[d_i] <= m_max) & (draws_s2n[d_i] >= s_min) & (draws_tr[d_i] >= t_min)
            w_k = np.where(keep, w_pop, 0.0)
            wb = w_k[:, None] * bp
            s1 = wb.sum(axis=0)
            n_eff = density_scale * s1 / w_pop_tot
            sig_e = np.sqrt((wb * var_e_obj[:, None]).sum(axis=0) / np.maximum(s1, 1e-30))
            r_g = (wb * r_obj[:, None]).sum(axis=0) / np.maximum(s1, 1e-30)
            r_tot = r_g + r_sel_ref
            nz = np.zeros((N_BINS, len(Z_EDGES) - 1), dtype=np.float64)
            w_nz = wb * r_obj[:, None]
            for b in range(N_BINS):
                nz[b] = np.bincount(z_idx, weights=w_nz[:, b], minlength=len(Z_EDGES) - 1)
            nz /= np.maximum((nz * dz[None, :]).sum(axis=-1, keepdims=True), 1e-30)
            faint = (wb * np.exp(np.clip((draws_mag[d_i] - PRIOR_M_Z0) / PRIOR_DM_Z, -10.0, 6.0))[:, None]).sum(axis=0) / np.maximum(s1, 1e-30)
            inv_s = (wb * (10.0 / draws_s2n[d_i])[:, None]).sum(axis=0) / np.maximum(s1, 1e-30)
            inv_t = (wb * (0.5 / draws_tr[d_i])[:, None]).sum(axis=0) / np.maximum(s1, 1e-30)
            sig_dz = np.sqrt(PRIOR_SIGMA_Z0**2 + (PRIOR_C_Z * faint) ** 2)
            sig_m = np.sqrt(PRIOR_SIGMA_M0**2 + (PRIOR_C_PSF * inv_t) ** 2 + (PRIOR_C_SNR * inv_s) ** 2)
            vals[d_i] = float(
                fisher_jit(
                    jnp.asarray(nz), jnp.asarray(n_eff), jnp.asarray(sig_e), jnp.asarray(r_tot),
                    jnp.asarray(sig_dz), jnp.asarray(sig_m),
                )
            )
        return vals

    base_phi = np.array([23.6, 14.0, 0.75], dtype=np.float64)
    scans = {
        "mag_i_max": (0, np.linspace(22.6, 24.6, 11)),
        "s2n_min": (1, np.linspace(10.5, 28.5, 10)),
        "T_ratio_min": (2, np.linspace(0.55, 1.45, 10)),
    }
    sample_jit = jax.jit(lambda p: selection.selected_sample(p, model, pop_s, cond))
    gc_out = {"n_objects": n_sub, "n_draws": n_draws, "base_phi": base_phi.tolist(), "scans": {}}
    for name, (axis, grid) in scans.items():
        sm_vals, sm_grads, hc_mean, hc_err, hc_draws_all = [], [], [], [], []
        for x in grid:
            p = base_phi.copy()
            p[axis] = float(x)
            pj = jnp.asarray(p, dtype=jnp.float64)
            v, g = smooth_vg(pj)
            r_sel_ref = np.asarray(sample_jit(pj)["R_sel"])
            hd = hard_eval(p, r_sel_ref)
            sm_vals.append(float(v))
            sm_grads.append(float(g[axis]))
            hc_mean.append(float(hd.mean()))
            hc_err.append(float(hd.std(ddof=1) / math.sqrt(n_draws)))
            hc_draws_all.append(hd)
        hc_draws_all = np.asarray(hc_draws_all)  # (G, D)
        # Central finite-difference slope across adjacent grid points with CRN errors!
        fd_x, fd_slope, fd_err, ad_mid = [], [], [], []
        for i in range(1, len(grid) - 1):
            dx = float(grid[i + 1] - grid[i - 1])
            diffs = (hc_draws_all[i + 1] - hc_draws_all[i - 1]) / dx
            fd_x.append(float(grid[i]))
            fd_slope.append(float(diffs.mean()))
            fd_err.append(float(diffs.std(ddof=1) / math.sqrt(n_draws)))
            ad_mid.append(sm_grads[i])
        max_pull = float(np.max(np.abs(np.asarray(ad_mid) - np.asarray(fd_slope)) / np.maximum(np.asarray(fd_err), 1e-12)))
        rel_l2 = float(np.linalg.norm(np.asarray(ad_mid) - np.asarray(fd_slope)) / max(np.linalg.norm(np.asarray(ad_mid)), 1e-12))
        gc_out["scans"][name] = {
            "grid": grid.tolist(),
            "smooth_sigma_s8": sm_vals,
            "smooth_grad": sm_grads,
            "hard_mean": hc_mean,
            "hard_err": hc_err,
            "fd_x": fd_x,
            "fd_slope": fd_slope,
            "fd_err": fd_err,
            "max_pull_sigma": max_pull,
            "rel_l2_grad_diff": rel_l2,
        }
        print(f"  gradcheck {name}: rel_l2={rel_l2:.4f}, max_pull={max_pull:.2f} sigma, "
              f"sigma(S8) range=[{min(sm_vals):.5f}, {max(sm_vals):.5f}]", flush=True)

    res = _load_results()
    res["gradcheck"] = gc_out
    _save_results(res)
    print(f"gradcheck done ({time.perf_counter()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# optimise: global cuts (selection-dependent & fixed priors) + per-object weights
# ---------------------------------------------------------------------------


def _phi_from_u(u):
    import jax
    import jax.numpy as jnp

    lo = jnp.asarray(CUT_LO, dtype=jnp.float64)
    hi = jnp.asarray(CUT_HI, dtype=jnp.float64)
    return lo + (hi - lo) * jax.nn.sigmoid(u)


def _u_from_phi(phi_np):
    t = np.clip((phi_np - CUT_LO) / (CUT_HI - CUT_LO), 1e-4, 1.0 - 1e-4)
    return np.log(t / (1.0 - t))


def _sample_summary_dict(s, sig_dz, sig_m, sigma_s8):
    z_mid = np.asarray(s["z_mid"])
    dz = np.diff(Z_EDGES)
    nz = np.asarray(s["nz"])
    z_mean = (nz * z_mid[None, :] * dz[None, :]).sum(axis=-1)
    return {
        "sigma_s8": float(sigma_s8),
        "n_eff": np.asarray(s["n_eff"]).tolist(),
        "n_eff_total": float(np.sum(s["n_eff"])),
        "sigma_e": np.asarray(s["sigma_e"]).tolist(),
        "z_mean": z_mean.tolist(),
        "nz": nz.tolist(),
        "R_gamma": np.asarray(s["R_gamma"]).tolist(),
        "R_sel": np.asarray(s["R_sel"]).tolist(),
        "R_total": np.asarray(s["R_total"]).tolist(),
        "magnification_slope": np.asarray(s["magnification_slope"]).tolist(),
        "sigma_dz": np.asarray(sig_dz).tolist(),
        "sigma_m": np.asarray(sig_m).tolist(),
        "mean_mag_i": np.asarray(s["moments"]["mean_mag_i"]).tolist(),
    }


def optimise() -> None:
    """Run global-cut (two starts), per-object weight, and fixed-prior failure optimisations."""
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    jax = _jax()
    import jax.numpy as jnp
    from narcissus.observe import selection, transfer

    model = transfer.load(TRANSFER_WORK / "des_y6_metadetect.npz")
    pop, density_scale = _load_pop(WORK / "opt_pop.npz")
    density_scale = _ensure_density_scale(model, pop, density_scale)
    cond_cut = _make_cut_cond(density_scale, n_quad=4, chunk_size=4096)
    cache_opt = selection.prepare_sample_cache(model, pop, cond_cut)
    cond_cut["cache"] = cache_opt
    cond_w = _make_weight_cond(density_scale, n_quad=4, chunk_size=4096)
    cond_w["cache"] = cache_opt
    fisher_fn = _make_fisher_fn()

    sample_cut_jit = jax.jit(lambda phi: selection.selected_sample(phi, model, pop, cond_cut))
    sample_w_jit = jax.jit(lambda phi: selection.selected_sample(phi, model, pop, cond_w))
    fisher_jit = jax.jit(fisher_fn)

    # Evaluate DES Y6 fiducial cuts first to record baseline & fixed-prior values.
    fid_phi = jnp.asarray(FIDUCIAL_CUT, dtype=jnp.float64)
    s_fid = sample_cut_jit(fid_phi)
    sig_dz_fid, sig_m_fid = _prior_widths(s_fid["moments"])
    s8_fid = float(fisher_jit(s_fid["nz"], s_fid["n_eff"], s_fid["sigma_e"], s_fid["R_total"], sig_dz_fid, sig_m_fid))
    print(f"DES Y6 fiducial cuts: sigma(S8)={s8_fid:.5f}, n_eff={np.asarray(s_fid['n_eff']).round(2)}, "
          f"sig_dz={np.asarray(sig_dz_fid).round(4)}, sig_m={np.asarray(sig_m_fid).round(4)}", flush=True)

    # 1. Global cut optimisation with selection-dependent priors (two distinct starts).
    def loss_cut_seldep(u):
        phi = _phi_from_u(u)
        s = selection.selected_sample(phi, model, pop, cond_cut)
        sig_dz, sig_m = _prior_widths(s["moments"])
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m)

    vg_seldep = jax.jit(jax.value_and_grad(loss_cut_seldep))

    def run_cut_opt(label, phi_init, vg_fn, fixed_priors=False):
        history = []

        def fun(u_np):
            v, g = vg_fn(jnp.asarray(u_np, dtype=jnp.float64))
            phi_np = np.asarray(_phi_from_u(jnp.asarray(u_np, dtype=jnp.float64)))
            # Compute honest (selection-dependent) sigma(S8) along fixed-prior trajectory too!
            s_cur = sample_cut_jit(jnp.asarray(phi_np, dtype=jnp.float64))
            sdz_h, sm_h = _prior_widths(s_cur["moments"])
            s8_honest = float(fisher_jit(s_cur["nz"], s_cur["n_eff"], s_cur["sigma_e"], s_cur["R_total"], sdz_h, sm_h))
            rec = {
                "eval": len(history),
                "phi": phi_np.tolist(),
                "objective": float(v),
                "honest_sigma_s8": s8_honest,
                "grad_norm": float(np.linalg.norm(np.asarray(g))),
                "n_eff_total": float(jnp.sum(s_cur["n_eff"])),
            }
            history.append(rec)
            return float(v), np.asarray(g, dtype=np.float64)

        res_opt = minimize(
            fun,
            _u_from_phi(phi_init),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 40, "ftol": 1e-11, "gtol": 1e-6},
        )
        phi_best = np.asarray(_phi_from_u(jnp.asarray(res_opt.x, dtype=jnp.float64)))
        s_best = sample_cut_jit(jnp.asarray(phi_best, dtype=jnp.float64))
        sdz_b, sm_b = _prior_widths(s_best["moments"])
        s8_honest = float(fisher_jit(s_best["nz"], s_best["n_eff"], s_best["sigma_e"], s_best["R_total"], sdz_b, sm_b))
        s8_used = float(res_opt.fun)
        print(
            f"  [{label}] converged={res_opt.success} ({len(history)} evals): "
            f"phi={phi_best.round(3)}, obj={s8_used:.5f}, honest={s8_honest:.5f}, "
            f"n_eff_tot={float(jnp.sum(s_best['n_eff'])):.2f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )
        return {
            "init_phi": phi_init.tolist(),
            "opt_phi": phi_best.tolist(),
            "converged": bool(res_opt.success),
            "message": str(res_opt.message),
            "n_evals": len(history),
            "objective_sigma_s8": s8_used,
            "honest_sigma_s8": s8_honest,
            "summary": _sample_summary_dict(s_best, sdz_b, sm_b, s8_honest),
            "history": history,
        }

    opt_cut_fid = run_cut_opt("global_cuts_from_fiducial", np.array([24.5, 10.5, 0.52]), vg_seldep)
    opt_cut_con = run_cut_opt("global_cuts_from_conservative", np.array([22.8, 22.0, 1.10]), vg_seldep)

    # 2. Failure mode: global cut optimisation with FIXED (selection-independent) priors.
    def loss_cut_fixed(u):
        phi = _phi_from_u(u)
        s = selection.selected_sample(phi, model, pop, cond_cut)
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz_fid, sig_m_fid)

    vg_fixed = jax.jit(jax.value_and_grad(loss_cut_fixed))
    opt_cut_fail = run_cut_opt("global_cuts_fixed_priors", np.array([23.2, 18.0, 0.90]), vg_fixed, fixed_priors=True)

    # 3. Per-object smooth weight optimisation (9 parameters) with selection-dependent priors.
    def loss_weight(phi_w):
        s = selection.selected_sample(phi_w, model, pop, cond_w)
        sig_dz, sig_m = _prior_widths(s["moments"])
        # Tiny L2 regulariser (1e-6) only to remove null directions at infinity
        return fisher_fn(s["nz"], s["n_eff"], s["sigma_e"], s["R_total"], sig_dz, sig_m) + 1e-6 * jnp.sum(phi_w**2)

    vg_w = jax.jit(jax.value_and_grad(loss_weight))
    w_hist = []

    def fun_w(p_np):
        v, g = vg_w(jnp.asarray(p_np, dtype=jnp.float64))
        w_hist.append({"eval": len(w_hist), "sigma_s8": float(v), "grad_norm": float(np.linalg.norm(np.asarray(g)))})
        return float(v), np.asarray(g, dtype=np.float64)

    res_w = minimize(
        fun_w,
        np.zeros(9, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 60, "ftol": 1e-11, "gtol": 1e-6},
    )
    phi_w_best = np.asarray(res_w.x, dtype=np.float64)
    s_w_best = sample_w_jit(jnp.asarray(phi_w_best, dtype=jnp.float64))
    sdz_w, sm_w = _prior_widths(s_w_best["moments"])
    s8_w = float(fisher_jit(s_w_best["nz"], s_w_best["n_eff"], s_w_best["sigma_e"], s_w_best["R_total"], sdz_w, sm_w))
    print(
        f"  [per_object_weight] converged={res_w.success} ({len(w_hist)} evals): "
        f"sigma(S8)={s8_w:.5f} (vs fid {s8_fid:.5f}, cut {opt_cut_fid['honest_sigma_s8']:.5f}), "
        f"n_eff_tot={float(jnp.sum(s_w_best['n_eff'])):.2f}, phi_w={phi_w_best.round(3)} ({time.perf_counter()-t0:.1f}s)",
        flush=True,
    )

    res = _load_results()
    res["setup"] = {
        "n_opt_pop": N_OPT_POP,
        "density_scale_arcmin2": density_scale,
        "des_area_deg2": DES_AREA_DEG2,
        "des_fsky": DES_FSKY,
        "ell_centers": ELL_CENTERS.tolist(),
        "z_edges": Z_EDGES.tolist(),
        "priors": {
            "sigma_z0": PRIOR_SIGMA_Z0,
            "c_z": PRIOR_C_Z,
            "m_z0": PRIOR_M_Z0,
            "dm_z": PRIOR_DM_Z,
            "sigma_m0": PRIOR_SIGMA_M0,
            "c_psf": PRIOR_C_PSF,
            "c_snr": PRIOR_C_SNR,
        },
        "cut_bounds_lo": CUT_LO.tolist(),
        "cut_bounds_hi": CUT_HI.tolist(),
    }
    res["fiducial"] = {
        "phi": FIDUCIAL_CUT.tolist(),
        "summary": _sample_summary_dict(s_fid, sig_dz_fid, sig_m_fid, s8_fid),
    }
    res["optimise"] = {
        "global_cuts": opt_cut_fid,
        "global_cuts_conservative_start": opt_cut_con,
        "fixed_prior_failure": opt_cut_fail,
        "per_object_weight": {
            "phi_w": phi_w_best.tolist(),
            "converged": bool(res_w.success),
            "message": str(res_w.message),
            "n_evals": len(w_hist),
            "sigma_s8": s8_w,
            "summary": _sample_summary_dict(s_w_best, sdz_w, sm_w, s8_w),
            "history": w_hist,
        },
    }
    _save_results(res)
    print(f"optimise done ({time.perf_counter()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# closure: apply selections as hard cuts / weights to held-out Balrog test.npz
# ---------------------------------------------------------------------------


def _oracle_eval(ora, density_scale, fisher_jit, *, cut=None, weight_mode="uniform", phi_w=None):
    """Evaluate hard-cut / weighted sample properties and Fisher sigma(S8) on held-out Balrog with jackknife errors."""
    import jax.numpy as jnp

    det = ora["detected"]
    pop_w = ora["pop_weight"]
    pop_w_tot = float(pop_w.sum())
    mag_i = ora["meas_mag_i"]
    s2n = ora["meas_s2n"]
    tr = ora["meas_T_ratio"]
    e_obs = ora["e_obs"]
    bins = ora["som_bin"]
    arm_bins = ora["arm_bin"]
    true_mag_i = ora["true_mag_i"]
    z = ora["z"]
    reg = ora["region"]
    m_max, s_min, t_min = FIDUCIAL_CUT if cut is None else cut

    ok_noshear = det & (mag_i <= m_max) & (s2n >= s_min) & (tr >= t_min) & (bins >= 0)
    if weight_mode == "uniform":
        w_shear = np.ones(len(det), dtype=np.float64)
    elif weight_mode == "des_iv":
        w_shear = np.where(ok_noshear, ora["w_des"].astype(np.float64), 0.0)
    elif weight_mode == "poly":
        w_shear = np.where(ok_noshear, _weight_poly_np(mag_i.astype(np.float64), s2n.astype(np.float64), tr.astype(np.float64), phi_w), 0.0)
    else:
        raise ValueError(weight_mode)

    # Precompute arm masks and arm shear weights for metadetect paired-arm R_gamma and R_sel!
    # Do not require noshear detection (`det`) on the sheared arms, so detection-threshold crossings
    # between +gamma and -gamma arms contribute their full selection response R_sel.
    arm_w = {}
    arm_g = {}
    mi_arm = np.where(det, mag_i.astype(np.float64), true_mag_i.astype(np.float64))
    for arm in ("1p", "1m", "2p", "2m"):
        ga = ora[f"arm_{arm}_g"].astype(np.float64)
        sa = ora[f"arm_{arm}_s2n"].astype(np.float64)
        ta = ora[f"arm_{arm}_tr"].astype(np.float64)
        mag_ok = (mi_arm <= m_max) if m_max < 24.69 else np.ones(len(det), dtype=bool)
        oka = np.isfinite(ga) & (sa >= s_min) & (ta >= t_min) & mag_ok & (arm_bins >= 0)
        if weight_mode == "uniform":
            wa = np.where(oka, 1.0, 0.0)
        elif weight_mode == "des_iv":
            wa = np.where(oka, _assign_des_w_grid(np.where(oka, sa, 10.0), np.where(oka, ta, 0.5), ora["w_grid"]), 0.0)
        else:
            wa = np.where(oka, _weight_poly_np(mi_arm, np.where(oka, sa, 10.0), np.where(oka, ta, 0.5), phi_w), 0.0)
        arm_w[arm] = wa
        arm_g[arm] = np.where(oka, ga, 0.0)

    dz = np.diff(Z_EDGES)
    z_mid = 0.5 * (Z_EDGES[:-1] + Z_EDGES[1:])
    z_idx = np.clip(np.searchsorted(Z_EDGES, z, side="right") - 1, 0, len(Z_EDGES) - 2)
    var_e_row = 0.5 * np.where(det, np.sum(e_obs.astype(np.float64) ** 2, axis=-1), 0.0)
    faint_row = np.where(ok_noshear, np.exp(np.clip((mag_i.astype(np.float64) - PRIOR_M_Z0) / PRIOR_DM_Z, -10.0, 6.0)), 0.0)
    inv_s_row = np.where(ok_noshear, 10.0 / np.maximum(s2n.astype(np.float64), 10.0), 0.0)
    inv_t_row = np.where(ok_noshear, 0.5 / np.maximum(tr.astype(np.float64), 0.5), 0.0)
    mag_row = np.where(ok_noshear, mag_i.astype(np.float64), 0.0)

    # Per-object pair response for response-weighted n(z)
    ok1 = (arm_w["1p"] > 0) & (arm_w["1m"] > 0)
    ok2 = (arm_w["2p"] > 0) & (arm_w["2m"] > 0)
    r_cnt = ok1.astype(np.float64) + ok2.astype(np.float64)
    r_obj = (
        np.where(ok1, (arm_g["1p"] - arm_g["1m"]) / (2.0 * SHEAR_STEP), 0.0)
        + np.where(ok2, (arm_g["2p"] - arm_g["2m"]) / (2.0 * SHEAR_STEP), 0.0)
    ) / np.maximum(r_cnt, 1.0)

    def compute_stats(row_mask):
        w_tot_m = float(pop_w[row_mask].sum())
        n_eff = np.zeros(N_BINS)
        sig_e = np.zeros(N_BINS)
        r_g = np.zeros(N_BINS)
        r_sel = np.zeros(N_BINS)
        r_tot = np.zeros(N_BINS)
        nz = np.zeros((N_BINS, len(Z_EDGES) - 1))
        z_mean = np.zeros(N_BINS)
        sig_dz = np.zeros(N_BINS)
        sig_m = np.zeros(N_BINS)
        mean_mag = np.zeros(N_BINS)
        r_g_err = np.zeros(N_BINS)
        r_sel_err = np.zeros(N_BINS)
        r_tot_err = np.zeros(N_BINS)

        for b in range(N_BINS):
            mb = row_mask & ok_noshear & (bins == b)
            wp = pop_w[mb]
            ws = w_shear[mb]
            s1 = float(np.sum(wp * ws))
            s2 = float(np.sum(wp * ws * ws))
            n_eff[b] = density_scale * (s1 * s1) / (w_tot_m * max(s2, 1e-30))
            sig_e[b] = math.sqrt(float(np.sum(wp * ws * ws * var_e_row[mb])) / max(s2, 1e-30))
            faint_b = float(np.sum(wp * ws * faint_row[mb])) / max(s1, 1e-30)
            inv_s_b = float(np.sum(wp * ws * inv_s_row[mb])) / max(s1, 1e-30)
            inv_t_b = float(np.sum(wp * ws * inv_t_row[mb])) / max(s1, 1e-30)
            mean_mag[b] = float(np.sum(wp * ws * mag_row[mb])) / max(s1, 1e-30)
            sig_dz[b] = math.sqrt(PRIOR_SIGMA_Z0**2 + (PRIOR_C_Z * faint_b) ** 2)
            sig_m[b] = math.sqrt(PRIOR_SIGMA_M0**2 + (PRIOR_C_PSF * inv_t_b) ** 2 + (PRIOR_C_SNR * inv_s_b) ** 2)

            # Paired-arm R_total, R_gamma, R_sel with influence-function standard errors
            in_b = row_mask & (arm_bins == b)
            rt_c, rg_c = [], []
            psi_t = np.zeros(int(in_b.sum()), dtype=np.float64)
            psi_g = np.zeros(int(in_b.sum()), dtype=np.float64)
            wp_b = pop_w[in_b]
            for kp, km in (("1p", "1m"), ("2p", "2m")):
                wp_p = wp_b * arm_w[kp][in_b]
                wp_m = wp_b * arm_w[km][in_b]
                gp = arm_g[kp][in_b]
                gm = arm_g[km][in_b]
                sp = max(float(wp_p.sum()), 1e-30)
                sm = max(float(wp_m.sum()), 1e-30)
                mp = float(np.sum(wp_p * gp) / sp)
                mm = float(np.sum(wp_m * gm) / sm)
                rt_c.append((mp - mm) / (2.0 * SHEAR_STEP))
                psi_t += 0.5 * (wp_p * (gp - mp) / sp - wp_m * (gm - mm) / sm) / (2.0 * SHEAR_STEP)

                both = (wp_p > 0) & (wp_m > 0)
                wb = np.where(both, 0.5 * (wp_p + wp_m), 0.0)
                sb = max(float(wb.sum()), 1e-30)
                ri = np.where(both, (gp - gm) / (2.0 * SHEAR_STEP), 0.0)
                rg = float(np.sum(wb * ri) / sb)
                rg_c.append(rg)
                psi_g += 0.5 * wb * (ri - rg) / sb

            r_tot[b] = 0.5 * (rt_c[0] + rt_c[1])
            r_g[b] = 0.5 * (rg_c[0] + rg_c[1])
            r_sel[b] = r_tot[b] - r_g[b]
            r_tot_err[b] = math.sqrt(float(np.sum(psi_t * psi_t)))
            r_g_err[b] = math.sqrt(float(np.sum(psi_g * psi_g)))
            r_sel_err[b] = math.sqrt(float(np.sum((psi_t - psi_g) ** 2)))

            # Effective response-weighted n(z) (using rows with valid pair response, else mean r_g[b])
            r_use = np.where(r_cnt[mb] > 0, r_obj[mb], r_g[b])
            w_nz = wp * ws * r_use
            h = np.bincount(z_idx[mb], weights=w_nz, minlength=len(Z_EDGES) - 1)
            nz[b] = h / max(float(np.sum(h * dz)), 1e-30)
            z_mean[b] = float(np.sum(nz[b] * z_mid * dz))

        s8 = float(
            fisher_jit(
                jnp.asarray(nz), jnp.asarray(n_eff), jnp.asarray(sig_e), jnp.asarray(r_tot),
                jnp.asarray(sig_dz), jnp.asarray(sig_m),
            )
        )
        return dict(
            sigma_s8=s8, n_eff=n_eff, sigma_e=sig_e, z_mean=z_mean, nz=nz,
            R_gamma=r_g, R_sel=r_sel, R_total=r_tot,
            R_gamma_err=r_g_err, R_sel_err=r_sel_err, R_total_err=r_tot_err,
            sigma_dz=sig_dz, sigma_m=sig_m, mean_mag_i=mean_mag,
        )

    full = compute_stats(np.ones(len(det), dtype=bool))

    # Delete-one-region jackknife over held-out nside=16 HEALPix sky regions (group into 20 balanced regions if > 20).
    u_reg = np.unique(reg)
    n_jk = min(len(u_reg), 20)
    reg_group = np.searchsorted(u_reg, reg) % n_jk
    jk_s8, jk_neff, jk_se, jk_zm, jk_rg, jk_rs, jk_rt = [], [], [], [], [], [], []
    for j in range(n_jk):
        st = compute_stats(reg_group != j)
        jk_s8.append(st["sigma_s8"])
        jk_neff.append(st["n_eff"])
        jk_se.append(st["sigma_e"])
        jk_zm.append(st["z_mean"])
        jk_rg.append(st["R_gamma"])
        jk_rs.append(st["R_sel"])
        jk_rt.append(st["R_total"])

    def jk_err(arr):
        a = np.asarray(arr)
        return np.sqrt((n_jk - 1.0) / n_jk * np.sum((a - a.mean(axis=0)) ** 2, axis=0))

    return {
        "sigma_s8": float(full["sigma_s8"]),
        "sigma_s8_err": float(jk_err(jk_s8)),
        "n_eff": full["n_eff"].tolist(),
        "n_eff_err": jk_err(jk_neff).tolist(),
        "n_eff_total": float(full["n_eff"].sum()),
        "n_eff_total_err": float(jk_err([x.sum() for x in jk_neff])),
        "sigma_e": full["sigma_e"].tolist(),
        "sigma_e_err": jk_err(jk_se).tolist(),
        "z_mean": full["z_mean"].tolist(),
        "z_mean_err": jk_err(jk_zm).tolist(),
        "nz": full["nz"].tolist(),
        "R_gamma": full["R_gamma"].tolist(),
        "R_gamma_err": np.hypot(jk_err(jk_rg), full["R_gamma_err"]).tolist(),
        "R_sel": full["R_sel"].tolist(),
        "R_sel_err": np.hypot(jk_err(jk_rs), full["R_sel_err"]).tolist(),
        "R_total": full["R_total"].tolist(),
        "R_total_err": np.hypot(jk_err(jk_rt), full["R_total_err"]).tolist(),
        "sigma_dz": full["sigma_dz"].tolist(),
        "sigma_m": full["sigma_m"].tolist(),
        "mean_mag_i": full["mean_mag_i"].tolist(),
        "n_selected": int(ok_noshear.sum()),
        "n_jk_regions": n_jk,
    }


def closure() -> None:
    """Apply fiducial, optimised, and failure selections to held-out Balrog and compare with emulator."""
    t0 = time.perf_counter()
    jax = _jax()
    import jax.numpy as jnp
    from narcissus.observe import selection, transfer

    res = _load_results()
    model = transfer.load(TRANSFER_WORK / "des_y6_metadetect.npz")
    density_scale = float(res["setup"]["density_scale_arcmin2"])
    pop_te, _ = _load_pop(WORK / "emu_test_pop.npz")
    cond_cut = _make_cut_cond(density_scale, n_quad=4, chunk_size=4096)
    cache_te = selection.prepare_sample_cache(model, pop_te, cond_cut)
    cond_cut["cache"] = cache_te
    cond_w = _make_weight_cond(density_scale, n_quad=4, chunk_size=4096)
    cond_w["cache"] = cache_te
    fisher_jit = jax.jit(_make_fisher_fn())
    sample_cut_jit = jax.jit(lambda phi: selection.selected_sample(phi, model, pop_te, cond_cut))
    sample_w_jit = jax.jit(lambda phi: selection.selected_sample(phi, model, pop_te, cond_w))

    ora_npz = np.load(WORK / "oracle_test.npz")
    ora = {k: ora_npz[k] for k in ora_npz.files}
    ora["w_grid"] = np.load(DESY6_STAGED / "wide" / "response_and_weight_grids.npz")["w_grid_20"]

    opt_cut = np.asarray(res["optimise"]["global_cuts"]["opt_phi"], dtype=np.float64)
    fail_cut = np.asarray(res["optimise"]["fixed_prior_failure"]["opt_phi"], dtype=np.float64)
    opt_w = np.asarray(res["optimise"]["per_object_weight"]["phi_w"], dtype=np.float64)

    cases = [
        ("fiducial_uniform", dict(cut=FIDUCIAL_CUT, weight_mode="uniform")),
        ("fiducial_des_iv", dict(cut=FIDUCIAL_CUT, weight_mode="des_iv")),
        ("optimised_cuts", dict(cut=opt_cut, weight_mode="uniform")),
        ("optimised_weight", dict(cut=FIDUCIAL_CUT, weight_mode="poly", phi_w=opt_w)),
        ("fixed_prior_failure", dict(cut=fail_cut, weight_mode="uniform")),
    ]

    cl_out = {}
    for name, kw in cases:
        o = _oracle_eval(ora, density_scale, fisher_jit, **kw)
        emu_summary = None
        if kw["weight_mode"] == "uniform":
            s_e = sample_cut_jit(jnp.asarray(kw["cut"], dtype=jnp.float64))
            sdz_e, sm_e = _prior_widths(s_e["moments"])
            s8_e = float(fisher_jit(s_e["nz"], s_e["n_eff"], s_e["sigma_e"], s_e["R_total"], sdz_e, sm_e))
            emu_summary = _sample_summary_dict(s_e, sdz_e, sm_e, s8_e)
        elif kw["weight_mode"] == "poly":
            s_e = sample_w_jit(jnp.asarray(kw["phi_w"], dtype=jnp.float64))
            sdz_e, sm_e = _prior_widths(s_e["moments"])
            s8_e = float(fisher_jit(s_e["nz"], s_e["n_eff"], s_e["sigma_e"], s_e["R_total"], sdz_e, sm_e))
            emu_summary = _sample_summary_dict(s_e, sdz_e, sm_e, s8_e)
        cl_out[name] = {"oracle": o, "emulator_heldout": emu_summary}
        e_str = f"emu={emu_summary['sigma_s8']:.5f} (diff={emu_summary['sigma_s8']-o['sigma_s8']:+.5f})" if emu_summary else "oracle-only"
        print(
            f"  closure [{name:20s}]: oracle sigma(S8)={o['sigma_s8']:.5f} +/- {o['sigma_s8_err']:.5f}, "
            f"{e_str}, ora_n_eff={o['n_eff_total']:.2f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    res["closure"] = cl_out
    _save_results(res)
    print(f"closure done ({time.perf_counter()-t0:.1f}s)", flush=True)


# ---------------------------------------------------------------------------
# plot: generate study figures using docs/assets/narcissus.mplstyle
# ---------------------------------------------------------------------------


def plot() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use("docs/assets/narcissus.mplstyle")
    FIGURES.mkdir(parents=True, exist_ok=True)
    res = _load_results()

    # Figure 1: Gradient check along mag_i_max, s2n_min, T_ratio_min.
    gc = res["gradcheck"]["scans"]
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 5.2), sharex="col")
    labels = {
        "mag_i_max": r"Limiting magnitude $i_{\max}$ [mag]",
        "s2n_min": r"Minimum signal-to-noise $(\mathrm{S/N})_{\min}$",
        "T_ratio_min": r"Minimum size ratio $(T / T_{\mathrm{PSF}})_{\min}$",
    }
    for col, key in enumerate(("mag_i_max", "s2n_min", "T_ratio_min")):
        d = gc[key]
        x = np.asarray(d["grid"])
        axes[0, col].plot(x, d["smooth_sigma_s8"], label="Emulator (exact expectation)")
        axes[0, col].errorbar(x, d["hard_mean"], yerr=d["hard_err"], fmt="o", ms=3.5, label="Hard-cut draws (32x)")
        axes[0, col].set_title(key.replace("_", " "))
        axes[1, col].plot(x, d["smooth_grad"], label="Autodiff gradient")
        axes[1, col].errorbar(d["fd_x"], d["fd_slope"], yerr=d["fd_err"], fmt="o", ms=3.5, label="Hard-cut FD slope")
        axes[1, col].axhline(0.0, color="#888888", lw=0.7, ls="--")
        axes[1, col].set_xlabel(labels[key])
    axes[0, 0].set_ylabel(r"Marginalised $\sigma(S_8)$")
    axes[1, 0].set_ylabel(r"$\mathrm{d}\sigma(S_8) / \mathrm{d}\phi$")
    axes[0, 0].legend(loc="best")
    axes[1, 0].legend(loc="best")
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_optimise_grad_check.png")
    plt.close(fig)

    # Figure 2: Optimisation path (selection-dependent vs fixed-prior failure + per-object weight).
    opt = res["optimise"]

    def _accepted(hist, key="objective"):
        """Keep step 0 and each accepted improvement (hiding rejected L-BFGS line-search trials)."""
        out = [hist[0]]
        best = hist[0][key]
        for r in hist[1:]:
            if r[key] <= best + 1e-12:
                out.append(r)
                best = r[key]
        return out

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.6))
    h_fid = _accepted(opt["global_cuts"]["history"])
    h_con = _accepted(opt["global_cuts_conservative_start"]["history"])
    h_fail = _accepted(opt["fixed_prior_failure"]["history"])
    h_w = _accepted(opt["per_object_weight"]["history"], key="sigma_s8")
    axes[0].plot(range(len(h_fid)), [r["honest_sigma_s8"] for r in h_fid], marker="o", ms=3, label="Cuts (fiducial start)")
    axes[0].plot(range(len(h_con)), [r["honest_sigma_s8"] for r in h_con], ls="--", marker="s", ms=3, label="Cuts (bright start)")
    axes[0].plot(range(len(h_w)), [r["sigma_s8"] for r in h_w], label="Per-object weight")
    axes[0].plot(range(len(h_fail)), [r["honest_sigma_s8"] for r in h_fail], marker="^", ms=3, label="Fixed-prior failure (honest)")
    axes[0].axhline(res["fiducial"]["summary"]["sigma_s8"], color="#5b6470", lw=0.9, ls=":", label="DES Y6 fiducial")
    axes[0].set_xlabel("Accepted L-BFGS-B step")
    axes[0].set_ylabel(r"Honest marginalised $\sigma(S_8)$")
    axes[0].set_title("Objective along path")
    axes[0].legend(loc="best", fontsize=7.5)

    for hist, lbl, mk in (
        (h_fid, "Sel-dep (fid start)", "o"),
        (h_con, "Sel-dep (bright start)", "s"),
        (h_fail, "Fixed-prior failure", "^"),
    ):
        pm = [r["phi"][0] for r in hist]
        ps = [r["phi"][1] for r in hist]
        axes[1].plot(pm, ps, label=lbl)
        axes[1].scatter([pm[-1]], [ps[-1]], marker=mk, s=40, zorder=5)
    axes[1].scatter([FIDUCIAL_CUT[0]], [FIDUCIAL_CUT[1]], marker="*", s=75, color="#0c121b", zorder=6, label="DES Y6 fiducial")
    axes[1].set_xlabel(r"$i_{\max}$ [mag]")
    axes[1].set_ylabel(r"$(\mathrm{S/N})_{\min}$")
    axes[1].set_title("Cut path: magnitude vs S/N")
    axes[1].legend(loc="best", fontsize=7.5)

    for hist, lbl, mk in (
        (h_fid, "Sel-dep (fid start)", "o"),
        (h_con, "Sel-dep (bright start)", "s"),
        (h_fail, "Fixed-prior failure", "^"),
    ):
        pm = [r["phi"][0] for r in hist]
        pt = [r["phi"][2] for r in hist]
        axes[2].plot(pm, pt, label=lbl)
        axes[2].scatter([pm[-1]], [pt[-1]], marker=mk, s=40, zorder=5)
    axes[2].scatter([FIDUCIAL_CUT[0]], [FIDUCIAL_CUT[2]], marker="*", s=75, color="#0c121b", zorder=6)
    axes[2].set_xlabel(r"$i_{\max}$ [mag]")
    axes[2].set_ylabel(r"$(T / T_{\mathrm{PSF}})_{\min}$")
    axes[2].set_title("Cut path: magnitude vs size")
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_optimise_path.png")
    plt.close(fig)

    # Figure 3: Held-out Balrog oracle closure at fiducial, optimised cuts, and optimised weights.
    cl = res["closure"]
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4))
    bins_x = np.arange(1, N_BINS + 1)
    dx_off = {"fiducial_uniform": -0.22, "optimised_cuts": 0.0, "optimised_weight": 0.22}
    case_labels = {
        "fiducial_uniform": "DES fiducial",
        "optimised_cuts": "Opt. cuts",
        "optimised_weight": "Opt. weight",
    }
    for ci, cname in enumerate(("fiducial_uniform", "optimised_cuts", "optimised_weight")):
        o = cl[cname]["oracle"]
        e = cl[cname]["emulator_heldout"]
        off = dx_off[cname]
        color = f"C{ci}"
        axes[0, 0].errorbar(bins_x + off, o["n_eff"], yerr=o["n_eff_err"], fmt="o", color=color, label=f"{case_labels[cname]} (Balrog)")
        axes[0, 0].scatter(bins_x + off, e["n_eff"], marker="x", s=45, color=color, linewidths=1.5, label=f"{case_labels[cname]} (emu)")
        axes[0, 1].errorbar(bins_x + off, o["z_mean"], yerr=o["z_mean_err"], fmt="o", color=color)
        axes[0, 1].scatter(bins_x + off, e["z_mean"], marker="x", s=45, color=color, linewidths=1.5)
        axes[1, 0].errorbar(bins_x + off, o["R_total"], yerr=o["R_total_err"], fmt="o", color=color)
        axes[1, 0].scatter(bins_x + off, e["R_total"], marker="x", s=45, color=color, linewidths=1.5)
        axes[1, 0].errorbar(bins_x + off, o["R_sel"], yerr=o["R_sel_err"], fmt="s", mfc="white", color=color)
        axes[1, 0].scatter(bins_x + off, e["R_sel"], marker="+", s=50, color=color, linewidths=1.5)

    axes[0, 0].set_ylabel(r"$n_{\mathrm{eff}}$ [arcmin$^{-2}$]")
    axes[0, 0].set_title("Effective source density")
    axes[0, 0].set_ylim(1.1, 3.25)
    axes[0, 0].legend(ncol=2, fontsize=7.2, loc="upper left", columnspacing=0.9, handletextpad=0.4)
    axes[0, 1].set_ylabel(r"Mean redshift $\langle z \rangle$")
    axes[0, 1].set_title("Tomographic mean redshift")
    axes[1, 0].set_ylabel(r"Shear response $R_{\mathrm{tot}}$ (top), $R_{\mathrm{sel}}$ (bottom)")
    axes[1, 0].set_title("Shear and selection response")
    for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
        ax.set_xticks(bins_x)
        ax.set_xlabel("Tomographic bin")

    bar_cases = [
        ("fiducial_uniform", "DES fid.\n(uniform)"),
        ("fiducial_des_iv", "DES fid.\n(inv-var)"),
        ("optimised_cuts", "Optimised\ncuts"),
        ("optimised_weight", "Optimised\nweight"),
        ("fixed_prior_failure", "Fixed-prior\nfailure"),
    ]
    pos = np.arange(len(bar_cases))
    for i, (ck, _) in enumerate(bar_cases):
        o = cl[ck]["oracle"]
        e = cl[ck]["emulator_heldout"]
        axes[1, 1].errorbar(i - 0.12, o["sigma_s8"], yerr=o["sigma_s8_err"], fmt="o", color="C0",
                            label="Held-out Balrog oracle" if i == 0 else None)
        if e is not None:
            axes[1, 1].scatter(i + 0.12, e["sigma_s8"], marker="D", s=38, color="C1",
                               label="Emulator prediction" if i == 0 else None)
    axes[1, 1].set_xticks(pos)
    axes[1, 1].set_xticklabels([lbl for _, lbl in bar_cases], fontsize=8)
    axes[1, 1].set_ylabel(r"Honest marginalised $\sigma(S_8)$")
    axes[1, 1].set_title(r"Objective closure: $\sigma(S_8)$")
    axes[1, 1].legend(loc="best", fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "selection_optimise_closure.png")
    plt.close(fig)

    # Figure 4: Optimised per-object weight + n(z) comparison.
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.9))
    phi_w = np.asarray(opt["per_object_weight"]["phi_w"])
    s_grid = np.geomspace(10.5, 200.0, 60)
    t_grid = np.geomspace(0.55, 4.0, 60)
    S, T = np.meshgrid(s_grid, t_grid)
    W_opt = _weight_poly_np(np.full_like(S, 23.0), S, T, phi_w)
    W_opt /= np.median(W_opt)
    pcm = axes[0].pcolormesh(s_grid, t_grid, np.log10(W_opt), shading="auto")
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].xaxis.set_major_locator(FixedLocator([10, 20, 50, 100, 200]))
    axes[0].xaxis.set_major_formatter(ScalarFormatter())
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].yaxis.set_major_locator(FixedLocator([0.6, 1.0, 2.0, 4.0]))
    axes[0].yaxis.set_major_formatter(ScalarFormatter())
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    axes[0].set_xlabel(r"Measured $\mathrm{S/N}$")
    axes[0].set_ylabel(r"Measured $T / T_{\mathrm{PSF}}$")
    axes[0].set_title(r"Learned weight $\log_{10}(w / w_{\mathrm{med}})$ at $i = 23$")
    fig.colorbar(pcm, ax=axes[0], label=r"$\log_{10}(w / w_{\mathrm{med}})$")

    z_mid = 0.5 * (Z_EDGES[:-1] + Z_EDGES[1:])
    o_opt = cl["optimised_cuts"]["oracle"]
    e_opt = cl["optimised_cuts"]["emulator_heldout"]
    for b in range(N_BINS):
        axes[1].plot(z_mid, o_opt["nz"][b], color=f"C{b}", label=f"Bin {b+1}")
        axes[1].plot(z_mid, e_opt["nz"][b], color=f"C{b}", ls="--")
    axes[1].plot([], [], color="#0c121b", label="Balrog oracle")
    axes[1].plot([], [], color="#0c121b", ls="--", label="Emulator")
    axes[1].set_xlabel("Redshift $z$")
    axes[1].set_ylabel("$n(z)$")
    axes[1].set_title(r"Redshift distribution closure at optimised cuts")
    axes[1].legend(ncol=2, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_optimise_weights_nz.png")
    plt.close(fig)
    print("Saved 4 figures to docs/figures/", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["prepare", "gradcheck", "optimise", "closure", "plot", "all"])
    a = p.parse_args()
    if a.cmd in ("prepare", "all"):
        prepare()
    if a.cmd in ("gradcheck", "all"):
        gradcheck()
    if a.cmd in ("optimise", "all"):
        optimise()
    if a.cmd in ("closure", "all"):
        closure()
    if a.cmd in ("plot", "all"):
        plot()


if __name__ == "__main__":
    main()
