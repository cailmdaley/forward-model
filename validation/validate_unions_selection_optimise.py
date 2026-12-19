#!/usr/bin/env python3
"""River 1 Wave 15: UNIONS MegaCam `genshear` vs `metacal` differentiable selection
& weight optimisation via `narcissus.observe.selection.selected_sample`, with
disjoint 10-tile held-out real-sky Euclid DR1 Balrog sheared-arm oracle closure.

Stages:
  1. Fit UNIONS MegaCam r-band `TransferModel` emulators (`Detection`, 3D MDN
     `Measurement` over `(mag_r, log_s2n, log_T_ratio)`, `Shapes`, `ShearResponse`)
     on the 10 training tiles for both decoupled `gs_0.4_smooth` and `mcal_0.707`.
  2. Exact `jax.grad` vs central finite-difference gradient verification along
     `(r_max, S/N_min, T/T_PSF_min)`.
  3. L-BFGS-B optimisation of (a) global cuts from two distant starts,
     (b) 9-parameter smooth per-object weights `w(r, S/N, T/T_PSF)`, and
     (c) fixed-prior boundary-collapse control for both estimators.
  4. Strictly disjoint 10-tile held-out Balrog sheared-arm oracle closure across
     all 5 selections (fiducial uniform, inverse-variance, opt global cuts,
     opt smooth weights, fixed-prior failure) with 10-tile sky jackknife errors.
  5. Two publication-grade PNG figures (`r1_w15_*.png`) in
     `/project/6001537/cmurray/holiday_watershed/figures/`.

HARD BLINDING WALL: Strictly synthetic/injected Balrog + Euclid DR1 morphology +
`narcissus` Fisher forecasts. ZERO real UNIONS galaxy shear, ZERO unblinded
cosmology, ZERO Euclid Q1!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from narcissus.observe import selection, transfer, unions_selection as usel

DATA_DIR = Path("/project/6001537/cmurray/holiday_watershed/data")
FIG_DIR = Path("/project/6001537/cmurray/holiday_watershed/figures")
CATALOG_PATH = DATA_DIR / "r1_w15_unions_balrog_catalog.npz"
OUT_JSON = DATA_DIR / "r1_w15_unions_selection_optimisation.json"

Z_EDGES = np.linspace(0.0, 2.4, 49)
N_BINS = 4
ESTIMATORS = ("gs_0.4_smooth", "mcal_0.707")
PREFIX = {"gs_0.4_smooth": "gs", "mcal_0.707": "mc"}
G_STEP_ORACLE = {"gs_0.4_smooth": 0.02, "mcal_0.707": 0.01}


def log(*args: object) -> None:
    print(f"[r1w15-opt {time.strftime('%H:%M:%S')}]", *args, flush=True)


def _build_inputs(cat: np.lib.npyio.NpzFile, split: str) -> dict[str, np.ndarray]:
    p = f"{split}_"
    return {
        "mag_r": np.asarray(cat[f"{p}mag_r_true"], dtype=np.float64),
        "hlr": np.asarray(cat[f"{p}hlr_true"], dtype=np.float64),
        "e_abs": np.asarray(cat[f"{p}e_abs_true"], dtype=np.float64),
        "psf_fwhm": np.asarray(cat[f"{p}psf_fwhm"], dtype=np.float64),
        "depth": np.asarray(cat[f"{p}depth"], dtype=np.float64),
    }


def _build_population(cat: np.lib.npyio.NpzFile, split: str) -> dict[str, jax.Array]:
    p = f"{split}_"
    inp = _build_inputs(cat, split)
    bin_id = np.asarray(cat[f"{p}bin_id"], dtype=np.int64)
    bin_prob = np.eye(N_BINS, dtype=np.float64)[bin_id]
    e_int = np.stack(
        [np.asarray(cat[f"{p}e1_true"], dtype=np.float64), np.asarray(cat[f"{p}e2_true"], dtype=np.float64)],
        axis=-1,
    )
    e_psf = np.stack(
        [np.asarray(cat[f"{p}e1_psf"], dtype=np.float64), np.asarray(cat[f"{p}e2_psf"], dtype=np.float64)],
        axis=-1,
    )
    return {
        **{k: jnp.asarray(v, dtype=jnp.float64) for k, v in inp.items()},
        "e_int": jnp.asarray(e_int, dtype=jnp.float64),
        "e_psf": jnp.asarray(e_psf, dtype=jnp.float64),
        "z": jnp.asarray(cat[f"{p}z"], dtype=jnp.float64),
        "bin_prob": jnp.asarray(bin_prob, dtype=jnp.float64),
        "pop_weight": jnp.asarray(cat[f"{p}pop_weight"], dtype=jnp.float64),
    }


def fit_unions_transfer_model(
    cat: np.lib.npyio.NpzFile,
    estimator: str,
    seed: int,
) -> transfer.TransferModel:
    """Fit a UNIONS MegaCam r-band `TransferModel` on the 10 training tiles."""
    t0 = time.perf_counter()
    ep = PREFIX[estimator]
    inp_np = _build_inputs(cat, "tr")
    inp_j = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in inp_np.items()}
    pop_w = jnp.asarray(cat["tr_pop_weight"], dtype=jnp.float32)

    det_raw = np.asarray(cat[f"tr_{ep}_det_ns"], dtype=bool)
    mag_ns = np.asarray(cat[f"tr_{ep}_mag_r_ns"], dtype=np.float64)
    s2n_ns = np.asarray(cat[f"tr_{ep}_s2n_ns"], dtype=np.float64)
    tr_ns = np.asarray(cat[f"tr_{ep}_t_ratio_ns"], dtype=np.float64)
    e1_ns = np.asarray(cat[f"tr_{ep}_e1_ns"], dtype=np.float64)
    e2_ns = np.asarray(cat[f"tr_{ep}_e2_ns"], dtype=np.float64)

    det_ok = (
        det_raw
        & np.isfinite(mag_ns)
        & np.isfinite(s2n_ns)
        & np.isfinite(tr_ns)
        & (s2n_ns > 2.0)
        & (tr_ns > 0.05)
        & np.isfinite(e1_ns)
        & np.isfinite(e2_ns)
    )
    keys = jax.random.split(jax.random.key(seed), 5)

    # 1. Detection layer
    det_model = transfer.fit_detection(
        inp_j,
        jnp.asarray(det_ok, dtype=jnp.float32),
        key=keys[0],
        weight=pop_w,
        hidden=(64, 64),
        steps=2500,
        batch_size=1024,
        learning_rate=2e-3,
    )

    # 2. Measurement MDN over (mag_r, log_s2n, log_T_ratio)
    inp_det = {k: jnp.asarray(v[det_ok], dtype=jnp.float32) for k, v in inp_np.items()}
    w_det = jnp.asarray(np.asarray(cat["tr_pop_weight"])[det_ok], dtype=jnp.float32)
    meas_out = {
        "mag_r": jnp.asarray(mag_ns[det_ok], dtype=jnp.float32),
        "log_s2n": jnp.asarray(np.log10(np.clip(s2n_ns[det_ok], 2.0, 5000.0)), dtype=jnp.float32),
        "log_T_ratio": jnp.asarray(np.log10(np.clip(tr_ns[det_ok], 0.05, 15.0)), dtype=jnp.float32),
    }
    meas_model = transfer.fit_measurement(
        inp_det,
        meas_out,
        key=keys[1],
        weight=w_det,
        n_components=6,
        hidden=(64, 64),
        steps=4000,
        batch_size=1024,
        learning_rate=2e-3,
    )

    # 3. Spin-2 Shapes layer
    e_int = np.stack([cat["tr_e1_true"][det_ok], cat["tr_e2_true"][det_ok]], axis=-1)
    e_psf = np.stack([cat["tr_e1_psf"][det_ok], cat["tr_e2_psf"][det_ok]], axis=-1)
    e_obs = np.stack([e1_ns[det_ok], e2_ns[det_ok]], axis=-1)
    # Clip extreme outlier measured ellipticities for stable Gaussian shape-noise fit
    e_ok = (np.abs(e_obs[:, 0]) < 1.5) & (np.abs(e_obs[:, 1]) < 1.5)
    shapes_model = transfer.fit_shapes(
        {k: v[e_ok] for k, v in inp_det.items()},
        jnp.asarray(e_int[e_ok], dtype=jnp.float32),
        jnp.asarray(e_psf[e_ok], dtype=jnp.float32),
        jnp.asarray(e_obs[e_ok], dtype=jnp.float32),
        key=keys[2],
        weight=w_det[e_ok],
        hidden=(48, 48),
        steps=2500,
        batch_size=1024,
        learning_rate=2e-3,
    )

    # 4. ShearResponse layer (weighted by pop_weight to avoid bright-tier bias)
    if estimator == "mcal_0.707":
        r_ok = (
            det_ok
            & np.asarray(cat["tr_mc_det_1p"], dtype=bool)
            & np.asarray(cat["tr_mc_det_1m"], dtype=bool)
            & np.asarray(cat["tr_mc_det_2p"], dtype=bool)
            & np.asarray(cat["tr_mc_det_2m"], dtype=bool)
        )
        ep_arr = np.stack([cat["tr_mc_e1_1p"][r_ok], cat["tr_mc_e2_2p"][r_ok]], axis=-1)
        em_arr = np.stack([cat["tr_mc_e1_1m"][r_ok], cat["tr_mc_e2_2m"][r_ok]], axis=-1)
        step_r = 0.01
    else:
        r_ok = (
            det_ok
            & np.asarray(cat["tr_gs_det_1p"], dtype=bool)
            & np.asarray(cat["tr_gs_det_1m"], dtype=bool)
            & np.isfinite(cat["tr_gs_r_gamma_ns"])
        )
        # Paired external 1p/1m on component 1 + analytic R_naive on component 2 (zero shape noise!)
        rg_ns = np.asarray(cat["tr_gs_r_gamma_ns"][r_ok], dtype=np.float64)
        ep_arr = np.stack([cat["tr_gs_e1_1p"][r_ok], e2_ns[r_ok] + 0.02 * rg_ns], axis=-1)
        em_arr = np.stack([cat["tr_gs_e1_1m"][r_ok], e2_ns[r_ok] - 0.02 * rg_ns], axis=-1)
        step_r = 0.02

    # Trim extreme >3-unit single-object response outliers before MLP regression
    r_est = 0.5 * ((ep_arr[:, 0] - em_arr[:, 0]) + (ep_arr[:, 1] - em_arr[:, 1])) / (2.0 * step_r)
    good_r = np.isfinite(r_est) & (np.abs(r_est) < 3.0)
    idx_r = np.flatnonzero(r_ok)[good_r]
    resp_model = transfer.fit_shear_response(
        {k: jnp.asarray(v[idx_r], dtype=jnp.float32) for k, v in inp_np.items()},
        jnp.asarray(ep_arr[good_r], dtype=jnp.float32),
        jnp.asarray(em_arr[good_r], dtype=jnp.float32),
        step=step_r,
        key=keys[3],
        weight=jnp.asarray(np.asarray(cat["tr_pop_weight"])[idx_r], dtype=jnp.float32),
        hidden=(24, 24),
        steps=2500,
        batch_size=1024,
        learning_rate=2e-3,
    )

    model = transfer.TransferModel(
        detection=det_model,
        measurement=meas_model,
        shapes=shapes_model,
        response=resp_model,
    )
    out_npz = DATA_DIR / f"r1_w15_transfer_{ep}.npz"
    transfer.save(model, out_npz)
    log(f"[{estimator}] Fitted TransferModel (det={det_ok.mean():.3f}, N_resp={len(idx_r):,}) in {time.perf_counter() - t0:.1f}s -> {out_npz.name}")
    return model


def _oracle_dict(cat: np.lib.npyio.NpzFile, estimator: str) -> dict[str, np.ndarray]:
    ep = PREFIX[estimator]
    d: dict[str, np.ndarray] = {
        "tile_id": np.asarray(cat["or_tile_id"], dtype=np.int64),
        "bin_id": np.asarray(cat["or_bin_id"], dtype=np.int64),
        "pop_weight": np.asarray(cat["or_pop_weight"], dtype=np.float64),
        "z": np.asarray(cat["or_z"], dtype=np.float64),
        "r_gamma_ns": np.asarray(cat[f"or_{ep}_r_gamma_ns"], dtype=np.float64),
    }
    for arm in ("ns", "1p", "1m", "2p", "2m"):
        d[f"det_{arm}"] = np.asarray(cat[f"or_{ep}_det_{arm}"], dtype=bool)
        d[f"mag_r_{arm}"] = np.asarray(cat[f"or_{ep}_mag_r_{arm}"], dtype=np.float64)
        d[f"s2n_{arm}"] = np.asarray(cat[f"or_{ep}_s2n_{arm}"], dtype=np.float64)
        d[f"t_ratio_{arm}"] = np.asarray(cat[f"or_{ep}_t_ratio_{arm}"], dtype=np.float64)
        d[f"e1_{arm}"] = np.asarray(cat[f"or_{ep}_e1_{arm}"], dtype=np.float64)
        d[f"e2_{arm}"] = np.asarray(cat[f"or_{ep}_e2_{arm}"], dtype=np.float64)
    for arm in ("kp", "km"):
        d[f"det_{arm}"] = np.asarray(cat[f"or_{ep}_det_{arm}"], dtype=bool)
        d[f"mag_r_{arm}"] = np.asarray(cat[f"or_{ep}_mag_r_{arm}"], dtype=np.float64)
        d[f"s2n_{arm}"] = np.asarray(cat[f"or_{ep}_s2n_{arm}"], dtype=np.float64)
        d[f"t_ratio_{arm}"] = np.asarray(cat[f"or_{ep}_t_ratio_{arm}"], dtype=np.float64)
    return d


def _inv_var_weight(det, mag_r, s2n, t_ratio, base_cuts):
    """Standard inverse-variance shear weight w = 1 / (sigma_int^2 + (0.26 * 10 / S/N)^2) over base cuts."""
    r_max, s_min, t_min = base_cuts
    ok = (
        (det > 0.5)
        & np.isfinite(mag_r)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & (mag_r <= r_max)
        & (s2n >= s_min)
        & (t_ratio >= t_min)
    )
    sig_meas = 0.26 * (10.0 / np.maximum(np.nan_to_num(s2n, nan=10.0), 1.0))
    w = 1.0 / (0.26**2 + sig_meas**2)
    return np.where(ok, w, 0.0)


def _cut_weight(det, mag_r, s2n, t_ratio, cuts):
    r_max, s_min, t_min = cuts
    ok = (
        (det > 0.5)
        & np.isfinite(mag_r)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & (mag_r <= r_max)
        & (s2n >= s_min)
        & (t_ratio >= t_min)
    )
    return ok.astype(np.float64)


def _smooth_weight(det, mag_r, s2n, t_ratio, phi_w, base_cuts):
    r_max, s_min, t_min = base_cuts
    ok = (
        (det > 0.5)
        & np.isfinite(mag_r)
        & np.isfinite(s2n)
        & np.isfinite(t_ratio)
        & (mag_r <= r_max)
        & (s2n >= s_min)
        & (t_ratio >= t_min)
    )
    u0 = np.nan_to_num(mag_r, nan=23.0) - 23.0
    u1 = np.log10(np.maximum(np.nan_to_num(s2n, nan=20.0), 1.0)) - math.log10(20.0)
    u2 = np.log10(np.maximum(np.nan_to_num(t_ratio, nan=1.0), 0.1))
    p = np.asarray(phi_w, dtype=np.float64)
    raw = (
        p[0] * u0
        + p[1] * u1
        + p[2] * u2
        + p[3] * u0 * u0
        + p[4] * u1 * u1
        + p[5] * u2 * u2
        + p[6] * u0 * u1
        + p[7] * u0 * u2
        + p[8] * u1 * u2
    )
    w = np.exp(6.0 * np.tanh(raw / 6.0))
    return np.where(ok, w, 0.0)


def _to_jsonable(obj):
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, float)):
        return None if not math.isfinite(float(obj)) else float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _make_figures(results: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.dpi": 180,
        }
    )

    # ------------------------------------------------------------------
    # Figure 1: Optimization paths & learned smooth weight surfaces
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), constrained_layout=True)

    colors = {"gs_0.4_smooth": "#0b6e4f", "mcal_0.707": "#c84b31"}
    labels = {"gs_0.4_smooth": "genshear (gs_0.4_smooth, decoupled)", "mcal_0.707": "metacal (mcal_0.707)"}

    # (a) L-BFGS-B honest sigma(S_8) vs accepted step
    ax = axes[0, 0]
    for est in ESTIMATORS:
        c = colors[est]
        r = results["estimators"][est]
        h_cut = r["opt_cuts_fid"]["history"]
        h_cut2 = r["opt_cuts_bright"]["history"]
        h_w = r["opt_weights"]["history"]
        h_fix = r["opt_fixed_prior"]["history"]
        ax.plot(range(len(h_cut)), [x["honest_sigma_s8"] for x in h_cut], "-o", ms=3.5, color=c, label=f"{est}: opt cuts (fid start)")
        ax.plot(range(len(h_cut2)), [x["honest_sigma_s8"] for x in h_cut2], "--", lw=1.5, color=c, alpha=0.65, label=f"{est}: opt cuts (bright start)")
        ax.plot(range(len(h_w)), [x["sigma_s8"] for x in h_w], "-s", ms=3.0, lw=2.0, color=c, alpha=0.95, label=f"{est}: opt 9-param weight")
        ax.plot(range(len(h_fix)), [x["honest_sigma_s8"] for x in h_fix], ":^", ms=3.5, lw=1.6, color=c, alpha=0.8, label=f"{est}: fixed-prior (honest)")
    ax.set_xlabel("Accepted L-BFGS-B step")
    ax.set_ylabel(r"Honest marginalised $\sigma(S_8)$")
    ax.set_title("(a) Differentiable L-BFGS-B paths: cuts, weights & fixed-prior failure")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=7.5, frameon=True)

    # (b) Global cut trajectory in (r_max, S/N_min)
    ax = axes[0, 1]
    for est in ESTIMATORS:
        c = colors[est]
        r = results["estimators"][est]
        for key, ls, mk, lbl in (
            ("opt_cuts_fid", "-", "o", f"{est}: fid start"),
            ("opt_cuts_bright", "--", "s", f"{est}: bright start"),
            ("opt_fixed_prior", ":", "^", f"{est}: fixed-prior"),
        ):
            h = r[key]["history"]
            rm = [x["phi"][0] for x in h]
            sn = [x["phi"][1] for x in h]
            ax.plot(rm, sn, linestyle=ls, marker=mk, ms=3.5, color=c, label=lbl, alpha=0.85)
            ax.scatter([rm[-1]], [sn[-1]], s=75, color=c, edgecolor="black", zorder=6)
    ax.set_xlabel(r"$r_{\max}$ [mag]")
    ax.set_ylabel(r"$(\mathrm{S/N})_{\min}$")
    ax.set_title(r"(b) Global-cut paths in $(r_{\max}, \mathrm{S/N}_{\min})$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=True)

    # (c) & (d) Learned smooth weight surfaces log10(w / w_med) at r = 23.0
    snr_g = np.geomspace(10.0, 200.0, 80)
    tr_g = np.geomspace(0.40, 4.0, 80)
    SS, TT = np.meshgrid(snr_g, tr_g)

    def _eval_surface(phi_w):
        u0 = np.zeros_like(SS)  # r = 23.0
        u1 = np.log10(SS) - math.log10(20.0)
        u2 = np.log10(TT)
        p = np.asarray(phi_w)
        raw = (
            p[0] * u0 + p[1] * u1 + p[2] * u2
            + p[3] * u0**2 + p[4] * u1**2 + p[5] * u2**2
            + p[6] * u0 * u1 + p[7] * u0 * u2 + p[8] * u1 * u2
        )
        lw = 6.0 * np.tanh(raw / 6.0) / math.log(10.0)
        return lw - np.median(lw)

    w_gs = _eval_surface(results["estimators"]["gs_0.4_smooth"]["opt_weights"]["phi_opt"])
    w_mc = _eval_surface(results["estimators"]["mcal_0.707"]["opt_weights"]["phi_opt"])
    vmax = max(np.max(np.abs(w_gs)), np.max(np.abs(w_mc)), 0.5)

    ax = axes[1, 0]
    im1 = ax.pcolormesh(SS, TT, w_gs, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(0.707, color="k", ls="--", lw=1.0, label=r"Metacal $T/T_{\rm PSF}=0.707$")
    ax.set_xlabel("Measured S/N")
    ax.set_ylabel(r"Measured $T / T_{\rm PSF}$")
    ax.set_title(r"(c) Learned $\log_{10}(w / w_{\rm med})$: decoupled `gs_0.4_smooth` ($r=23$)")
    ax.legend(loc="lower right", fontsize=8)
    fig.colorbar(im1, ax=ax, label=r"$\log_{10}(w/w_{\rm med})$")

    ax = axes[1, 1]
    im2 = ax.pcolormesh(SS, TT, w_mc, cmap="RdBu_r", vmin=-vmax, vmax=vmax, shading="auto")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axhline(0.707, color="k", ls="--", lw=1.0, label=r"Metacal $T/T_{\rm PSF}=0.707$")
    ax.set_xlabel("Measured S/N")
    ax.set_ylabel(r"Measured $T / T_{\rm PSF}$")
    ax.set_title(r"(d) Learned $\log_{10}(w / w_{\rm med})$: `mcal_0.707` ($r=23$)")
    ax.legend(loc="lower right", fontsize=8)
    fig.colorbar(im2, ax=ax, label=r"$\log_{10}(w/w_{\rm med})$")

    fig.suptitle("UNIONS MegaCam Selection & Weight Optimisation: Decoupled genshear vs Metacal", fontsize=13, fontweight="bold")
    f1 = FIG_DIR / "r1_w15_selection_optimisation_paths_and_weights.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)
    log(f"Wrote {f1}")

    # ------------------------------------------------------------------
    # Figure 2: Disjoint 10-tile Balrog oracle closure & gradient check
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.8), constrained_layout=True)
    bins_x = np.arange(1, 5)

    # (a) Per-bin n_eff closure (fiducial & opt_weights)
    ax = axes[0, 0]
    for est, dx in (("gs_0.4_smooth", -0.14), ("mcal_0.707", +0.14)):
        c = colors[est]
        cl = results["estimators"][est]["closure"]
        for sel_k, mk, alpha in (("fiducial_uniform", "o", 0.55), ("opt_weights", "s", 1.0)):
            or_f = cl[sel_k]["oracle"]["full"]["n_eff"]
            or_e = cl[sel_k]["oracle"]["jk_err"]["n_eff"]
            em_f = cl[sel_k]["emulator"]["n_eff"]
            ax.errorbar(bins_x + dx, or_f, yerr=or_e, fmt=mk, color=c, alpha=alpha, capsize=3, ms=5.5,
                        label=f"{est} {sel_k.replace('_', ' ')} (oracle)")
            ax.scatter(bins_x + dx, em_f, marker="x", s=55, color="k", alpha=alpha, zorder=5)
    ax.set_xticks(bins_x)
    ax.set_xticklabels(["S1", "S2", "S3", "S4"])
    ax.set_ylabel(r"$n_{\rm eff}$ [arcmin$^{-2}$]")
    ax.set_title(r"(a) Per-bin $n_{\rm eff}$: oracle (pts) vs emulator ($\times$)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, frameon=True)

    # (b) Per-bin R_total and R_sel closure (testing bin-4 shortfall!)
    ax = axes[0, 1]
    for est, dx in (("gs_0.4_smooth", -0.14), ("mcal_0.707", +0.14)):
        c = colors[est]
        cl = results["estimators"][est]["closure"]["opt_weights"]
        ax.errorbar(bins_x + dx, cl["oracle"]["full"]["R_total"], yerr=cl["oracle"]["jk_err"]["R_total"],
                    fmt="o", color=c, capsize=3, ms=5.5, label=f"{est} $R_{{\\rm tot}}$ (oracle)")
        ax.scatter(bins_x + dx, cl["emulator"]["R_total"], marker="x", s=60, color="k", zorder=5)
        ax.errorbar(bins_x + dx, cl["oracle"]["full"]["R_sel"], yerr=cl["oracle"]["jk_err"]["R_sel"],
                    fmt="^", color=c, alpha=0.65, capsize=3, ms=5.0, label=f"{est} $R_{{\\rm sel}}$ (oracle)")
        ax.scatter(bins_x + dx, cl["emulator"]["R_sel"], marker="+", s=60, color="k", zorder=5)
    ax.axhline(0.0, color="gray", lw=0.8, ls="--")
    ax.set_xticks(bins_x)
    ax.set_xticklabels(["S1", "S2", "S3", "S4"])
    ax.set_ylabel(r"Shear response $R_{\rm tot}$, $R_{\rm sel}$")
    ax.set_title(r"(b) Response closure at opt weights ($\times/+$ = emulator)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, frameon=True)

    # (c) Per-bin magnification slope d ln N / d kappa closure
    ax = axes[0, 2]
    for est, dx in (("gs_0.4_smooth", -0.14), ("mcal_0.707", +0.14)):
        c = colors[est]
        cl = results["estimators"][est]["closure"]
        for sel_k, mk, alpha in (("fiducial_uniform", "o", 0.55), ("opt_weights", "s", 1.0)):
            ax.errorbar(bins_x + dx, cl[sel_k]["oracle"]["full"]["magnification_slope"],
                        yerr=cl[sel_k]["oracle"]["jk_err"]["magnification_slope"],
                        fmt=mk, color=c, alpha=alpha, capsize=3, ms=5.5,
                        label=f"{est} {sel_k.replace('_', ' ')}")
            ax.scatter(bins_x + dx, cl[sel_k]["emulator"]["magnification_slope"], marker="x", s=55, color="k", alpha=alpha, zorder=5)
    ax.set_xticks(bins_x)
    ax.set_xticklabels(["S1", "S2", "S3", "S4"])
    ax.set_ylabel(r"$\mathrm{d}\ln N / \mathrm{d}\kappa$")
    ax.set_title(r"(c) Magnification slope: Balrog $\pm\delta\kappa$ vs JVP ($\times$)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.2, frameon=True)

    # (d) Marginalized sigma(S_8) closure across all 5 selections
    ax = axes[1, 0]
    sel_order = ["fiducial_uniform", "inv_var", "opt_cuts", "opt_weights", "fixed_prior"]
    sel_lbls = ["Fid.\nunif.", "Inv-\nvar", "Opt.\ncuts", "Opt.\nweights", "Fixed-\nprior"]
    x_sel = np.arange(len(sel_order))
    for est, dx in (("gs_0.4_smooth", -0.16), ("mcal_0.707", +0.16)):
        c = colors[est]
        cl = results["estimators"][est]["closure"]
        y_or = [cl[k]["oracle"]["full"]["sigma_s8"] for k in sel_order]
        e_or = [cl[k]["oracle"]["jk_err"]["sigma_s8"] for k in sel_order]
        ax.errorbar(x_sel + dx, y_or, yerr=e_or, fmt="o", color=c, capsize=3.5, ms=6.0, label=f"{est} (oracle)")
        y_em = [cl[k]["emulator"]["sigma_s8"] if cl[k]["emulator"] is not None else np.nan for k in sel_order]
        ax.scatter(x_sel + dx, y_em, marker="D", s=38, facecolors="none", edgecolors="k", lw=1.2, zorder=6,
                   label=f"{est} (emulator)" if est == "gs_0.4_smooth" else None)
    ax.set_xticks(x_sel)
    ax.set_xticklabels(sel_lbls)
    ax.set_ylabel(r"Marginalised $\sigma(S_8)$")
    ax.set_title(r"(d) $\sigma(S_8)$ closure across 5 selections ($\diamond$ = emulator)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, frameon=True)

    # (e) & (f) Gradient check: jax.grad vs central finite differences along S/N_min and r_max
    for panel_idx, (param_key, xlabel, title) in enumerate(
        [("snr_min", r"$(\mathrm{S/N})_{\min}$", r"(e) Gradient check: $\partial\sigma(S_8)/\partial(\mathrm{S/N})_{\min}$"),
         ("r_max", r"$r_{\max}$ [mag]", r"(f) Gradient check: $\partial\sigma(S_8)/\partial r_{\max}$")],
        start=1,
    ):
        ax = axes[1, panel_idx]
        for est in ESTIMATORS:
            c = colors[est]
            gc = results["estimators"][est]["grad_check"][param_key]
            ax.plot(gc["grid"], gc["jax_grad"], "-", lw=2.0, color=c, label=f"{est} jax.grad")
            ax.scatter(gc["grid"], gc["fd_grad"], s=36, facecolors="none", edgecolors=c, lw=1.3, label=f"{est} central FD")
        ax.axhline(0.0, color="gray", lw=0.8, ls="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$\partial\sigma(S_8)/\partial\phi$")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5, frameon=True)

    fig.suptitle("Disjoint 10-Tile UNIONS Real-Sky Euclid DR1 Balrog Oracle Closure & Gradient Verification", fontsize=13, fontweight="bold")
    f2 = FIG_DIR / "r1_w15_balrog_oracle_closure_and_gradients.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)
    log(f"Wrote {f2}")


def main() -> None:
    t0 = time.perf_counter()
    cat = np.load(CATALOG_PATH)
    log(f"Loaded {CATALOG_PATH} (train={len(cat['tr_z']):,}, oracle={len(cat['or_z']):,})")

    pop_tr = _build_population(cat, "tr")
    pop_or = _build_population(cat, "or")
    spec = usel.default_unions_fisher_spec(n_ell=20)
    fid_total_neff = sum(usel.UNIONS_FIDUCIAL_NEFF)  # 4.08046 arcmin^-2

    results: dict = {
        "schema_version": "r1_w15_v1",
        "blinding_guardrail": "Strictly synthetic/injected Balrog + Euclid DR1 Wide North morphology + Fisher forecasts; ZERO real UNIONS galaxy shear, ZERO unblinded cosmology, ZERO Euclid Q1.",
        "n_tiles_total": int(len(cat["tile_ids"])),
        "n_tiles_train": 10,
        "n_tiles_oracle": 10,
        "n_train": int(len(cat["tr_z"])),
        "n_oracle": int(len(cat["or_z"])),
        "unions_area_deg2": usel.UNIONS_AREA_DEG2,
        "estimators": {},
    }

    # Anchor parent density_scale so mcal_0.707 at UNIONS fiducial cuts matches UNIONS 4.080 arcmin^-2
    mc_or_tmp = _oracle_dict(cat, "mcal_0.707")
    p_mc = usel.unions_prior_for_estimator("mcal_0.707")
    w_fid_mc = _cut_weight(
        mc_or_tmp["det_ns"], mc_or_tmp["mag_r_ns"], mc_or_tmp["s2n_ns"], mc_or_tmp["t_ratio_ns"], p_mc.fiducial_cuts
    )
    pw_or = mc_or_tmp["pop_weight"]
    frac_fid_mc = float(np.sum(pw_or * w_fid_mc) / np.sum(pw_or))
    density_scale = fid_total_neff / max(frac_fid_mc, 1e-6)
    results["parent_density_scale_arcmin2"] = float(density_scale)
    log(f"Calibrated parent density_scale = {density_scale:.3f} arcmin^-2 (mcal fiducial frac={frac_fid_mc:.4f} -> {fid_total_neff:.3f} arcmin^-2)")

    for est_i, est in enumerate(ESTIMATORS):
        t_e = time.perf_counter()
        prior = usel.unions_prior_for_estimator(est)
        model = fit_unions_transfer_model(cat, est, seed=100 + 37 * est_i)

        cond_tr = {
            "z_edges": jnp.asarray(Z_EDGES, dtype=jnp.float64),
            "density_scale": jnp.asarray(density_scale, dtype=jnp.float64),
            "chunk_size": 2048,
        }
        cond_or = {
            "z_edges": jnp.asarray(Z_EDGES, dtype=jnp.float64),
            "density_scale": jnp.asarray(density_scale, dtype=jnp.float64),
            "chunk_size": 2048,
        }

        # Precompute caches for fast L-BFGS-B
        cond_tr_cuts = {**cond_tr, "outputs": ("mag_r", "log_s2n", "log_T_ratio")}
        cond_tr_cuts["cache"] = selection.prepare_sample_cache(model, pop_tr, cond_tr_cuts)
        cond_or_cuts = {**cond_or, "outputs": ("mag_r", "log_s2n", "log_T_ratio")}
        cond_or_cuts["cache"] = selection.prepare_sample_cache(model, pop_or, cond_or_cuts)

        # 1. Fiducial evaluation (for fixed-prior anchor)
        loss_tr, eval_tr = usel.build_selection_objective(
            model, pop_tr, cond_tr_cuts, prior, mode="cuts", fisher_spec=spec, n_quad=4
        )
        ev_fid_tr = eval_tr(jnp.asarray(prior.fiducial_cuts, dtype=jnp.float64))
        fixed_sigmas = (ev_fid_tr["honest_sigma_dz"], ev_fid_tr["honest_sigma_m"])

        # 2. Gradient check (exact jax.grad vs central finite difference)
        vg_tr = jax.jit(jax.value_and_grad(loss_tr))
        base_pt = np.array([23.6, 15.0, 0.75], dtype=np.float64)
        grad_check = {}
        for idx_p, (pname, grid, eps) in enumerate(
            [
                ("r_max", np.linspace(22.6, 24.4, 7), 1e-3),
                ("snr_min", np.linspace(11.0, 26.0, 7), 1e-2),
                ("t_ratio_min", np.linspace(0.55, 1.35, 7), 1e-3),
            ]
        ):
            g_jax = []
            g_fd = []
            for val in grid:
                pt = base_pt.copy()
                pt[idx_p] = val
                _, gv = vg_tr(jnp.asarray(pt, dtype=jnp.float64))
                g_jax.append(float(gv[idx_p]))
                pt_p, pt_m = pt.copy(), pt.copy()
                pt_p[idx_p] += eps
                pt_m[idx_p] -= eps
                fp, _ = vg_tr(jnp.asarray(pt_p, dtype=jnp.float64))
                fm, _ = vg_tr(jnp.asarray(pt_m, dtype=jnp.float64))
                g_fd.append(float((fp - fm) / (2.0 * eps)))
            g_jax_arr, g_fd_arr = np.array(g_jax), np.array(g_fd)
            rel_l2 = float(np.linalg.norm(g_jax_arr - g_fd_arr) / max(np.linalg.norm(g_fd_arr), 1e-12))
            grad_check[pname] = {
                "grid": grid.tolist(),
                "jax_grad": g_jax,
                "fd_grad": g_fd,
                "rel_l2_diff": rel_l2,
            }
        log(
            f"[{est}] Grad check rel_L2: r_max={grad_check['r_max']['rel_l2_diff']:.2e}, "
            f"snr_min={grad_check['snr_min']['rel_l2_diff']:.2e}, t_ratio_min={grad_check['t_ratio_min']['rel_l2_diff']:.2e}"
        )

        # 3. Optimisations: global cuts (2 starts), 9-param smooth weights, fixed-prior control
        fid_start = [prior.fiducial_cuts[0] - 0.1, prior.fiducial_cuts[1] + 0.5, prior.fiducial_cuts[2] + 0.03]
        bright_start = [22.9, 22.0, 1.15]
        fixed_start = [23.2, 18.0, 0.95]

        opt_cuts_fid = usel.optimise_global_cuts(
            model, pop_tr, cond_tr_cuts, prior, fid_start, fisher_spec=spec, maxiter=35, n_quad=4
        )
        opt_cuts_bright = usel.optimise_global_cuts(
            model, pop_tr, cond_tr_cuts, prior, bright_start, fisher_spec=spec, maxiter=35, n_quad=4
        )
        opt_fixed = usel.optimise_global_cuts(
            model, pop_tr, cond_tr_cuts, prior, fixed_start, fisher_spec=spec,
            fixed_sigmas=fixed_sigmas, maxiter=30, n_quad=4
        )
        opt_weights = usel.optimise_smooth_weights(
            model, pop_tr, cond_tr_cuts, prior, base_cuts=prior.fiducial_cuts,
            fisher_spec=spec, maxiter=45, l2_reg=1e-5, n_quad=4
        )

        log(
            f"[{est}] Train opt sigma(S8): fid={float(ev_fid_tr['sigma_s8']):.5f}, "
            f"opt_cuts={opt_cuts_fid['summary']['sigma_s8']:.5f} (phi={np.round(opt_cuts_fid['phi_opt'], 3)}), "
            f"opt_cuts_bright={opt_cuts_bright['summary']['sigma_s8']:.5f} (phi={np.round(opt_cuts_bright['phi_opt'], 3)}), "
            f"opt_weights={opt_weights['summary']['sigma_s8']:.5f}, "
            f"fixed_prior_honest={opt_fixed['summary']['honest_sigma_s8']:.5f} (phi={np.round(opt_fixed['phi_opt'], 3)})"
        )

        # 4. Held-out 10-tile oracle closure + held-out emulator evaluation
        oracle_data = _oracle_dict(cat, est)
        _, eval_or_cuts = usel.build_selection_objective(
            model, pop_or, cond_or_cuts, prior, mode="cuts", fisher_spec=spec, n_quad=4
        )
        _, eval_or_w = usel.build_selection_objective(
            model, pop_or, cond_or_cuts, prior, mode="weights", base_cuts=prior.fiducial_cuts, fisher_spec=spec, n_quad=4
        )

        def _pack_em(ev):
            dz = np.diff(Z_EDGES)
            zm = 0.5 * (Z_EDGES[:-1] + Z_EDGES[1:])
            nz_np = np.asarray(ev["nz"], dtype=np.float64)
            z_mean = (nz_np @ (zm * dz)).tolist()
            return {
                "sigma_s8": float(ev["honest_sigma_s8"]),
                "fom_s8_om": float(ev["honest_fom_s8_om"]),
                "n_eff": [float(v) for v in ev["n_eff"]],
                "sigma_e": [float(v) for v in ev["sigma_e"]],
                "z_mean": z_mean,
                "R_gamma": [float(v) for v in ev["R_gamma"]],
                "R_sel": [float(v) for v in ev["R_sel"]],
                "R_total": [float(v) for v in ev["R_total"]],
                "magnification_slope": [float(v) for v in ev["magnification_slope"]],
                "sigma_dz": [float(v) for v in ev["honest_sigma_dz"]],
                "sigma_m": [float(v) for v in ev["honest_sigma_m"]],
            }

        phi_cuts_best = (
            opt_cuts_fid["phi_opt"]
            if opt_cuts_fid["summary"]["sigma_s8"] <= opt_cuts_bright["summary"]["sigma_s8"]
            else opt_cuts_bright["phi_opt"]
        )
        phi_w_best = opt_weights["phi_opt"]
        phi_fixed_best = opt_fixed["phi_opt"]

        selections = {
            "fiducial_uniform": (
                lambda d, m, s, t: _cut_weight(d, m, s, t, prior.fiducial_cuts),
                _pack_em(eval_or_cuts(jnp.asarray(prior.fiducial_cuts, dtype=jnp.float64))),
            ),
            "inv_var": (
                lambda d, m, s, t: _inv_var_weight(d, m, s, t, prior.fiducial_cuts),
                None,
            ),
            "opt_cuts": (
                lambda d, m, s, t: _cut_weight(d, m, s, t, phi_cuts_best),
                _pack_em(eval_or_cuts(jnp.asarray(phi_cuts_best, dtype=jnp.float64))),
            ),
            "opt_weights": (
                lambda d, m, s, t: _smooth_weight(d, m, s, t, phi_w_best, prior.fiducial_cuts),
                _pack_em(eval_or_w(jnp.asarray(phi_w_best, dtype=jnp.float64))),
            ),
            "fixed_prior": (
                lambda d, m, s, t: _cut_weight(d, m, s, t, phi_fixed_best),
                _pack_em(eval_or_cuts(jnp.asarray(phi_fixed_best, dtype=jnp.float64))),
            ),
        }

        closure_out = {}
        for sk, (wfn, em_pack) in selections.items():
            or_res = usel.evaluate_balrog_oracle(
                oracle_data,
                wfn,
                prior,
                z_edges=Z_EDGES,
                density_scale=density_scale,
                g_step=G_STEP_ORACLE[est],
                dkappa=0.02,
                fisher_spec=spec,
            )
            # Strip full 48-bin nz array from json for conciseness (keep z_mean)
            or_res["full"].pop("nz", None)
            closure_out[sk] = {"emulator": em_pack, "oracle": or_res}
            em_s8 = f"{em_pack['sigma_s8']:.5f}" if em_pack is not None else "   n/a "
            log(
                f"[{est}] Oracle {sk:16s}: em_s8={em_s8}, or_s8={or_res['full']['sigma_s8']:.5f}+/-{or_res['jk_err']['sigma_s8']:.5f}, "
                f"or_FoM={or_res['full']['fom_s8_om']:.1f}+/-{or_res['jk_err']['fom_s8_om']:.1f}, "
                f"S4 R_tot={or_res['full']['R_total'][3]:.3f} (R_sel={or_res['full']['R_sel'][3]:+.3f})"
            )

        results["estimators"][est] = {
            "prior": {
                "sigma_z0": prior.sigma_z0,
                "c_z": prior.c_z,
                "r_z0": prior.r_z0,
                "dr_z": prior.dr_z,
                "sigma_m0": prior.sigma_m0,
                "c_psf": prior.c_psf,
                "c_snr": prior.c_snr,
                "fiducial_cuts": list(prior.fiducial_cuts),
            },
            "grad_check": grad_check,
            "opt_cuts_fid": opt_cuts_fid,
            "opt_cuts_bright": opt_cuts_bright,
            "opt_weights": opt_weights,
            "opt_fixed_prior": opt_fixed,
            "closure": closure_out,
            "runtime_sec": time.perf_counter() - t_e,
        }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(_to_jsonable(results), f, indent=2)
    log(f"Saved {OUT_JSON}")

    _make_figures(results)
    log(f"Completed all stages in {time.perf_counter() - t0:.1f}s total.")


if __name__ == "__main__":
    main()
