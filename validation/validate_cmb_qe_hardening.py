"""Validate and benchmark bias-hardened and gradient-cleaned TT CMB lensing QEs.

Checks:
1. Analytic response matrix, effective response, and `N0` against `plancklens` at
   `nside = 512`, `lmax_cmb = 1024`, `lmin_cmb = 20`, `lmax_out = 512` for
   point-source-hardened (matched and unmatched), profile-hardened (Gaussian
   profile, FWHM 5 arcmin), and two-map gradient-cleaned TT estimators, plus
   alm-for-alm HEALPix reconstruction parity for point-source hardening and exact
   single-source cancellation on the Gauss-Legendre grid.
2. 24-realisation ensemble (matching `validation/validate_cmb_lensing_qe.py`):
   unbiased cross-spectrum closure on clean maps, and toy tSZ-like correlated
   foreground bias mitigation for plain, point-source-hardened, profile-hardened,
   and gradient-cleaned TT estimators.
3. 12-realisation unlensed Gaussian ensemble verifying simulated noise power
   against analytic `N0` for all four estimators.
4. Steady-state wall-clock speed and peak RSS (`VmHWM`) in isolated 2-thread
   processes against `plancklens` at `nside = 512`.

Outputs `validation/results/cmb_qe_hardening.json` and `docs/figures/cmb_qe_hardening.png`.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
STYLE = REPO / "docs" / "assets" / "narcissus.mplstyle"
OUT_JSON = REPO / "validation" / "results" / "cmb_qe_hardening.json"
FIG_OUT = REPO / "docs" / "figures" / "cmb_qe_hardening.png"

NSIDE = 512
LMAX_UNL = 1200
LMAX_C = 1024
LMIN_C = 20
LMAX_O = 512


def _peak_rss_gib() -> float:
    with open("/proc/self/status", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0**2
    return float("nan")


def _noise_and_beam(lmax: int, nlev_t_uk_arcmin: float, fwhm_arcmin: float) -> tuple[np.ndarray, np.ndarray]:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sigma = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    bl = np.exp(-0.5 * ls * (ls + 1.0) * sigma * sigma)
    nl_t = np.full(lmax + 1, (nlev_t_uk_arcmin * math.radians(1.0 / 60.0)) ** 2, dtype=np.float64)
    return bl, nl_t


def _gaussian_profile(lmax: int, fwhm_arcmin: float) -> np.ndarray:
    ls = np.arange(lmax + 1, dtype=np.float64)
    sigma = math.radians(fwhm_arcmin / 60.0) / math.sqrt(8.0 * math.log(2.0))
    return np.exp(-0.5 * ls * (ls + 1.0) * sigma * sigma)


def _bin_spec(ells: np.ndarray, cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = 2.0 * ells + 1.0
    centers, vals = [], []
    for lo, hi in itertools.pairwise(edges):
        sel = (ells >= lo) & (ells < hi)
        centers.append(np.sum(w[sel] * ells[sel]) / np.sum(w[sel]))
        vals.append(np.sum(w[sel] * cl[sel]) / np.sum(w[sel]))
    return np.asarray(centers), np.asarray(vals)


def _run_ref_dump(scratch: Path, spec_path: Path, parity_inputs: Path) -> None:
    import healpy as hp
    from plancklens import nhl, qest, qresp

    spec = np.load(spec_path)
    tlm = np.load(parity_inputs)["tlm"]
    bl, nl_t = _noise_and_beam(LMAX_C, 10.0, 2.0)
    _, nl_g = _noise_and_beam(LMAX_C, 20.0, 2.0)
    cl_w = {"tt": spec["len_tt"][: LMAX_C + 1].copy()}
    cl_t = {"tt": cl_w["tt"] + nl_t / bl**2}
    cl_tg = {"tt": cl_w["tt"] + nl_g / bl**2}
    cl_tx = {"tt": cl_w["tt"].copy()}

    ls = np.arange(LMAX_C + 1, dtype=np.float64)
    mask = ls >= LMIN_C
    fal = {"tt": np.where(mask & (cl_t["tt"] > 0), 1.0 / np.where(cl_t["tt"] > 0, cl_t["tt"], 1.0), 0.0)}
    fal_g = {"tt": np.where(mask & (cl_tg["tt"] > 0), 1.0 / np.where(cl_tg["tt"] > 0, cl_tg["tt"], 1.0), 0.0)}

    # Point-source hardening (matched and unmatched)
    cl_cmb_u = {"tt": cl_w["tt"] * 1.05}
    fal_u = {"tt": fal["tt"] * 1.1}
    r_pp = qresp.get_response("ptt", LMAX_C, "p", cl_w, cl_w, fal, lmax_qlm=LMAX_O)[0]
    r_ps = qresp.get_response("ptt", LMAX_C, "s", cl_w, cl_w, fal, lmax_qlm=LMAX_O)[0]
    r_sp = qresp.get_response("stt", LMAX_C, "p", cl_w, cl_w, fal, lmax_qlm=LMAX_O)[0]
    r_ss = qresp.get_response("stt", LMAX_C, "s", cl_w, cl_w, fal, lmax_qlm=LMAX_O)[0]
    r_bh = qresp.get_response("ptt_bh_s", LMAX_C, "p", cl_w, cl_w, fal, lmax_qlm=LMAX_O)[0]

    r_pp_u = qresp.get_response("ptt", LMAX_C, "p", cl_w, cl_cmb_u, fal, lmax_qlm=LMAX_O)[0]
    r_sp_u = qresp.get_response("stt", LMAX_C, "p", cl_w, cl_cmb_u, fal, lmax_qlm=LMAX_O)[0]
    n_pp_u = nhl.get_nhl("ptt", "ptt", cl_w, fal_u, LMAX_C, LMAX_C, lmax_out=LMAX_O)[0]
    n_ps_u = nhl.get_nhl("ptt", "stt", cl_w, fal_u, LMAX_C, LMAX_C, lmax_out=LMAX_O)[0]
    n_ss_u = nhl.get_nhl("stt", "stt", cl_w, fal_u, LMAX_C, LMAX_C, lmax_out=LMAX_O)[0]

    # Profile hardening (exact identity: scale fal by u for r_ps/r_sp, by u^2 for r_ss)
    u = _gaussian_profile(LMAX_C, 5.0)
    uf = {"tt": fal["tt"] * u}
    u2f = {"tt": fal["tt"] * u * u}
    rp_ps = qresp.get_response("ptt", LMAX_C, "s", cl_w, cl_w, uf, lmax_qlm=LMAX_O)[0]
    rp_ss = qresp.get_response("stt", LMAX_C, "s", cl_w, cl_w, u2f, lmax_qlm=LMAX_O)[0]

    # Two-map gradient-cleaned TT
    ivf_12 = {"tt": fal["tt"] * fal_g["tt"] * cl_tx["tt"]}
    r_gc = qresp.get_response("ptt", LMAX_C, "p", cl_w, cl_w, fal, fal_leg2=fal_g, lmax_qlm=LMAX_O)[0]
    n_gc = nhl.get_nhl(
        "ptt", "ptt", cl_w, fal, LMAX_C, LMAX_C, lmax_out=LMAX_O,
        cls_ivfs_bb=fal_g, cls_ivfs_ab=ivf_12, cls_ivfs_ba=ivf_12,
    )[0]

    # Alm-for-alm HEALPix PSH reconstruction
    tbar = hp.almxfl(tlm, fal["tt"])
    gp, _ = qest.eval_qe("ptt", LMAX_C, cl_w, lambda _f: tbar, nside=NSIDE, lmax_qlm=LMAX_O, verbose=False)
    gs, _ = qest.eval_qe("stt", LMAX_C, cl_w, lambda _f: tbar, nside=NSIDE, lmax_qlm=LMAX_O, verbose=False)

    np.savez(
        scratch / "ref_hardening.npz",
        r_pp=r_pp, r_ps=r_ps, r_sp=r_sp, r_ss=r_ss, r_bh=r_bh,
        r_pp_u=r_pp_u, r_sp_u=r_sp_u, n_pp_u=n_pp_u, n_ps_u=n_ps_u, n_ss_u=n_ss_u,
        rp_ps=rp_ps, rp_ss=rp_ss,
        r_gc=r_gc, n_gc=n_gc,
        gp=gp, gs=gs,
    )


def _run_bench_case(code: str, task: str, nthreads: int, spec_path: Path) -> dict:
    spec = np.load(spec_path)
    bl, nl_t = _noise_and_beam(LMAX_C, 10.0, 2.0)
    _, nl_g = _noise_and_beam(LMAX_C, 20.0, 2.0)
    cl_w = {"tt": spec["len_tt"][: LMAX_C + 1].copy()}
    cl_t = {"tt": cl_w["tt"] + nl_t / bl**2}
    cl_tg = {"tt": cl_w["tt"] + nl_g / bl**2}
    cl_tx = {"tt": cl_w["tt"].copy()}
    u = _gaussian_profile(LMAX_C, 5.0)
    n_rep = 3

    if code == "narcissus":
        import jax
        import jax.numpy as jnp

        jax.config.update("jax_enable_x64", True)
        from narcissus.fields import cmb

        k1, k2 = jax.random.split(jax.random.key(0))
        t1 = cmb.gaussian_alm(cl_t["tt"], key=k1, lmax=LMAX_C)
        t2 = cmb.gaussian_alm(cl_tg["tt"], key=k2, lmax=LMAX_C)

        if task == "qe_plain":
            rk, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", nthreads=nthreads)
            rk_j = jnp.asarray(rk)
            fn = jax.jit(lambda x: cmb.reconstruct_cmb_lensing(x, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=rk_j, input_is_alm=True, return_alm=True, nthreads=nthreads))
            fn(t1).block_until_ready()
            call = lambda: fn(t1).block_until_ready()
        elif task == "qe_psh":
            rm, _, _ = cmb.qe_hardened_response_n0(cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
            rm_j = jnp.asarray(rm)
            fn = jax.jit(lambda x: cmb.reconstruct_cmb_lensing_hardened(x, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_j, input_is_alm=True, return_alm=True, nthreads=nthreads))
            fn(t1).block_until_ready()
            call = lambda: fn(t1).block_until_ready()
        elif task == "qe_prh":
            rm, _, _ = cmb.qe_hardened_response_n0(cl_w, cl_t, profile_ell=u, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
            rm_j, u_j = jnp.asarray(rm), jnp.asarray(u)
            fn = jax.jit(lambda x: cmb.reconstruct_cmb_lensing_hardened(x, cl_w, cl_t, profile_ell=u_j, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_j, input_is_alm=True, return_alm=True, nthreads=nthreads))
            fn(t1).block_until_ready()
            call = lambda: fn(t1).block_until_ready()
        elif task == "qe_gc":
            rk, _ = cmb.qe_response_n0(cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", cls_total_grad=cl_tg, cls_total_cross=cl_tx, nthreads=nthreads)
            rk_j = jnp.asarray(rk)
            fn = jax.jit(lambda x, y: cmb.reconstruct_cmb_lensing(x, cl_w, cl_t, grad_map=y, cls_total_grad=cl_tg, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=rk_j, input_is_alm=True, return_alm=True, nthreads=nthreads))
            fn(t1, t2).block_until_ready()
            call = lambda: fn(t1, t2).block_until_ready()
        elif task == "norm_psh":
            cmb.qe_hardened_response_n0(cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
            call = lambda: cmb.qe_hardened_response_n0(cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nthreads)
        else:
            raise ValueError(task)
    else:
        import healpy as hp
        from plancklens import qest, qresp

        rng = np.random.default_rng(0)
        ell, _ = hp.Alm.getlm(LMAX_C)
        tlm = (rng.standard_normal(len(ell)) + 1j * rng.standard_normal(len(ell))) * np.sqrt(cl_t["tt"][ell] / 2.0)
        ls = np.arange(LMAX_C + 1, dtype=np.float64)
        mask = ls >= LMIN_C
        fal = {"tt": np.where(mask & (cl_t["tt"] > 0), 1.0 / np.where(cl_t["tt"] > 0, cl_t["tt"], 1.0), 0.0)}
        tbar = hp.almxfl(tlm, fal["tt"])
        if task == "qe_psh":
            def call():
                qest.eval_qe("ptt", LMAX_C, cl_w, lambda _f: tbar, nside=NSIDE, lmax_qlm=LMAX_O, verbose=False)
                qest.eval_qe("stt", LMAX_C, cl_w, lambda _f: tbar, nside=NSIDE, lmax_qlm=LMAX_O, verbose=False)
            call()
        elif task == "norm_psh":
            def call():
                qresp.get_response("ptt_bh_s", LMAX_C, "p", cl_w, cl_w, fal, lmax_qlm=LMAX_O)
            call()
        else:
            raise ValueError(task)

    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        call()
        times.append(time.perf_counter() - t0)
    return {"code": code, "task": task, "median_s": float(np.median(times)), "peak_rss_gib": _peak_rss_gib()}


def _plot(data: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.style.use(str(STYLE))

    L = np.arange(LMAX_O + 1, dtype=np.float64)
    sel = (L >= 20) & (L <= 480)
    edges_n0 = np.array([20, 50, 90, 140, 210, 300, 400, 480])

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    labels = [
        ("plain", "Plain TT", "o", -6.0),
        ("psh", "Point-source hardened", "s", -2.0),
        ("prh", "Profile hardened", "^", 2.0),
        ("gc", "Gradient cleaned", "d", 6.0),
    ]

    import matplotlib.ticker as mticker

    ax = axes[0]
    ax.loglog(L[sel], data["cl_kk"][: LMAX_O + 1][sel], "k-", lw=1.3, label=r"$C_L^{\kappa\kappa}$")
    for key, lab, mk, _ in labels:
        line, = ax.loglog(L[sel], data[f"n0_{key}"][sel], lw=1.4, label=lab)
        bc, bm = _bin_spec(L, data[f"null_{key}_mean"], edges_n0)
        _, be = _bin_spec(L, data[f"null_{key}_err"], edges_n0)
        ax.errorbar(bc, bm, yerr=be, fmt=mk, ms=3.2, capsize=2, color=line.get_color())
    ax.set_xticks([20, 50, 100, 200, 400])
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel(r"Multipole $L$")
    ax.set_ylabel(r"$C_L^{\kappa\kappa},\; N_L^{(0),\kappa}$")
    ax.set_title(r"Analytic $N_L^{(0)}$ and 12 null sims")
    ax.legend(fontsize=7.5)

    for ax, suffix, title, ylim in (
        (axes[1], "clean", "Clean maps (24 sims)", (0.94, 1.06)),
        (axes[2], "tsz", "With toy tSZ foreground (24 sims)", (0.48, 1.12)),
    ):
        ax.axhline(1.0, color="k", lw=1.0, ls="--")
        for key, lab, mk, shift in labels:
            ax.errorbar(
                data["bc_x"] + shift,
                data[f"r_{key}_{suffix}"],
                yerr=data[f"re_{key}_{suffix}"],
                fmt=mk,
                ms=3.8,
                capsize=2.2,
                label=lab,
            )
        ax.set_xlabel(r"Multipole $L$")
        ax.set_ylabel(r"$\langle \hat\kappa \times \kappa_{\rm in}\rangle / \langle \kappa_{\rm in}^2\rangle$")
        ax.set_title(title)
        ax.set_ylim(*ylim)
        ax.legend(fontsize=7.5)

    fig.suptitle(
        r"TT lensing estimators at $\mathrm{nside}=512$, $\ell_{\rm CMB}\in[20,1024]$, $10\,\mu\mathrm{K}$-arcmin ($20\,\mu\mathrm{K}$-arcmin gradient leg)",
        y=1.01,
    )
    fig.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="all", choices=["all", "ref-dump", "bench-case", "replot"])
    parser.add_argument("--ref-python", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/venv-ref/bin/python")
    parser.add_argument("--plancklens-path", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/plancklens")
    parser.add_argument("--spec-path", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/val/camb_spectra.npz")
    parser.add_argument("--parity-inputs", default="/mnt/cail/tmp/narcissus-builds/cmb-lensing-qe/val/parity_inputs.npz")
    parser.add_argument("--scratch", default="/mnt/cail/tmp/narcissus-builds/cmb-qe-hardening")
    parser.add_argument("--nthreads", type=int, default=2)
    parser.add_argument("--nsim", type=int, default=24)
    parser.add_argument("--code", default="narcissus")
    parser.add_argument("--task", default="qe_psh")
    args = parser.parse_args()

    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    spec_path = Path(args.spec_path)
    parity_inputs = Path(args.parity_inputs)

    if args.mode == "ref-dump":
        _run_ref_dump(scratch, spec_path, parity_inputs)
        return
    if args.mode == "bench-case":
        print(json.dumps(_run_bench_case(args.code, args.task, args.nthreads, spec_path)))
        return
    if args.mode == "replot":
        _plot(dict(np.load(scratch / "plot_cache.npz")))
        print("Replotted", FIG_OUT)
        return

    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus.fields import cmb, sht

    nt = args.nthreads
    spec = dict(np.load(spec_path))
    bl, nl_t = _noise_and_beam(LMAX_C, 10.0, 2.0)
    _, nl_g = _noise_and_beam(LMAX_C, 20.0, 2.0)
    cl_w = {"tt": spec["len_tt"][: LMAX_C + 1].copy()}
    cl_t = {"tt": cl_w["tt"] + nl_t / bl**2}
    cl_tg = {"tt": cl_w["tt"] + nl_g / bl**2}
    cl_tx = {"tt": cl_w["tt"].copy()}

    print("1. Running plancklens reference parity...", flush=True)
    env_ref = os.environ.copy()
    env_ref["OMP_NUM_THREADS"] = str(nt)
    env_ref["PYTHONPATH"] = f"{args.plancklens_path}:{env_ref.get('PYTHONPATH', '')}".rstrip(":")
    subprocess.run(
        [
            args.ref_python, str(Path(__file__).resolve()),
            "--mode", "ref-dump", "--scratch", str(scratch),
            "--spec-path", str(spec_path), "--parity-inputs", str(parity_inputs),
        ],
        check=True,
        env=env_ref,
    )
    ref = np.load(scratch / "ref_hardening.npz")
    L = np.arange(LMAX_O + 1, dtype=np.float64)
    f_l = 0.5 * L * (L + 1.0)
    sel = L >= 2

    def _rel(a, b):
        return float(np.max(np.abs(a[sel] - b[sel]) / np.abs(b[sel])))

    rm_ps, r_ps_bh, n_ps_bh = cmb.qe_hardened_response_n0(
        cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nt
    )
    r_bh_ref_k = ref["r_bh"] / np.where(sel, f_l, 1.0)
    n_bh_ref_k = ref["r_bh"] / np.where(sel, r_bh_ref_k**2, 1.0)

    # Unmatched PSH
    fal = cmb._build_ivf_filter_np(cl_t, LMIN_C, LMAX_C, "tt")
    cl_cmb_u = {"tt": cl_w["tt"] * 1.05}
    fal_u = {"tt": fal["tt"] * 1.1}
    _, r_ps_u, n_ps_u = cmb.qe_hardened_response_n0(
        cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O,
        cls_cmb=cl_cmb_u, cls_ivfs=fal_u, nthreads=nt,
    )
    alpha_ref = ref["r_ps"] / np.where(ref["r_ss"] != 0, ref["r_ss"], 1.0)
    r_bh_u_ref = (ref["r_pp_u"] - alpha_ref * ref["r_sp_u"]) / np.where(sel, f_l, 1.0)
    n_bh_u_ref = (ref["n_pp_u"] - 2.0 * alpha_ref * ref["n_ps_u"] + alpha_ref**2 * ref["n_ss_u"]) / np.where(sel, r_bh_u_ref**2, 1.0)

    # Profile-hardened parity (5 arcmin Gaussian)
    u5 = _gaussian_profile(LMAX_C, 5.0)
    rm_p5, r_p5, _n_p5 = cmb.qe_hardened_response_n0(
        cl_w, cl_t, profile_ell=u5, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nt
    )
    rp_bh_ref = (ref["r_pp"] - ref["rp_ps"] ** 2 / np.where(ref["rp_ss"] != 0, ref["rp_ss"], 1.0)) / np.where(sel, f_l, 1.0)

    # Gradient-cleaned parity
    r_gc, n_gc = cmb.qe_response_n0(
        cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O,
        estimator="tt", cls_total_grad=cl_tg, cls_total_cross=cl_tx, nthreads=nt,
    )
    r_gc_ref = ref["r_gc"] / np.where(sel, f_l, 1.0)
    n_gc_ref = ref["n_gc"] / np.where(sel, r_gc_ref**2, 1.0)

    # Alm-for-alm HEALPix PSH reconstruction
    tlm = jnp.asarray(np.load(parity_inputs)["tlm"])
    kh_psh_hp = np.asarray(
        cmb.reconstruct_cmb_lensing_hardened(
            tlm, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O,
            response_matrix=rm_ps, input_is_alm=True, return_alm=True,
            grid="healpix", nside_qe=NSIDE, nthreads=nt,
        )
    )
    g_bh_ref = ref["gp"] - np.asarray(sht.almxfl(jnp.asarray(ref["gs"]), jnp.asarray(alpha_ref), lmax=LMAX_O))
    inv_rbh = np.where(sel & (r_bh_ref_k != 0), 1.0 / np.where(sel & (r_bh_ref_k != 0), r_bh_ref_k, 1.0), 0.0)
    kh_psh_ref = np.asarray(sht.almxfl(jnp.asarray(g_bh_ref), jnp.asarray(inv_rbh), lmax=LMAX_O))

    # Exact single-source cancellation on GL grid
    r_plain, n_plain = cmb.qe_response_n0(
        cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", nthreads=nt
    )
    ell_c, m_c = sht.alm_ell_m(LMAX_C)
    delta_alm = np.where(m_c == 0, np.sqrt((2.0 * ell_c + 1.0) / (4.0 * math.pi)), 0.0).astype(np.complex128)
    null_ps = float(
        np.linalg.norm(np.asarray(cmb.reconstruct_cmb_lensing_hardened(jnp.asarray(delta_alm), cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_ps, input_is_alm=True, return_alm=True, nthreads=nt)))
        / np.linalg.norm(np.asarray(cmb.reconstruct_cmb_lensing(jnp.asarray(delta_alm), cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_plain, input_is_alm=True, return_alm=True, nthreads=nt)))
    )
    prof_alm = delta_alm * u5[ell_c]
    null_p5 = float(
        np.linalg.norm(np.asarray(cmb.reconstruct_cmb_lensing_hardened(jnp.asarray(prof_alm), cl_w, cl_t, profile_ell=u5, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_p5, input_is_alm=True, return_alm=True, nthreads=nt)))
        / np.linalg.norm(np.asarray(cmb.reconstruct_cmb_lensing(jnp.asarray(prof_alm), cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_plain, input_is_alm=True, return_alm=True, nthreads=nt)))
    )

    parity = {
        "psh_R_ks": _rel(rm_ps[0, 1], ref["r_ps"]),
        "psh_R_ss": _rel(rm_ps[1, 1], ref["r_ss"]),
        "psh_R_bh": _rel(r_ps_bh, r_bh_ref_k),
        "psh_N0_bh": _rel(n_ps_bh, n_bh_ref_k),
        "psh_R_bh_unmatched": _rel(r_ps_u, r_bh_u_ref),
        "psh_N0_bh_unmatched": _rel(n_ps_u, n_bh_u_ref),
        "psh_alm_rel_hp": float(np.linalg.norm(kh_psh_hp - kh_psh_ref) / np.linalg.norm(kh_psh_ref)),
        "prh_R_ks": _rel(rm_p5[0, 1], ref["rp_ps"]),
        "prh_R_ss": _rel(rm_p5[1, 1], ref["rp_ss"]),
        "prh_R_bh": _rel(r_p5, rp_bh_ref),
        "gc_R": _rel(r_gc, r_gc_ref),
        "gc_N0": _rel(n_gc, n_gc_ref),
        "single_point_source_residual_gl": null_ps,
        "single_gaussian_profile_residual_gl": null_p5,
    }
    print("   parity:", json.dumps(parity, indent=2), flush=True)

    # Estimate empirical effective profile u_l = sqrt(<C_l^{fg}>) on 4 independent seeds
    print("2. Estimating toy tSZ profile and building hardened responses...", flush=True)
    sigma_k = math.sqrt(float(np.sum((2 * np.arange(LMAX_C + 1) + 1) * spec["kk"][: LMAX_C + 1]) / (4 * math.pi)))
    fg_cls = []
    for s in range(4):
        ka = cmb.gaussian_alm(spec["kk"][: LMAX_C + 1], key=jax.random.key(90_000 + s), lmax=LMAX_C)
        km = sht.alm2map(ka, NSIDE, lmax=LMAX_C, spin=0, nthreads=nt)
        raw = -jnp.maximum(km - 1.5 * sigma_k, 0.0) ** 2
        raw = raw - jnp.mean(raw)
        raw = raw * (15.0 / jnp.std(raw))
        fg_cls.append(np.asarray(sht.alm2cl(sht.map2alm(raw, LMAX_C, spin=0, niter=1, nthreads=nt), lmax=LMAX_C)))
    u_tsz = np.sqrt(np.maximum(np.mean(fg_cls, axis=0), 0.0))
    u_tsz /= np.max(u_tsz[LMIN_C:])
    rm_prh, _, n_prh = cmb.qe_hardened_response_n0(
        cl_w, cl_t, profile_ell=u_tsz, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, nthreads=nt
    )

    print(f"3. Running {args.nsim}-sim ensemble (clean + toy tSZ) and 12 null sims...", flush=True)
    bl_j = jnp.asarray(bl)
    u_tsz_j = jnp.asarray(u_tsz)
    r_plain_j = jnp.asarray(r_plain)
    r_gc_j = jnp.asarray(r_gc)
    rm_ps_j = jnp.asarray(rm_ps)
    rm_prh_j = jnp.asarray(rm_prh)

    lens_jit = jax.jit(lambda a, k: cmb.lens_cmb(a, k, nside=NSIDE, lmax_cmb=LMAX_UNL, lmax_kappa=LMAX_C, kappa_is_alm=True, epsilon=1e-7, nthreads=nt))
    obs_jit = jax.jit(lambda m, fg, k, nl: cmb.observe_cmb_maps(m, beam_ell=bl_j, foreground=fg, noise_cl=nl, key=k, lmax=LMAX_C, niter=3, nthreads=nt))
    qe_plain_jit = jax.jit(lambda m: cmb.reconstruct_cmb_lensing(m, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", beam_ell=bl_j, response=r_plain_j, return_alm=True, niter=3, nthreads=nt))
    qe_psh_jit = jax.jit(lambda m: cmb.reconstruct_cmb_lensing_hardened(m, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, beam_ell=bl_j, response_matrix=rm_ps_j, return_alm=True, niter=3, nthreads=nt))
    qe_prh_jit = jax.jit(lambda m: cmb.reconstruct_cmb_lensing_hardened(m, cl_w, cl_t, profile_ell=u_tsz_j, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, beam_ell=bl_j, response_matrix=rm_prh_j, return_alm=True, niter=3, nthreads=nt))
    qe_gc_jit = jax.jit(lambda m, mg: cmb.reconstruct_cmb_lensing(m, cl_w, cl_t, grad_map=mg, cls_total_grad=cl_tg, beam_ell=bl_j, beam_grad_ell=bl_j, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_gc_j, return_alm=True, niter=3, nthreads=nt))

    # Alm-input JITs for null N0 check
    qe_plain_a = jax.jit(lambda a: cmb.reconstruct_cmb_lensing(a, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_plain_j, input_is_alm=True, return_alm=True, nthreads=nt))
    qe_psh_a = jax.jit(lambda a: cmb.reconstruct_cmb_lensing_hardened(a, cl_w, cl_t, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_ps_j, input_is_alm=True, return_alm=True, nthreads=nt))
    qe_prh_a = jax.jit(lambda a: cmb.reconstruct_cmb_lensing_hardened(a, cl_w, cl_t, profile_ell=u_tsz_j, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, response_matrix=rm_prh_j, input_is_alm=True, return_alm=True, nthreads=nt))
    qe_gc_a = jax.jit(lambda a, ag: cmb.reconstruct_cmb_lensing(a, cl_w, cl_t, grad_map=ag, cls_total_grad=cl_tg, lmax_cmb=LMAX_C, lmin_cmb=LMIN_C, lmax_out=LMAX_O, estimator="tt", response=r_gc_j, input_is_alm=True, return_alm=True, nthreads=nt))

    keys_est = ("plain", "psh", "prh", "gc")
    xk_clean = {k: [] for k in keys_est}
    xk_tsz = {k: [] for k in keys_est}
    null_cl = {k: [] for k in keys_est}
    kk_in_list = []

    zero_fg = jnp.zeros(sht.nside2npix(NSIDE), dtype=jnp.float64)
    nl_t_j = jnp.asarray(nl_t)
    nl_g_j = jnp.asarray(nl_g)
    tsz_amp = None

    for i in range(args.nsim):
        kc, kk, kn, kng = jax.random.split(jax.random.key(10_000 + i), 4)
        alm_u = cmb.cmb_alm(spec["unl_tt"], key=kc, lmax=LMAX_UNL)
        kap_alm = cmb.gaussian_alm(spec["kk"][: LMAX_C + 1], key=kk, lmax=LMAX_C)
        kap_alm_o = cmb._truncate_alm(kap_alm, LMAX_C, LMAX_O)
        kk_in_list.append(np.asarray(sht.alm2cl(kap_alm_o, lmax=LMAX_O)))

        t_len = lens_jit(alm_u, kap_alm)
        obs_c = obs_jit(t_len, zero_fg, kn, nl_t_j)
        obs_g = obs_jit(t_len, zero_fg, kng, nl_g_j)

        xk_clean["plain"].append(np.asarray(sht.alm2cl(qe_plain_jit(obs_c), kap_alm_o, lmax=LMAX_O)))
        xk_clean["psh"].append(np.asarray(sht.alm2cl(qe_psh_jit(obs_c), kap_alm_o, lmax=LMAX_O)))
        xk_clean["prh"].append(np.asarray(sht.alm2cl(qe_prh_jit(obs_c), kap_alm_o, lmax=LMAX_O)))
        xk_clean["gc"].append(np.asarray(sht.alm2cl(qe_gc_jit(obs_c, obs_g), kap_alm_o, lmax=LMAX_O)))

        kap_map = sht.alm2map(kap_alm, NSIDE, lmax=LMAX_C, spin=0, nthreads=nt)
        raw_tsz = -jnp.maximum(kap_map - 1.5 * sigma_k, 0.0) ** 2
        raw_tsz = raw_tsz - jnp.mean(raw_tsz)
        if tsz_amp is None:
            tsz_amp = 15.0 / float(jnp.std(raw_tsz))
        obs_t = obs_jit(t_len, raw_tsz * tsz_amp, kn, nl_t_j)

        xk_tsz["plain"].append(np.asarray(sht.alm2cl(qe_plain_jit(obs_t), kap_alm_o, lmax=LMAX_O)))
        xk_tsz["psh"].append(np.asarray(sht.alm2cl(qe_psh_jit(obs_t), kap_alm_o, lmax=LMAX_O)))
        xk_tsz["prh"].append(np.asarray(sht.alm2cl(qe_prh_jit(obs_t), kap_alm_o, lmax=LMAX_O)))
        xk_tsz["gc"].append(np.asarray(sht.alm2cl(qe_gc_jit(obs_t, obs_g), kap_alm_o, lmax=LMAX_O)))

        if i < 12:
            ks, kn1, kn2 = jax.random.split(jax.random.key(20_000 + i), 3)
            a_sig = cmb.gaussian_alm(cl_w["tt"], key=ks, lmax=LMAX_C)
            a1 = a_sig + cmb.gaussian_alm(nl_t / bl**2, key=kn1, lmax=LMAX_C)
            a2 = a_sig + cmb.gaussian_alm(nl_g / bl**2, key=kn2, lmax=LMAX_C)
            null_cl["plain"].append(np.asarray(sht.alm2cl(qe_plain_a(a1), lmax=LMAX_O)))
            null_cl["psh"].append(np.asarray(sht.alm2cl(qe_psh_a(a1), lmax=LMAX_O)))
            null_cl["prh"].append(np.asarray(sht.alm2cl(qe_prh_a(a1), lmax=LMAX_O)))
            null_cl["gc"].append(np.asarray(sht.alm2cl(qe_gc_a(a1, a2), lmax=LMAX_O)))

        if (i + 1) % 6 == 0:
            print(f"   done {i + 1}/{args.nsim}", flush=True)

    kk_in_arr = np.asarray(kk_in_list)
    edges_x = np.array([20, 60, 110, 170, 240, 320, 420])
    w_o = 2.0 * L + 1.0
    sel_x = (L >= 20) & (L <= 400)

    def _ratio_stats(xk_list):
        xk = np.asarray(xk_list)
        broad = np.sum(w_o[sel_x] * xk[:, sel_x], axis=1) / np.sum(w_o[sel_x] * kk_in_arr[:, sel_x], axis=1)
        bc, rm, re = [], [], []
        for lo, hi in itertools.pairwise(edges_x):
            s = (L >= lo) & (L < hi)
            bc.append(float(np.sum(w_o[s] * L[s]) / np.sum(w_o[s])))
            vals = np.sum(w_o[s] * xk[:, s], axis=1) / np.sum(w_o[s] * kk_in_arr[:, s], axis=1)
            rm.append(float(vals.mean()))
            re.append(float(vals.std(ddof=1) / math.sqrt(args.nsim)))
        return np.asarray(bc), np.asarray(rm), np.asarray(re), float(broad.mean()), float(broad.std(ddof=1) / math.sqrt(args.nsim))

    n0_map = {"plain": n_plain, "psh": n_ps_bh, "prh": n_prh, "gc": n_gc}
    ens_summary = {}
    plot_cache = {"cl_kk": spec["kk"]}
    for k in keys_est:
        bc, rmc, rec, mc, ec = _ratio_stats(xk_clean[k])
        _, rmt, ret, mt, et = _ratio_stats(xk_tsz[k])
        na = np.asarray(null_cl[k])
        nr = np.sum(w_o[sel_x] * na[:, sel_x], axis=1) / np.sum(w_o[sel_x] * n0_map[k][sel_x])
        n0_ratio = float(np.sum(w_o[sel_x] * n0_map[k][sel_x]) / np.sum(w_o[sel_x] * n_plain[sel_x]))
        ens_summary[k] = {
            "clean_ratio": mc, "clean_err": ec,
            "tsz_ratio": mt, "tsz_err": et,
            "null_over_n0": float(nr.mean()), "null_over_n0_err": float(nr.std(ddof=1) / math.sqrt(len(nr))),
            "n0_over_plain_20_400": n0_ratio,
        }
        plot_cache["bc_x"] = bc
        plot_cache[f"r_{k}_clean"] = rmc
        plot_cache[f"re_{k}_clean"] = rec
        plot_cache[f"r_{k}_tsz"] = rmt
        plot_cache[f"re_{k}_tsz"] = ret
        plot_cache[f"n0_{k}"] = n0_map[k]
        plot_cache[f"null_{k}_mean"] = na.mean(axis=0)
        plot_cache[f"null_{k}_err"] = na.std(axis=0, ddof=1) / math.sqrt(len(na))

    print("   ensemble:", json.dumps(ens_summary, indent=2), flush=True)
    np.savez(scratch / "plot_cache.npz", **plot_cache)
    _plot(plot_cache)
    print("4. Wrote figure to", FIG_OUT, flush=True)

    print("5. Running isolated timing and peak-RSS benchmarks...", flush=True)
    benchmarks = []
    for code, task in (
        ("narcissus", "qe_plain"),
        ("narcissus", "qe_psh"),
        ("narcissus", "qe_prh"),
        ("narcissus", "qe_gc"),
        ("narcissus", "norm_psh"),
        ("plancklens", "qe_psh"),
        ("plancklens", "norm_psh"),
    ):
        py = str(REPO / ".venv" / "bin" / "python") if code == "narcissus" else args.ref_python
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(nt)
        env["XLA_FLAGS"] = f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={nt}"
        if code == "plancklens":
            env["PYTHONPATH"] = f"{args.plancklens_path}:{env.get('PYTHONPATH', '')}".rstrip(":")
        out = subprocess.check_output(
            [
                py, str(Path(__file__).resolve()),
                "--mode", "bench-case", "--code", code, "--task", task,
                "--nthreads", str(nt), "--spec-path", str(spec_path),
            ],
            env=env,
            text=True,
        )
        benchmarks.append(json.loads(out.strip().splitlines()[-1]))
    print("   benchmarks:", json.dumps(benchmarks, indent=2), flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps({"parity": parity, "ensemble": ens_summary, "benchmarks": benchmarks}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Done ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
