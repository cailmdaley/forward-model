"""Isolated-process timing and peak-RSS benchmark for a single (code, nside) configuration."""

from __future__ import annotations

import argparse
import json
import os
import resource
import time

import healpy as hp
import numpy as np


def _peak_rss_mb() -> float:
    # Read VmHWM from /proc/self/status (immune to parent fork HWM inheritance on Linux)
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def run_glass(data: dict, nside: int, lmax: int, nruns: int) -> dict:
    import camb
    from cosmology.compat.camb import Cosmology
    import glass

    pars = camb.set_params(
        H0=67.36, ombh2=0.02237, omch2=0.1200, mnu=0.06, omk=0.0, ns=0.9649, As=2.1e-9
    )
    cosmo = Cosmology(camb.get_background(pars))
    zb = glass.distance_grid(cosmo, 0.0, 1.5, num=6)
    shells = glass.linear_windows(zb)
    fields = glass.lognormal_fields(shells)

    cls_mat = data["cls_mat"]
    n_shells = cls_mat.shape[0]
    ncorr = int(data["ncorr"])
    cls_glass = [
        cls_mat[i, j].copy() if (i - j) <= ncorr else np.array([], dtype=np.float64)
        for i in range(n_shells)
        for j in range(i, -1, -1)
    ]

    t0 = time.perf_counter()
    gls = glass.solve_gaussian_spectra(fields, cls_glass)
    t_solve = time.perf_counter() - t0

    times = []
    for r in range(nruns):
        rng = np.random.default_rng(1000 + r)
        t_start = time.perf_counter()
        mpc = glass.MultiPlaneConvergence(cosmo)
        for delta_i, w in zip(
            glass.generate(fields, gls, nside, ncorr=ncorr, rng=rng), shells, strict=True
        ):
            mpc.add_window(delta_i, w)
        (gamma,) = glass.from_convergence(mpc.kappa, lmax=lmax, shear=True, discretized=True)
        _ = float(gamma.real[0])
        times.append(time.perf_counter() - t_start)

    return {
        "code": "glass",
        "nside": nside,
        "lmax": lmax,
        "t_solve_s": t_solve,
        "t_compile_s": 0.0,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_grad_s": None,
        "peak_rss_mb": _peak_rss_mb(),
    }


def run_narcissus(data: dict, nside: int, lmax: int, nruns: int, nthreads: int) -> dict:
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from narcissus import lensing, lognormal, sht

    cls_mat = jnp.asarray(data["cls_mat"])
    z_eff = jnp.asarray(data["z_eff"])
    w_lens = jnp.asarray(data["w_lens"])
    chi = jnp.asarray(data["chi"])
    h_over_h0 = jnp.asarray(data["h_over_h0"])
    omega_m0 = float(data["omega_m0"])
    ncorr = int(data["ncorr"])
    pw_ratio = jnp.asarray(data["pw_ratio"])

    t0 = time.perf_counter()
    gls = lognormal.solve_gaussian_spectra(cls_mat, ncorr=ncorr, nthreads=nthreads)
    gls.block_until_ready()
    t_solve = time.perf_counter() - t0

    diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T
    variances = lognormal.cl2var(diag_gls)

    @jax.jit
    def forward_from_gls(latents):
        alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
        deltas = lognormal.gaussian_alms_to_lognormal_shells(
            alms, variances, nside, lmax=lmax, nthreads=nthreads
        )
        kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
        gamma = lensing.kappa_to_shear(
            kappas[-1], lmax=lmax, niter=3, pixwin_ratio=pw_ratio, nthreads=nthreads
        )
        return deltas, kappas, gamma

    n_shells = cls_mat.shape[0]
    n_real = 2 * sht.nalm(lmax) - lmax - 1
    rng = np.random.default_rng(1000)
    z_warm = jnp.asarray(rng.standard_normal((n_shells, n_real)))

    # Cold start (compile + first execution)
    t_c0 = time.perf_counter()
    _, _, g_warm = forward_from_gls(z_warm)
    g_warm.block_until_ready()
    t_compile = time.perf_counter() - t_c0

    # Steady-state per-realization timing
    times = []
    for r in range(nruns):
        rng_r = np.random.default_rng(1001 + r)
        z = jnp.asarray(rng_r.standard_normal((n_shells, n_real)))
        t_start = time.perf_counter()
        _, _, gamma = forward_from_gls(z)
        gamma.block_until_ready()
        times.append(time.perf_counter() - t_start)

    rss_forward = _peak_rss_mb()

    # Also measure single masked-shear bandpower gradient evaluation (w.r.t. latents)
    npix = sht.nside2npix(nside)
    theta, _ = hp.pix2ang(nside, np.arange(npix))
    mask = jnp.asarray(((theta < np.pi / 3.0)).astype(np.float64))
    ell = np.arange(lmax + 1)
    band = jnp.asarray(((ell >= 100) & (ell <= min(300, lmax))).astype(np.float64))
    band = band / jnp.sum(band)

    @jax.jit
    def loss_and_grad(latents):
        def loss(z):
            _, _, gamma = forward_from_gls(z)
            g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=3, nthreads=nthreads)
            cl_ee = sht.alm2cl(g_alm[0], lmax=lmax)
            return jnp.sum(band * cl_ee)

        return jax.value_and_grad(loss)(latents)

    val, gr = loss_and_grad(z_warm)
    gr.block_until_ready()

    t_g0 = time.perf_counter()
    val, gr = loss_and_grad(z_warm)
    gr.block_until_ready()
    t_grad = time.perf_counter() - t_g0

    return {
        "code": "narcissus",
        "nside": nside,
        "lmax": lmax,
        "t_solve_s": t_solve,
        "t_compile_s": t_compile,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_grad_s": float(t_grad),
        "peak_rss_forward_mb": rss_forward,
        "peak_rss_mb": _peak_rss_mb(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", choices=["glass", "narcissus"], required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--lmax", type=int, required=True)
    parser.add_argument("--nruns", type=int, default=5)
    parser.add_argument("--nthreads", type=int, default=4)
    args = parser.parse_args()

    npz = np.load(args.inputs)
    data = {k: npz[k] for k in npz.files}

    if args.code == "glass":
        res = run_glass(data, args.nside, args.lmax, args.nruns)
    else:
        res = run_narcissus(data, args.nside, args.lmax, args.nruns, args.nthreads)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
