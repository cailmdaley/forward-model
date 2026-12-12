"""Fresh-process speed, memory, stage-breakdown, and gradient benchmarks for narcissus vs GLASS.

Each invocation measures one `(code, mode, nside, nthreads)` configuration in a
fresh Python process so kernel `VmHWM` peak RSS is uncontaminated.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import platform
import resource
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def _peak_rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _load_or_build_inputs(nside: int, lmax: int, n_shells: int = 5, ncorr: int = 3) -> dict:
    """Load exact CAMB bench inputs at nside=256/1024, or smoothly extend to lmax=4096/8192."""
    import healpy as hp

    exact_path = RESULTS / f"bench_inputs_nside{nside}.npz"
    if exact_path.exists() and n_shells == 5:
        d = np.load(exact_path)
        if d["cls_mat"].shape[-1] >= lmax + 1:
            return {k: d[k] for k in d.files}

    # Extend exact nside=1024 CAMB 5-shell inputs cleanly with a PSD-preserving power law
    base_path = RESULTS / "bench_inputs_nside1024.npz"
    d = np.load(base_path)
    cls_base = d["cls_mat"]  # (5, 5, 2049)
    nl_base = cls_base.shape[-1]
    cls_mat = np.zeros((n_shells, n_shells, lmax + 1), dtype=np.float64)
    cls_mat[:, :, :nl_base] = cls_base
    l0 = nl_base - 1
    ell_ext = np.arange(nl_base, lmax + 1, dtype=np.float64)
    scale = (ell_ext / float(l0)) ** (-2.2)
    cls_mat[:, :, nl_base:] = cls_base[:, :, l0 : l0 + 1] * scale[None, None, :]

    pw0, pw2 = hp.pixwin(nside, pol=True, lmax=lmax, datapath=os.environ.get("HEALPY_DATAPATH"))
    pw_ratio = np.where(pw0 > 0, pw2 / pw0, 1.0).astype(np.float64)
    return {
        "cls_mat": cls_mat,
        "z_eff": d["z_eff"].astype(np.float64),
        "w_lens": d["w_lens"].astype(np.float64),
        "chi": d["chi"].astype(np.float64),
        "h_over_h0": d["h_over_h0"].astype(np.float64),
        "omega_m0": float(d["omega_m0"]),
        "ncorr": int(ncorr),
        "pw_ratio": pw_ratio,
    }


def run_glass(nside: int, lmax: int, nruns: int, nthreads: int, skip_solve: bool) -> dict:
    import camb
    from cosmology.compat.camb import Cosmology
    import glass

    data = _load_or_build_inputs(nside, lmax)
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

    if skip_solve:
        gls = cls_glass
        t_solve = None
    else:
        t0 = time.perf_counter()
        gls = glass.solve_gaussian_spectra(fields, cls_glass)
        t_solve = time.perf_counter() - t0

    # Warmup 1 realization (loads pixel weights into healpy cache if needed)
    rng_w = np.random.default_rng(999)
    mpc = glass.MultiPlaneConvergence(cosmo)
    for delta_i, w in zip(glass.generate(fields, gls, nside, ncorr=ncorr, rng=rng_w), shells, strict=True):
        mpc.add_window(delta_i, w)
    (gamma_w,) = glass.from_convergence(mpc.kappa, lmax=lmax, shear=True, discretized=True)
    _ = float(gamma_w.real[0])
    del mpc, gamma_w
    gc.collect()

    times = []
    t_gen_list = []
    t_k2s_list = []
    for r in range(nruns):
        rng = np.random.default_rng(1000 + r)
        t_start = time.perf_counter()
        mpc = glass.MultiPlaneConvergence(cosmo)
        for delta_i, w in zip(glass.generate(fields, gls, nside, ncorr=ncorr, rng=rng), shells, strict=True):
            mpc.add_window(delta_i, w)
        t_mid = time.perf_counter()
        (gamma,) = glass.from_convergence(mpc.kappa, lmax=lmax, shear=True, discretized=True)
        _ = float(gamma.real[0])
        t_end = time.perf_counter()
        times.append(t_end - t_start)
        t_gen_list.append(t_mid - t_start)
        t_k2s_list.append(t_end - t_mid)
        del mpc, gamma
        gc.collect()

    return {
        "code": "glass",
        "mode": "glass_default",
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "t_solve_s": t_solve,
        "t_compile_s": 0.0,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times)),
        "t_gen_born_mean_s": float(np.mean(t_gen_list)),
        "t_k2s_mean_s": float(np.mean(t_k2s_list)),
        "t_grad_engine_s": None,
        "t_grad_masked_s": None,
        "peak_rss_forward_mb": _peak_rss_mb(),
        "peak_rss_mb": _peak_rss_mb(),
    }


def run_narcissus(
    mode: str,
    nside: int,
    lmax: int,
    nruns: int,
    nthreads: int,
    skip_solve: bool,
    run_grad: bool,
    run_stages: bool,
) -> dict:
    import ducc0
    import healpy as hp
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)

    from narcissus import lensing, lognormal, sht

    data = _load_or_build_inputs(nside, lmax)
    cls_mat = jnp.asarray(data["cls_mat"], dtype=jnp.float64)
    z_eff = jnp.asarray(data["z_eff"], dtype=jnp.float64)
    w_lens = jnp.asarray(data["w_lens"], dtype=jnp.float64)
    chi = jnp.asarray(data["chi"], dtype=jnp.float64)
    h_over_h0 = jnp.asarray(data["h_over_h0"], dtype=jnp.float64)
    omega_m0 = float(data["omega_m0"])
    ncorr = int(data["ncorr"])
    pw_ratio = jnp.asarray(data["pw_ratio"], dtype=jnp.float64)
    n_shells = cls_mat.shape[0]
    n_real = 2 * sht.nalm(lmax) - lmax - 1

    use_f32 = mode.endswith("_f32")
    rdtype = jnp.float32 if use_f32 else jnp.float64
    base_mode = mode[:-4]  # strip _f64 / _f32

    if skip_solve:
        gls = cls_mat
        t_solve = None
    else:
        t0 = time.perf_counter()
        gls = lognormal.solve_gaussian_spectra(cls_mat, ncorr=ncorr, nthreads=nthreads)
        gls.block_until_ready()
        t_solve = time.perf_counter() - t0

    diag_gls = jnp.diagonal(gls, axis1=0, axis2=1).T
    variances = lognormal.cl2var(diag_gls)

    # Preload pixel weights once outside JIT if needed (matches steady-state production)
    w_pix = jnp.asarray(sht.load_pixel_weights(nside), dtype=rdtype) if base_mode.startswith("hpx_pix") else None
    pw_use = pw_ratio.astype(rdtype)

    def _build_forward():
        if base_mode == "hpx_unif3":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
                )
                kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
                gamma = lensing.kappa_to_shear(
                    kappas[-1], lmax=lmax, niter=3, weights="uniform", pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode == "hpx_pix1":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
                )
                kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
                gamma = lensing.kappa_to_shear(
                    kappas[-1], lmax=lmax, niter=1, weights=w_pix, pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode == "hpx_pix0":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, nside, lmax=lmax, grid="healpix", nthreads=nthreads
                )
                kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
                gamma = lensing.kappa_to_shear(
                    kappas[-1], lmax=lmax, niter=0, weights=w_pix, pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode in ("gl_to_hpx", "gl125_to_hpx"):
            oversample = 1.25 if base_mode == "gl125_to_hpx" else 1.0
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, lmax=lmax, grid="GL", gl_oversample=oversample, nthreads=nthreads
                )
                kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
                gamma = lensing.kappa_to_shear(
                    kappas[-1], lmax=lmax, nside=nside, pixwin_ratio=pw_use, nthreads=nthreads
                )
                return gamma
            return fwd, "hpx_map"

        if base_mode == "gl_to_alm":
            def fwd(latents):
                alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=ncorr)
                deltas = lognormal.gaussian_alms_to_lognormal_shells(
                    alms, variances, lmax=lmax, grid="GL", gl_oversample=1.0, nthreads=nthreads
                )
                kappas = lensing.born_convergence(deltas, z_eff, w_lens, chi, h_over_h0, omega_m0)
                shear_alm = lensing.kappa_to_shear_alm(kappas[-1], lmax=lmax, nthreads=nthreads)
                return shear_alm
            return fwd, "alm"

        raise ValueError(f"Unknown mode: {mode}")

    fwd_fn, out_kind = _build_forward()
    fwd_jit = jax.jit(fwd_fn)

    @jax.jit
    def fwd_with_rng(key):
        z = jax.random.normal(key, (n_shells, n_real), dtype=rdtype)
        return fwd_fn(z)

    rng = np.random.default_rng(1000)
    z_warm = jnp.asarray(rng.standard_normal((n_shells, n_real)), dtype=rdtype)

    # Cold compile + first run
    t_c0 = time.perf_counter()
    y_warm = fwd_jit(z_warm)
    y_warm.block_until_ready()
    t_compile = time.perf_counter() - t_c0
    out_dtype = str(y_warm.dtype)
    del y_warm

    # Steady-state per-realization timing (from explicit latents, matching bench_single.py)
    times = []
    for r in range(nruns):
        t_start = time.perf_counter()
        y = fwd_jit(z_warm)
        y.block_until_ready()
        times.append(time.perf_counter() - t_start)
        del y

    # Steady-state including JAX PRNG normal draw (apples-to-apples with GLASS)
    k_warm = jax.random.PRNGKey(2000)
    yw2 = fwd_with_rng(k_warm)
    yw2.block_until_ready()
    del yw2
    times_rng = []
    for r in range(nruns):
        key_r = jax.random.PRNGKey(2001 + r)
        t_start = time.perf_counter()
        y = fwd_with_rng(key_r)
        y.block_until_ready()
        times_rng.append(time.perf_counter() - t_start)
        del y

    rss_forward = _peak_rss_mb()

    # Optional per-stage timing breakdown
    stages = None
    if run_stages:
        stages = {}
        fn_rng = jax.jit(lambda k: jax.random.normal(k, (n_shells, n_real), dtype=rdtype))
        fn_corr = jax.jit(lambda z: lognormal.correlate_latents(gls, z, lmax=lmax, ncorr=ncorr))
        is_gl = base_mode.startswith("gl")
        oversample = 1.25 if base_mode == "gl125_to_hpx" else 1.0
        fn_syn_ln = jax.jit(
            lambda a: lognormal.gaussian_alms_to_lognormal_shells(
                a, variances, nside if not is_gl else None, lmax=lmax,
                grid="GL" if is_gl else "healpix", gl_oversample=oversample, nthreads=nthreads,
            )
        )
        fn_born = jax.jit(lambda d: lensing.born_convergence(d, z_eff, w_lens, chi, h_over_h0, omega_m0))
        if is_gl:
            fn_kalm = jax.jit(lambda k: lensing.kappa_to_alm(k, lmax=lmax, nthreads=nthreads))
        else:
            kw_w = "uniform" if base_mode == "hpx_unif3" else w_pix
            kw_ni = 3 if base_mode == "hpx_unif3" else (1 if base_mode == "hpx_pix1" else 0)
            fn_kalm = jax.jit(lambda k: lensing.kappa_to_alm(k, lmax=lmax, niter=kw_ni, weights=kw_w, nthreads=nthreads))
        fn_salm = jax.jit(lambda ka: lensing.kappa_alm_to_shear_alm(ka, lmax=lmax, pixwin_ratio=pw_use if out_kind == "hpx_map" else None))
        fn_s2map = jax.jit(lambda sa: sht.alm2map(sa, nside, lmax=lmax, spin=2, nthreads=nthreads))

        def _med(fn, arg):
            res = fn(arg); res.block_until_ready()
            ts = []
            for _ in range(min(3, max(2, nruns))):
                t0 = time.perf_counter()
                res = fn(arg); res.block_until_ready()
                ts.append(time.perf_counter() - t0)
            return res, float(np.median(ts))

        z_s, stages["jax_rng_s"] = _med(fn_rng, jax.random.PRNGKey(42))
        alms_s, stages["correlate_latents_s"] = _med(fn_corr, z_s)
        deltas_s, stages["syn_and_lognormal_s"] = _med(fn_syn_ln, alms_s)
        del alms_s
        kappas_s, stages["born_s"] = _med(fn_born, deltas_s)
        del deltas_s
        kalm_s, stages["kappa_to_alm_s"] = _med(fn_kalm, kappas_s[-1])
        del kappas_s
        salm_s, stages["ks_filter_s"] = _med(fn_salm, kalm_s)
        del kalm_s
        if out_kind == "hpx_map":
            g_s, stages["shear_alm2map_s"] = _med(fn_s2map, salm_s)
            del g_s
        else:
            stages["shear_alm2map_s"] = 0.0
        del salm_s, z_s
        gc.collect()

    # Gradient benchmarks
    t_grad_engine = None
    t_grad_masked = None
    t_grad_masked_niter3 = None
    if run_grad:
        # 1) Pure engine value_and_grad (L2 scalar loss on engine output)
        def engine_loss(z):
            y = fwd_fn(z)
            if out_kind == "alm":
                return jnp.sum(jnp.real(jnp.conj(y) * y))
            return jnp.mean(y * y)

        vg_eng = jax.jit(jax.value_and_grad(engine_loss))
        _, gr = vg_eng(z_warm)
        gr.block_until_ready()
        del gr
        t_ge = []
        for _ in range(min(3, max(1, nruns))):
            t0 = time.perf_counter()
            _, gr = vg_eng(z_warm)
            gr.block_until_ready()
            t_ge.append(time.perf_counter() - t0)
            del gr
        t_grad_engine = float(np.median(t_ge))

        # 2) Masked shear bandpower gradient (for nside <= 2048 and map outputs)
        if out_kind == "hpx_map" and nside <= 1024:
            npix = sht.nside2npix(nside)
            theta, _ = hp.pix2ang(nside, np.arange(npix))
            mask = jnp.asarray((theta < math.pi / 3.0).astype(np.float32 if use_f32 else np.float64))
            ell = np.arange(lmax + 1)
            band = jnp.asarray(((ell >= 100) & (ell <= min(300, lmax))).astype(np.float32 if use_f32 else np.float64))
            band = band / jnp.sum(band)
            wp = jnp.asarray(sht.load_pixel_weights(nside), dtype=rdtype)

            def masked_loss_pix1(z):
                gamma = fwd_fn(z)
                g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=1, weights=wp, nthreads=nthreads)
                return jnp.sum(band * sht.alm2cl(g_alm[0], lmax=lmax))

            vg_m1 = jax.jit(jax.value_and_grad(masked_loss_pix1))
            _, gr = vg_m1(z_warm); gr.block_until_ready(); del gr
            t0 = time.perf_counter()
            _, gr = vg_m1(z_warm); gr.block_until_ready(); del gr
            t_grad_masked = time.perf_counter() - t0

            if base_mode in ("hpx_unif3", "hpx_pix1", "gl_to_hpx") and not use_f32:
                def masked_loss_u3(z):
                    gamma = fwd_fn(z)
                    g_alm = sht.map2alm(gamma * mask[None, :], lmax, spin=2, niter=3, nthreads=nthreads)
                    return jnp.sum(band * sht.alm2cl(g_alm[0], lmax=lmax))

                vg_m3 = jax.jit(jax.value_and_grad(masked_loss_u3))
                _, gr = vg_m3(z_warm); gr.block_until_ready(); del gr
                t0 = time.perf_counter()
                _, gr = vg_m3(z_warm); gr.block_until_ready(); del gr
                t_grad_masked_niter3 = time.perf_counter() - t0

    return {
        "code": "narcissus",
        "mode": mode,
        "ducc0_version": ducc0.__version__,
        "ducc0_file": ducc0.__file__,
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "out_dtype": out_dtype,
        "t_solve_s": t_solve,
        "t_compile_s": t_compile,
        "t_realization_mean_s": float(np.mean(times)),
        "t_realization_std_s": float(np.std(times)),
        "t_realization_with_rng_mean_s": float(np.mean(times_rng)),
        "t_realization_with_rng_std_s": float(np.std(times_rng)),
        "t_grad_engine_s": t_grad_engine,
        "t_grad_masked_s": t_grad_masked,
        "t_grad_masked_niter3_s": t_grad_masked_niter3,
        "peak_rss_forward_mb": rss_forward,
        "peak_rss_mb": _peak_rss_mb(),
        "stages": stages,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", choices=["glass", "narcissus"], required=True)
    parser.add_argument("--mode", default="gl_to_hpx_f64")
    parser.add_argument("--nside", type=int, required=True)
    parser.add_argument("--lmax", type=int, default=None)
    parser.add_argument("--nruns", type=int, default=5)
    parser.add_argument("--nthreads", type=int, default=8)
    parser.add_argument("--skip-solve", action="store_true")
    parser.add_argument("--no-grad", action="store_true")
    parser.add_argument("--stages", action="store_true")
    args = parser.parse_args()
    lmax = args.lmax if args.lmax is not None else 2 * args.nside
    if args.code == "glass":
        res = run_glass(args.nside, lmax, args.nruns, args.nthreads, args.skip_solve)
    else:
        res = run_narcissus(
            args.mode, args.nside, lmax, args.nruns, args.nthreads,
            args.skip_solve, not args.no_grad, args.stages,
        )
    print(json.dumps(res))


if __name__ == "__main__":
    main()
