"""Benchmark Step 1: ducc0 0.41.0+computecanada vs ducc0 0.42.0 native build."""

from __future__ import annotations

import argparse
import json
import platform
import time

import ducc0
import numpy as np


def _cpu_model() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def _time_op(fn, n_warm: int = 1, n_rep: int = 5) -> float:
    for _ in range(n_warm):
        fn()
    times = []
    for _ in range(n_rep):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def bench_raw(nside: int, lmax: int, nthreads: int, n_rep: int = 5) -> dict:
    rng = np.random.default_rng(42)
    nalm = (lmax + 1) * (lmax + 2) // 2
    hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    npix = 12 * nside * nside

    out = {
        "ducc0_version": ducc0.__version__,
        "ducc0_file": ducc0.__file__,
        "hostname": platform.node(),
        "cpu_model": _cpu_model(),
        "nside": nside,
        "lmax": lmax,
        "nthreads": nthreads,
    }

    for dtype_name, rdt, cdt in [("f64", np.float64, np.complex128), ("f32", np.float32, np.complex64)]:
        alm0 = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm))).astype(cdt)
        alm0[:, : lmax + 1].imag = 0.0
        alm2 = (rng.standard_normal((2, nalm)) + 1j * rng.standard_normal((2, nalm))).astype(cdt)
        alm2[:, : lmax + 1].imag = 0.0
        m0 = np.empty((1, npix), dtype=rdt)
        m2 = np.empty((2, npix), dtype=rdt)

        t_syn0 = _time_op(
            lambda: ducc0.sht.synthesis(
                alm=alm0, map=m0, spin=0, lmax=lmax, mmax=lmax, nthreads=nthreads, **hpx
            ),
            1,
            n_rep,
        )
        t_syn2 = _time_op(
            lambda: ducc0.sht.synthesis(
                alm=alm2, map=m2, spin=2, lmax=lmax, mmax=lmax, nthreads=nthreads, **hpx
            ),
            1,
            n_rep,
        )
        t_adj0 = _time_op(
            lambda: ducc0.sht.adjoint_synthesis(
                map=m0, spin=0, lmax=lmax, mmax=lmax, nthreads=nthreads, **hpx
            ),
            1,
            n_rep,
        )

        # GL 2D grid: ntheta = lmax + 1, nphi = 2 * lmax + 1 (or 2 * lmax + 2)
        ntheta = lmax + 1
        nphi = 2 * lmax + 1
        m0_gl = np.empty((1, ntheta, nphi), dtype=rdt)
        t_gl_syn0 = _time_op(
            lambda: ducc0.sht.synthesis_2d(
                alm=alm0,
                map=m0_gl,
                spin=0,
                lmax=lmax,
                mmax=lmax,
                geometry="GL",
                ntheta=ntheta,
                nphi=nphi,
                nthreads=nthreads,
            ),
            1,
            n_rep,
        )
        t_gl_ana0 = _time_op(
            lambda: ducc0.sht.analysis_2d(
                map=m0_gl,
                spin=0,
                lmax=lmax,
                mmax=lmax,
                geometry="GL",
                nthreads=nthreads,
            ),
            1,
            n_rep,
        )
        t_gl_adj_ana0 = _time_op(
            lambda: ducc0.sht.adjoint_analysis_2d(
                alm=alm0,
                map=m0_gl,
                spin=0,
                lmax=lmax,
                mmax=lmax,
                geometry="GL",
                ntheta=ntheta,
                nphi=nphi,
                nthreads=nthreads,
            ),
            1,
            n_rep,
        )
        out[dtype_name] = {
            "hpx_syn_s0": t_syn0,
            "hpx_syn_s2": t_syn2,
            "hpx_adj_s0": t_adj0,
            "gl_syn_s0": t_gl_syn0,
            "gl_ana_s0": t_gl_ana0,
            "gl_adj_ana_s0": t_gl_adj_ana0,
        }
    return out


def diag_f32_4096(nthreads: int):
    """Diagnose why float32 failed at nside=4096 in fm-scale."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    from narcissus import sht

    nside, lmax = 4096, 8192
    nalm = sht.nalm(lmax)
    alm = jnp.zeros((nalm,), dtype=jnp.complex64)
    try:
        m = jax.jit(lambda a: sht.alm2map(a, nside, lmax=lmax, spin=0, nthreads=nthreads))(alm)
        m.block_until_ready()
        print("DIAG alm2map f32 4096: OK", m.shape, m.dtype)
    except Exception as exc:
        print("DIAG alm2map f32 4096: FAILED:", repr(exc))
    try:
        hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
        print("DIAG hpx dtypes:", {k: (v.dtype, v.shape) for k, v in hpx.items()})
    except Exception as exc:
        print("DIAG hpx:", repr(exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nside", type=int, default=1024)
    parser.add_argument("--lmax", type=int, default=2048)
    parser.add_argument("--nthreads", type=int, default=8)
    parser.add_argument("--nrep", type=int, default=5)
    parser.add_argument("--diag-f32", action="store_true")
    args = parser.parse_args()
    if args.diag_f32:
        diag_f32_4096(args.nthreads)
        return
    print(json.dumps(bench_raw(args.nside, args.lmax, args.nthreads, args.nrep)))


if __name__ == "__main__":
    main()
