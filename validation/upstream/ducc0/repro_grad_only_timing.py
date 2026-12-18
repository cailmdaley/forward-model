"""Minimal standalone reproducer benchmarking ducc0 spin-2 GRAD_ONLY vs STANDARD mode.

Compares wall time (and internal ducc0 stage breakdown via `verbose=True`) of
`ducc0.sht.synthesis_general(..., spin=2, mode="GRAD_ONLY")` (1 E-mode alm component)
against `mode="STANDARD"` (2-component `[E, 0]` alm), and also compares `ducc0.sht.synthesis`
on a HEALPix grid, for both `float32` and `float64`.
"""

from __future__ import annotations

import argparse
import time

import ducc0
import numpy as np


def bench_synthesis_general(lmax: int, npts: int, dtype, nthreads: int, repeats: int) -> None:
    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    eps = 1e-5 if dtype == np.float32 else 1e-10
    nalm = (lmax + 1) * (lmax + 2) // 2

    rng = np.random.default_rng(123)
    alm_e = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm))).astype(cdtype)
    alm_e[0, : lmax + 1].imag = 0.0
    alm_e[0, :2] = 0.0
    alm_eb = np.zeros((2, nalm), dtype=cdtype)
    alm_eb[0] = alm_e[0]

    theta = np.arccos(rng.uniform(-1.0, 1.0, size=npts))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=npts)
    loc = np.ascontiguousarray(np.stack([theta, phi], axis=-1), dtype=np.float64)

    out_std = np.empty((2, npts), dtype=dtype)
    out_grad = np.empty((2, npts), dtype=dtype)

    # Warmup + parity check
    ducc0.sht.synthesis_general(
        alm=alm_eb, map=out_std, spin=2, lmax=lmax, mmax=lmax,
        loc=loc, epsilon=eps, nthreads=nthreads, mode="STANDARD", verbose=True,
    )
    ducc0.sht.synthesis_general(
        alm=alm_e, map=out_grad, spin=2, lmax=lmax, mmax=lmax,
        loc=loc, epsilon=eps, nthreads=nthreads, mode="GRAD_ONLY", verbose=True,
    )
    max_diff = float(np.max(np.abs(out_std - out_grad)))
    rel_diff = max_diff / float(np.max(np.abs(out_std)))

    t_std = []
    t_grad = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ducc0.sht.synthesis_general(
            alm=alm_eb, map=out_std, spin=2, lmax=lmax, mmax=lmax,
            loc=loc, epsilon=eps, nthreads=nthreads, mode="STANDARD",
        )
        t_std.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        ducc0.sht.synthesis_general(
            alm=alm_e, map=out_grad, spin=2, lmax=lmax, mmax=lmax,
            loc=loc, epsilon=eps, nthreads=nthreads, mode="GRAD_ONLY",
        )
        t_grad.append(time.perf_counter() - t0)

    m_std, m_grad = float(np.median(t_std)), float(np.median(t_grad))
    print(
        f"synthesis_general lmax={lmax:4d} N={npts:8d} {dtype.__name__:7s} nt={nthreads:2d} | "
        f"STANDARD={m_std:.3f}s ({[round(x,3) for x in t_std]}) "
        f"GRAD_ONLY={m_grad:.3f}s ({[round(x,3) for x in t_grad]}) "
        f"ratio(GRAD/STD)={m_grad/m_std:.3f}x rel_diff={rel_diff:.2e}",
        flush=True,
    )


def bench_healpix_synthesis(nside: int, lmax: int, dtype, nthreads: int, repeats: int) -> None:
    cdtype = np.complex64 if dtype == np.float32 else np.complex128
    nalm = (lmax + 1) * (lmax + 2) // 2
    rng = np.random.default_rng(123)
    alm_e = (rng.standard_normal((1, nalm)) + 1j * rng.standard_normal((1, nalm))).astype(cdtype)
    alm_e[0, : lmax + 1].imag = 0.0
    alm_e[0, :2] = 0.0
    alm_eb = np.zeros((2, nalm), dtype=cdtype)
    alm_eb[0] = alm_e[0]

    hpx = ducc0.healpix.Healpix_Base(nside, "RING").sht_info()
    npix = 12 * nside * nside
    out_std = np.empty((2, npix), dtype=dtype)
    out_grad = np.empty((2, npix), dtype=dtype)

    # Warmup
    ducc0.sht.synthesis(alm=alm_eb, map=out_std, spin=2, lmax=lmax, mmax=lmax, nthreads=nthreads, mode="STANDARD", **hpx)
    ducc0.sht.synthesis(alm=alm_e, map=out_grad, spin=2, lmax=lmax, mmax=lmax, nthreads=nthreads, mode="GRAD_ONLY", **hpx)

    t_std, t_grad = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ducc0.sht.synthesis(alm=alm_eb, map=out_std, spin=2, lmax=lmax, mmax=lmax, nthreads=nthreads, mode="STANDARD", **hpx)
        t_std.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        ducc0.sht.synthesis(alm=alm_e, map=out_grad, spin=2, lmax=lmax, mmax=lmax, nthreads=nthreads, mode="GRAD_ONLY", **hpx)
        t_grad.append(time.perf_counter() - t0)

    m_std, m_grad = float(np.median(t_std)), float(np.median(t_grad))
    print(
        f"healpix synthesis nside={nside:4d} lmax={lmax:4d} {dtype.__name__:7s} nt={nthreads:2d} | "
        f"STANDARD={m_std:.3f}s GRAD_ONLY={m_grad:.3f}s ratio(GRAD/STD)={m_grad/m_std:.3f}x",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nthreads", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    print(f"ducc0={ducc0.__version__} nthreads={args.nthreads} repeats={args.repeats}", flush=True)
    bench_synthesis_general(2048, 1_000_000, np.float32, args.nthreads, args.repeats)
    bench_synthesis_general(8192, 10_000_000, np.float32, args.nthreads, args.repeats)
    bench_synthesis_general(8192, 10_000_000, np.float64, args.nthreads, args.repeats)
    bench_healpix_synthesis(4096, 8192, np.float32, args.nthreads, args.repeats)
    bench_healpix_synthesis(4096, 8192, np.float64, args.nthreads, args.repeats)


if __name__ == "__main__":
    main()
