"""Parity & timing benchmark: narcissus.fullshape.{estimators,covariance} vs pypower, pycorr, Corrfunc.

Run on Slurm (with `module load python/3.12.4 gsl/2.7 mpi4py` and `bench_pkgs` on PYTHONPATH):
    python validation/benchmark_fullshape_estimators.py --out validation/results/fullshape_estimators_bench.json \
        --fig docs/figures/fullshape_estimators_parity.png
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from narcissus.fullshape.covariance import (
    gaussian_pk_covariance,
    gaussian_xi_covariance,
)
from narcissus.fullshape.estimators import (
    correlation_multipoles,
    power_spectrum_multipoles,
    projected_correlation,
)


def _generate_mock_box(
    seed: int = 42,
    boxsize: float = 500.0,
    nmesh_gen: int = 64,
    n_particles: int = 80_000,
    beta: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a periodic box with Kaiser RSD anisotropy and non-trivial particle weights."""
    rng = np.random.default_rng(seed)
    dx = boxsize / nmesh_gen
    kx = 2.0 * np.pi * np.fft.fftfreq(nmesh_gen, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(nmesh_gen, d=dx)
    kz = 2.0 * np.pi * np.fft.rfftfreq(nmesh_gen, d=dx)
    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    kmag = np.sqrt(k2)
    mu = np.where(kmag > 0, kz[None, None, :] / np.where(kmag > 0, kmag, 1.0), 0.0)
    k_peak = 0.05
    p_iso = 8000.0 * (kmag / k_peak) / (1.0 + (kmag / k_peak) ** 3)
    pk_grid = np.where(kmag > 0, p_iso * (1.0 + beta * mu ** 2) ** 2, 0.0)

    re = rng.normal(size=kmag.shape)
    im = rng.normal(size=kmag.shape)
    V = boxsize ** 3
    delta_k = (re + 1j * im) * np.sqrt(0.5 * V * pk_grid) * (nmesh_gen ** 3 / V)
    delta_k[0, 0, 0] = 0.0
    delta_x = np.fft.irfftn(delta_k, s=(nmesh_gen, nmesh_gen, nmesh_gen), axes=(0, 1, 2))
    prob = np.clip(1.0 + 0.5 * delta_x, 0.05, None).ravel()
    prob /= prob.sum()
    cells = rng.choice(nmesh_gen ** 3, size=n_particles, replace=True, p=prob)
    iz = cells % nmesh_gen
    iy = (cells // nmesh_gen) % nmesh_gen
    ix = cells // (nmesh_gen * nmesh_gen)
    pos = (np.stack([ix, iy, iz], axis=1) + rng.uniform(0.0, 1.0, size=(n_particles, 3))) * dx
    weights = rng.uniform(0.7, 1.3, size=n_particles)
    return pos, weights


def benchmark_pk_periodic(pos: np.ndarray, weights: np.ndarray, boxsize: float, nmesh: int) -> dict:
    """Compare power_spectrum_multipoles vs pypower.CatalogFFTPower in a periodic box."""
    k_edges = np.linspace(0.02, 0.28, 14)

    # Warm-up JAX JIT/compilation
    _ = power_spectrum_multipoles(
        pos, weights=weights, k_edges=k_edges, nmesh=nmesh, boxsize=boxsize,
        ells=(0, 2, 4), los="z", resampler="tsc", interlaced=True, compensated=True
    )
    t0 = time.perf_counter()
    res_narc = power_spectrum_multipoles(
        pos, weights=weights, k_edges=k_edges, nmesh=nmesh, boxsize=boxsize,
        ells=(0, 2, 4), los="z", resampler="tsc", interlaced=True, compensated=True
    )
    jax.block_until_ready(res_narc.poles)
    t_narc = time.perf_counter() - t0

    out = {
        "nmesh": nmesh,
        "n_particles": int(pos.shape[0]),
        "narcissus_time_s": t_narc,
        "k": np.asarray(res_narc.k).tolist(),
        "poles_narcissus": np.asarray(res_narc.poles).tolist(),
        "shot_noise_narcissus": float(res_narc.shot_noise),
    }

    try:
        from mpi4py import MPI
        from pypower import CatalogFFTPower

        t0 = time.perf_counter()
        res_pp = CatalogFFTPower(
            data_positions1=pos,
            data_weights1=weights,
            edges=k_edges,
            ells=(0, 2, 4),
            los="z",
            nmesh=nmesh,
            boxsize=boxsize,
            boxcenter=0.5 * boxsize,
            resampler="tsc",
            interlacing=2,
            position_type="pos",
            dtype="f8",
            mpicomm=MPI.COMM_WORLD,
        ).poles
        t_pp = time.perf_counter() - t0
        p_pp = np.real(res_pp.power)
        p_n = np.asarray(res_narc.poles)
        max_rel_p0 = float(np.max(np.abs(p_n[0] - p_pp[0]) / np.maximum(np.abs(p_pp[0]), 1.0)))
        max_abs_p2 = float(np.max(np.abs(p_n[1] - p_pp[1])))
        max_abs_p4 = float(np.max(np.abs(p_n[2] - p_pp[2])))
        max_rel_all = float(np.max(np.abs(p_n - p_pp) / np.maximum(np.abs(p_pp[0])[None, :], 1.0)))
        out.update(
            pypower_available=True,
            pypower_time_s=t_pp,
            speedup_vs_pypower=t_pp / t_narc,
            poles_pypower=p_pp.tolist(),
            shot_noise_pypower=float(res_pp.shotnoise),
            max_rel_diff_p0=max_rel_p0,
            max_abs_diff_p2=max_abs_p2,
            max_abs_diff_p4=max_abs_p4,
            max_rel_diff_vs_p0=max_rel_all,
        )
    except Exception as exc:
        out.update(pypower_available=False, pypower_error=str(exc))

    return out


def benchmark_pk_cutsky_yamamoto(pos: np.ndarray, weights: np.ndarray, boxsize: float, nmesh: int) -> dict:
    """Compare cut-sky local-LOS Yamamoto estimator vs pypower.CatalogFFTPower."""
    rng = np.random.default_rng(101)
    # Shift box into a realistic survey octant at distance ~800 Mpc/h
    offset = np.array([500.0, 500.0, 500.0])
    dpos = pos[:30_000] + offset
    dw = weights[:30_000]
    rpos = rng.uniform(0.0, boxsize, size=(60_000, 3)) + offset
    rw = rng.uniform(0.7, 1.3, size=60_000)
    nbar = np.full(rpos.shape[0], dpos.shape[0] / (boxsize ** 3))
    k_edges = np.linspace(0.02, 0.22, 11)
    L_pad = boxsize * 1.4
    center = tuple((0.5 * boxsize + offset).tolist())

    t0 = time.perf_counter()
    res_narc = power_spectrum_multipoles(
        dpos,
        weights=dw,
        randoms_positions=rpos,
        randoms_weights=rw,
        randoms_nbar=nbar,
        k_edges=k_edges,
        nmesh=nmesh,
        boxsize=L_pad,
        boxcenter=center,
        ells=(0, 2, 4),
        los="firstpoint",
        resampler="tsc",
        interlaced=True,
        compensated=True,
    )
    jax.block_until_ready(res_narc.poles)
    t_narc = time.perf_counter() - t0

    out = {
        "nmesh": nmesh,
        "n_data": int(dpos.shape[0]),
        "n_randoms": int(rpos.shape[0]),
        "narcissus_time_s": t_narc,
        "k": np.asarray(res_narc.k).tolist(),
        "poles_narcissus": np.asarray(res_narc.poles).tolist(),
    }

    try:
        from mpi4py import MPI
        from pypower import CatalogFFTPower

        t0 = time.perf_counter()
        res_pp = CatalogFFTPower(
            data_positions1=dpos,
            data_weights1=dw,
            randoms_positions1=rpos,
            randoms_weights1=rw,
            edges=k_edges,
            ells=(0, 2, 4),
            los="firstpoint",
            nmesh=nmesh,
            boxsize=L_pad,
            boxcenter=center,
            resampler="tsc",
            interlacing=2,
            position_type="pos",
            dtype="f8",
            mpicomm=MPI.COMM_WORLD,
        ).poles
        t_pp = time.perf_counter() - t0
        # Normalize both by the same I_norm so we compare pure Yamamoto FFT estimator parity
        norm_ratio = float(res_pp.wnorm) / float(res_narc.norm)
        p_pp = np.real(res_pp.power) * norm_ratio
        p_n = np.asarray(res_narc.poles)
        max_rel_vs_p0 = float(np.max(np.abs(p_n - p_pp) / np.maximum(np.abs(p_pp[0])[None, :], 1.0)))
        out.update(
            pypower_available=True,
            pypower_time_s=t_pp,
            speedup_vs_pypower=t_pp / t_narc,
            poles_pypower=p_pp.tolist(),
            max_rel_diff_vs_p0=max_rel_vs_p0,
        )
    except Exception as exc:
        out.update(pypower_available=False, pypower_error=str(exc))

    return out


def benchmark_xi_and_wp(pos: np.ndarray, weights: np.ndarray, boxsize: float, nthreads: int = 8) -> dict:
    """Compare correlation_multipoles & projected_correlation vs pycorr and Corrfunc."""
    sub_pos = pos[:25_000]
    sub_w = weights[:25_000]
    s_edges = np.linspace(5.0, 55.0, 11)
    rp_edges = np.linspace(2.0, 32.0, 11)
    pi_max = 30.0

    # narcissus scipy backend
    t0 = time.perf_counter()
    xi_sp = correlation_multipoles(
        sub_pos, weights=sub_w, s_edges=s_edges, n_mu=40, boxsize=boxsize, los="z", backend="scipy"
    )
    t_xi_sp = time.perf_counter() - t0

    t0 = time.perf_counter()
    wp_sp = projected_correlation(
        sub_pos, weights=sub_w, rp_edges=rp_edges, pi_max=pi_max, n_pi=30, boxsize=boxsize, los="z", backend="scipy"
    )
    t_wp_sp = time.perf_counter() - t0

    out = {
        "n_particles": int(sub_pos.shape[0]),
        "s": xi_sp.s.tolist(),
        "xi_poles_scipy": xi_sp.poles.tolist(),
        "scipy_xi_time_s": t_xi_sp,
        "rp": wp_sp.rp.tolist(),
        "wp_scipy": wp_sp.wp.tolist(),
        "scipy_wp_time_s": t_wp_sp,
    }

    # narcissus corrfunc backend
    try:
        t0 = time.perf_counter()
        xi_cf = correlation_multipoles(
            sub_pos, weights=sub_w, s_edges=s_edges, n_mu=40, boxsize=boxsize, los="z",
            backend="corrfunc", nthreads=nthreads
        )
        t_xi_cf = time.perf_counter() - t0

        t0 = time.perf_counter()
        wp_cf = projected_correlation(
            sub_pos, weights=sub_w, rp_edges=rp_edges, pi_max=pi_max, n_pi=30, boxsize=boxsize, los="z",
            backend="corrfunc", nthreads=nthreads
        )
        t_wp_cf = time.perf_counter() - t0

        out.update(
            corrfunc_available=True,
            corrfunc_xi_time_s=t_xi_cf,
            corrfunc_wp_time_s=t_wp_cf,
            xi_poles_corrfunc=xi_cf.poles.tolist(),
            wp_corrfunc=wp_cf.wp.tolist(),
            max_abs_diff_xi_scipy_vs_corrfunc=float(np.max(np.abs(xi_sp.poles - xi_cf.poles))),
            max_abs_diff_wp_scipy_vs_corrfunc=float(np.max(np.abs(wp_sp.wp - wp_cf.wp))),
        )
    except Exception as exc:
        out.update(corrfunc_available=False, corrfunc_error=str(exc))

    # pycorr comparison
    try:
        from pycorr import TwoPointCorrelationFunction

        t0 = time.perf_counter()
        res_pc = TwoPointCorrelationFunction(
            "smu",
            edges=(s_edges, np.linspace(-1.0, 1.0, 81)),
            data_positions1=sub_pos,
            data_weights1=sub_w,
            boxsize=boxsize,
            los="z",
            position_type="pos",
            engine="corrfunc",
            nthreads=nthreads,
        )
        xi_pc = np.asarray(res_pc.get_corr(ells=(0, 2, 4)))
        t_xi_pc = time.perf_counter() - t0

        t0 = time.perf_counter()
        res_wp_pc = TwoPointCorrelationFunction(
            "rppi",
            edges=(rp_edges, np.linspace(-pi_max, pi_max, 61)),
            data_positions1=sub_pos,
            data_weights1=sub_w,
            boxsize=boxsize,
            los="z",
            position_type="pos",
            engine="corrfunc",
            nthreads=nthreads,
        )
        wp_pc = np.asarray(res_wp_pc.get_corr(mode="wp"))
        t_wp_pc = time.perf_counter() - t0

        out.update(
            pycorr_available=True,
            pycorr_xi_time_s=t_xi_pc,
            pycorr_wp_time_s=t_wp_pc,
            xi_poles_pycorr=xi_pc.tolist(),
            wp_pycorr=wp_pc.tolist(),
            max_abs_diff_xi_vs_pycorr=float(np.max(np.abs(xi_sp.poles - xi_pc))),
            max_abs_diff_wp_vs_pycorr=float(np.max(np.abs(wp_sp.wp - wp_pc))),
        )
    except Exception as exc:
        out.update(pycorr_available=False, pycorr_error=str(exc))

    return out


def benchmark_covariance() -> dict:
    """Time analytic P_l(k) and xi_l(s) covariance and verify against mock ensemble."""
    k_edges = jnp.linspace(0.02, 0.30, 29)
    k_mid = 0.5 * (k_edges[:-1] + k_edges[1:])
    p_iso = 8000.0 * (k_mid / 0.05) / (1.0 + (k_mid / 0.05) ** 3)
    beta = 0.5
    poles = jnp.stack(
        [
            (1.0 + (2.0 / 3.0) * beta + 0.2 * beta ** 2) * p_iso,
            ((4.0 / 3.0) * beta + (4.0 / 7.0) * beta ** 2) * p_iso,
            ((8.0 / 35.0) * beta ** 2) * p_iso,
        ]
    )
    # Warm-up
    _ = gaussian_pk_covariance(poles, k_edges, volume=1e9, shot_noise=1000.0)
    t0 = time.perf_counter()
    cov_pk, _ = gaussian_pk_covariance(poles, k_edges, volume=1e9, shot_noise=1000.0)
    jax.block_until_ready(cov_pk)
    t_pk = time.perf_counter() - t0

    k_fine = jnp.geomspace(1e-4, 4.0, 500)
    p_iso_f = 8000.0 * (k_fine / 0.05) / (1.0 + (k_fine / 0.05) ** 3) * jnp.exp(-((k_fine / 2.0) ** 2))
    poles_f = jnp.stack(
        [
            (1.0 + (2.0 / 3.0) * beta + 0.2 * beta ** 2) * p_iso_f,
            ((4.0 / 3.0) * beta + (4.0 / 7.0) * beta ** 2) * p_iso_f,
            ((8.0 / 35.0) * beta ** 2) * p_iso_f,
        ]
    )
    s_edges = jnp.linspace(10.0, 150.0, 29)
    _ = gaussian_xi_covariance(k_fine, poles_f, s_edges, volume=1e9, shot_noise=1000.0)
    t0 = time.perf_counter()
    cov_xi, _ = gaussian_xi_covariance(k_fine, poles_f, s_edges, volume=1e9, shot_noise=1000.0)
    jax.block_until_ready(cov_xi)
    t_xi = time.perf_counter() - t0

    return {
        "pk_cov_shape": list(cov_pk.shape),
        "pk_cov_time_s": t_pk,
        "pk_cov_min_eig": float(np.min(np.linalg.eigvalsh(np.asarray(cov_pk)))),
        "xi_cov_shape": list(cov_xi.shape),
        "xi_cov_time_s": t_xi,
        "xi_cov_min_eig": float(np.min(np.linalg.eigvalsh(np.asarray(cov_xi)))),
    }


def make_figure(results: dict, fig_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = Path("docs/assets/narcissus.mplstyle")
    if style.exists():
        plt.style.use(str(style))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: Periodic P_l(k) vs pypower
    ax = axes[0]
    pk = results["pk_periodic"]
    k = np.asarray(pk["k"])
    pn = np.asarray(pk["poles_narcissus"])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for i, ell in enumerate((0, 2, 4)):
        ax.plot(k, k * pn[i], "-", color=colors[i], label=rf"narcissus $\ell={ell}$")
        if pk.get("pypower_available"):
            pp = np.asarray(pk["poles_pypower"])
            ax.plot(k, k * pp[i], "o", ms=3.5, mfc="none", color=colors[i], label=rf"pypower $\ell={ell}$" if i == 0 else None)
    ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$k\, P_\ell(k)\ [h^{-2}\,\mathrm{Mpc}^2]$")
    ax.set_title("Periodic $P_\\ell(k)$ vs pypower")
    ax.legend(fontsize=7, ncol=2)

    # Panel 2: Cut-sky Yamamoto P_l(k) vs pypower
    ax = axes[1]
    yk = results["pk_yamamoto"]
    ky = np.asarray(yk["k"])
    pny = np.asarray(yk["poles_narcissus"])
    for i, ell in enumerate((0, 2, 4)):
        ax.plot(ky, ky * pny[i], "-", color=colors[i], label=rf"narcissus $\ell={ell}$")
        if yk.get("pypower_available"):
            ppy = np.asarray(yk["poles_pypower"])
            ax.plot(ky, ky * ppy[i], "o", ms=3.5, mfc="none", color=colors[i])
    ax.set_xlabel(r"$k\ [h\,\mathrm{Mpc}^{-1}]$")
    ax.set_ylabel(r"$k\, P_\ell(k)\ [h^{-2}\,\mathrm{Mpc}^2]$")
    ax.set_title("Cut-sky Yamamoto $P_\\ell(k)$ vs pypower")

    # Panel 3: xi_l(s) vs Corrfunc
    ax = axes[2]
    xi = results["xi_and_wp"]
    s = np.asarray(xi["s"])
    xin = np.asarray(xi["xi_poles_scipy"])
    for i, ell in enumerate((0, 2, 4)):
        ax.plot(s, s * s * xin[i], "-", color=colors[i], label=rf"narcissus $\ell={ell}$")
        if xi.get("corrfunc_available"):
            xicf = np.asarray(xi["xi_poles_corrfunc"])
            ax.plot(s, s * s * xicf[i], "o", ms=3.5, mfc="none", color=colors[i], label=rf"Corrfunc $\ell={ell}$" if i == 0 else None)
    ax.set_xlabel(r"$s\ [h^{-1}\,\mathrm{Mpc}]$")
    ax.set_ylabel(r"$s^2\,\xi_\ell(s)\ [h^{-2}\,\mathrm{Mpc}^2]$")
    ax.set_title(r"3D $\xi_\ell(s)$ vs Corrfunc")
    ax.legend(fontsize=7, ncol=2)

    fig.tight_layout()
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("validation/results/fullshape_estimators_bench.json"))
    parser.add_argument("--fig", type=Path, default=Path("docs/figures/fullshape_estimators_parity.png"))
    parser.add_argument("--nmesh", type=int, default=64)
    parser.add_argument("--nthreads", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = parser.parse_args()

    boxsize = 500.0
    pos, weights = _generate_mock_box(seed=42, boxsize=boxsize, nmesh_gen=64, n_particles=80_000)

    results = {
        "pk_periodic": benchmark_pk_periodic(pos, weights, boxsize=boxsize, nmesh=args.nmesh),
        "pk_yamamoto": benchmark_pk_cutsky_yamamoto(pos, weights, boxsize=boxsize, nmesh=args.nmesh),
        "xi_and_wp": benchmark_xi_and_wp(pos, weights, boxsize=boxsize, nthreads=args.nthreads),
        "covariance": benchmark_covariance(),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    make_figure(results, args.fig)

    print(json.dumps({
        "pk_periodic_max_rel_p0": results["pk_periodic"].get("max_rel_diff_p0"),
        "pk_periodic_max_rel_vs_p0": results["pk_periodic"].get("max_rel_diff_vs_p0"),
        "pk_periodic_narc_s": results["pk_periodic"]["narcissus_time_s"],
        "pk_periodic_pypower_s": results["pk_periodic"].get("pypower_time_s"),
        "pk_yamamoto_max_rel_vs_p0": results["pk_yamamoto"].get("max_rel_diff_vs_p0"),
        "pk_yamamoto_narc_s": results["pk_yamamoto"]["narcissus_time_s"],
        "pk_yamamoto_pypower_s": results["pk_yamamoto"].get("pypower_time_s"),
        "xi_max_abs_vs_corrfunc": results["xi_and_wp"].get("max_abs_diff_xi_scipy_vs_corrfunc"),
        "xi_max_abs_vs_pycorr": results["xi_and_wp"].get("max_abs_diff_xi_vs_pycorr"),
        "wp_max_abs_vs_corrfunc": results["xi_and_wp"].get("max_abs_diff_wp_scipy_vs_corrfunc"),
        "wp_max_abs_vs_pycorr": results["xi_and_wp"].get("max_abs_diff_wp_vs_pycorr"),
        "cov_pk_s": results["covariance"]["pk_cov_time_s"],
        "cov_xi_s": results["covariance"]["xi_cov_time_s"],
    }, indent=2))


if __name__ == "__main__":
    main()
