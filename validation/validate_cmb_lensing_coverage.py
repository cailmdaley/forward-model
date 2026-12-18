"""Empirical field-level posterior coverage check for `narcissus.recipes.cmb_lensing`.

Draws independent `(sigma_8, latents)` realizations from the prior, simulates
masked noisy convergence maps with `cmb_lensing.simulate`, samples the joint
field-level posterior `(sigma_8, latents["matter"], latents["tail"])` via
`narcissus.inference.sample` (`mclmc` or `nuts`), and reports empirical 68% and
90% interval coverage with binomial standard errors and PIT rank diagnostics.

Example (laptop / small CPU):
    OMP_NUM_THREADS=2 python validation/validate_cmb_lensing_coverage.py \
        --n-trials 12 --nside 8 --lmax 8 --n-shells 2

Example (cluster, 100 trials at nside=16):
    OMP_NUM_THREADS=4 python validation/validate_cmb_lensing_coverage.py \
        --n-trials 100 --nside 16 --lmax 16 --n-shells 3 \
        --noise-sigma 0.003 --method mclmc --num-warmup 200 --num-samples 400 --num-chains 4
"""

from __future__ import annotations

import argparse
import math
import time

import ducc0
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from scipy.stats import kstest

from narcissus.cosmology import theory
from narcissus.fields import sht
from narcissus.inference import sample, unconstrain
from narcissus.recipes import cmb_lensing

jax.config.update("jax_enable_x64", True)


def build_cond(nside: int, lmax: int, n_shells: int, noise_sigma: float, prior_std: float) -> dict:
    shells = theory.linear_windows(np.linspace(0.0, 2.0, n_shells + 2))
    ang = ducc0.healpix.Healpix_Base(nside, "RING").pix2ang(np.arange(sht.nside2npix(nside)))
    mask = (90.0 - np.degrees(ang[:, 0]) > -20.0).astype(np.float64)
    return {
        "shells": shells,
        "nside": nside,
        "lmax": lmax,
        "mask": jnp.asarray(mask, dtype=jnp.float64),
        "noise_sigma": float(noise_sigma),
        "ell_edges": np.linspace(2, lmax + 1, 3, dtype=np.int64),
        "cosmo_fixed": dict(omega_b=0.049, h=0.674, n_s=0.965, m_nu=0.06),
        "priors": {
            "omega_m": dist.Normal(0.315, 0.05),
            "sigma_8": dist.Normal(0.811, float(prior_std)),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-trials", type=int, default=12)
    parser.add_argument("--nside", type=int, default=8)
    parser.add_argument("--lmax", type=int, default=8)
    parser.add_argument("--n-shells", type=int, default=2)
    parser.add_argument("--noise-sigma", type=float, default=0.0015)
    parser.add_argument("--prior-std", type=float, default=0.08)
    parser.add_argument("--method", choices=("mclmc", "nuts"), default="mclmc")
    parser.add_argument("--num-warmup", type=int, default=100)
    parser.add_argument("--num-samples", type=int, default=200)
    parser.add_argument("--num-chains", type=int, default=2)
    parser.add_argument("--seed", type=int, default=100)
    args = parser.parse_args()

    cond = build_cond(args.nside, args.lmax, args.n_shells, args.noise_sigma, args.prior_std)
    sim_jit = jax.jit(lambda th, z: cmb_lensing.simulate(th, z, cond)["f_hat"])

    in68_list: list[bool] = []
    in90_list: list[bool] = []
    pit_list: list[float] = []
    z_list: list[float] = []
    std_list: list[float] = []
    rhat_list: list[float] = []
    ess_list: list[float] = []

    t_all = time.perf_counter()
    for trial in range(args.n_trials):
        k_s8, k_lat, k_samp = jax.random.split(jax.random.key(args.seed + trial), 3)
        s8_true = float(np.clip(0.811 + args.prior_std * float(jax.random.normal(k_s8)), 0.45, 1.25))
        th_true = {"omega_m": jnp.asarray(0.315), "sigma_8": jnp.asarray(s8_true)}
        z_true = cmb_lensing.draw_latents(k_lat, cond)
        data = sim_jit(th_true, z_true)

        def log_post(q, d=data):
            return cmb_lensing.log_density(
                {"omega_m": jnp.asarray(0.315), "sigma_8": q["sigma_8"]},
                {"matter": q["matter"], "tail": q["tail"]},
                d,
                cond,
            )

        example = {
            "sigma_8": jnp.asarray(0.811),
            "matter": jnp.zeros_like(z_true["matter"]),
            "tail": jnp.zeros_like(z_true["tail"]),
        }
        log_p_u, to_params, to_u = unconstrain(log_post, {"sigma_8": (0.4, 1.3)}, example)
        u0 = to_u(example)

        t0 = time.perf_counter()
        extra = (
            {"diagonal_preconditioning": False, "desired_energy_var": 1e-4}
            if args.method == "mclmc"
            else {}
        )
        samps, diag = sample(
            log_p_u,
            u0,
            k_samp,
            method=args.method,
            num_warmup=args.num_warmup,
            num_samples=args.num_samples,
            num_chains=args.num_chains,
            **extra,
        )
        dt = time.perf_counter() - t0
        s8 = np.asarray(to_params(samps)["sigma_8"]).ravel()
        mean_s8, std_s8 = float(s8.mean()), float(s8.std(ddof=1))
        q05, q16, q84, q95 = np.quantile(s8, [0.05, 0.16, 0.84, 0.95])
        in68 = bool(q16 <= s8_true <= q84)
        in90 = bool(q05 <= s8_true <= q95)
        pit = float(np.mean(s8 <= s8_true))
        z_score = (s8_true - mean_s8) / std_s8
        rhat = float(diag["rhat"][0])
        ess = float(diag["ess"][0])

        in68_list.append(in68)
        in90_list.append(in90)
        pit_list.append(pit)
        z_list.append(z_score)
        std_list.append(std_s8)
        rhat_list.append(rhat)
        ess_list.append(ess)

        print(
            f"trial {trial:2d}/{args.n_trials} ({dt:5.1f}s) | true={s8_true:.4f} "
            f"post={mean_s8:.4f}+/-{std_s8:.4f} z={z_score:+.2f} pit={pit:.3f} "
            f"in68={str(in68):5s} in90={str(in90):5s} rhat={rhat:.3f} ess={ess:.1f}",
            flush=True,
        )

    n = args.n_trials
    k68 = sum(in68_list)
    k90 = sum(in90_list)
    p68 = k68 / n
    p90 = k90 / n
    err68 = math.sqrt(p68 * (1.0 - p68) / n)
    err68_nom = math.sqrt(0.68 * 0.32 / n)
    err90 = math.sqrt(p90 * (1.0 - p90) / n)
    ks_stat, ks_p = kstest(pit_list, "uniform")
    print(f"\nSummary ({n} trials, total {time.perf_counter() - t_all:.1f}s):", flush=True)
    print(f"  68% coverage : {k68}/{n} = {p68:.3f} +/- {err68:.3f} (nominal binomial SE = {err68_nom:.3f})", flush=True)
    print(f"  90% coverage : {k90}/{n} = {p90:.3f} +/- {err90:.3f}", flush=True)
    print(f"  mean z-score : {np.mean(z_list):+.3f} +/- {np.std(z_list, ddof=1) / math.sqrt(n):.3f}", flush=True)
    print(f"  mean post std: {np.mean(std_list):.4f} (prior std = {args.prior_std:.4f})", flush=True)
    print(f"  max rhat     : {max(rhat_list):.3f}, min ess = {min(ess_list):.1f}", flush=True)
    print(f"  PIT KS test  : stat={ks_stat:.3f}, p={ks_p:.3f}", flush=True)


if __name__ == "__main__":
    main()
