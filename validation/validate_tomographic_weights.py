"""Validate `redshift.frostz.tomographic_weights` and `shot_noise_matrix` on mock catalogues.

Galaxies are Poisson-sampled from lognormal matter shells (bias 1) over the full sky, with a
redshift, a photometric redshift of Gaussian error `sigma (1 + z)`, `sigma` different for each
galaxy, and the posterior p(z) that error and the parent n(z) imply. Every galaxy enters every
tomographic bin with the weight `tomographic_weights` gives it. Three checks:

- the redshift distribution of each bin, `weights.T @ pz`, against the histogram of the true
  redshifts with the same weights;
- `shot_noise_matrix` against the cross-spectra (healpy) of the same weighted galaxies at
  random positions, where shot noise is the only signal;
- the spectra of the clustered galaxies (healpy) against the theory of the bins' redshift
  distributions plus `shot_noise_matrix`, with and without its off-diagonal elements.

The theory projects the shell spectra the mocks are drawn from with the weight of each shell
in each bin; the continuous `spectra.angular_cls` is recorded beside it. Numbers go to
`validation/results/tomographic_weights.json`, the figure to `docs/figures/tomographic_weights.png`.

    sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=1:00:00 \\
        validation/slurm/run.sh python validation/validate_tomographic_weights.py
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import CubicSpline

from narcissus.cosmology import spectra, theory
from narcissus.fields import lognormal, sht
from narcissus.redshift import frostz

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]
NSIDE, LMAX = 256, 384
N_REAL, N_GAL = 48, 2_000_000
N_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
EDGES = np.array([0.2, 0.45, 0.65, 0.85, 1.4])
Z = np.linspace(0.1, 1.6, 301)  # posterior grid; EDGES need not be on it
BANDS = np.unique(np.round(np.geomspace(8, 0.75 * LMAX, 13)).astype(int))


def parent_nz(z):
    return z**2 * np.exp(-((z / 0.5) ** 1.5))


@jax.jit
def posterior(z_phot, sigma, prior):
    """p(z | z_phot, sigma) on `Z`, with the true redshift distribution of the sample as prior."""
    s = sigma[:, None] * (1.0 + Z)
    p = prior * jnp.exp(-0.5 * ((z_phot[:, None] - Z) / s) ** 2) / s
    return p / (p @ frostz.trap_weights(Z))[:, None]


def weigh(z_phot, sigma, prior, chunk=100_000):
    """Weights `(N, n_bins)` of all galaxies, and the stacked redshift distribution of each bin."""
    weights, stacked = [], 0.0
    for i in range(0, z_phot.size, chunk):
        pz = posterior(z_phot[i : i + chunk], sigma[i : i + chunk], prior)
        weights.append(np.asarray(frostz.tomographic_weights(pz, Z, EDGES)))
        stacked = stacked + weights[-1].T @ np.asarray(pz)
    return np.concatenate(weights), stacked


def cross_spectra(pixel, weights):
    """healpy spectra `(n_bins, n_bins, LMAX + 1)` of the weighted overdensity maps."""
    npix = hp.nside2npix(NSIDE)
    maps = [np.bincount(pixel, w, npix) * npix / w.sum() - 1.0 for w in weights.T]
    alms = [hp.map2alm(m, lmax=LMAX, iter=3) for m in maps]
    return np.array([[hp.alm2cl(a, b) for b in alms] for a in alms])


def band(cl):
    """Band powers with mode-count weights, over the last axis."""
    ell = np.arange(LMAX + 1)
    return np.stack([np.average(cl[..., lo:hi], axis=-1, weights=2 * ell[lo:hi] + 1) for lo, hi in zip(BANDS[:-1], BANDS[1:])], axis=-1)


def chi2(mean_residual, samples):
    """Chi^2 of the mean of `samples` `(n_real, n_pair, n_band)` from its model, band by band with the
    sample covariance between pairs (Hartlap-corrected)."""
    n, p = samples.shape[:2]
    total = 0.0
    for b in range(samples.shape[2]):
        cov = np.cov(samples[:, :, b].T) / n
        total += (n - p - 2) / (n - 1) * mean_residual[:, b] @ np.linalg.solve(cov, mean_residual[:, b])
    return float(total)


def main() -> None:
    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None, m_nu=0.0)
    shells = theory.linear_windows(theory.distance_grid(cosmo, 0.15, 1.5, dx=100.0))
    shell_cls = theory.shell_cls(cosmo, shells, lmax=LMAX)
    n_bins, n_shell = len(EDGES) - 1, len(shells)
    gaussian_cls = lognormal.solve_gaussian_spectra(shell_cls, ncorr=3, ncorr_full_below_ell=50, nthreads=N_THREADS)
    gaussian_cls, _ = lognormal.ensure_positive_definite(gaussian_cls)
    variances = lognormal.cl2var(jnp.diagonal(gaussian_cls, axis1=0, axis2=1).T)

    # true redshifts of each shell's galaxies: the parent n(z) times the shell's window
    zf = np.linspace(0.1, 1.6, 3001)
    window = np.stack([np.interp(zf, s.za, s.wa, left=0.0, right=0.0) for s in shells])
    density = window * parent_nz(zf)
    prior = np.interp(Z, zf, density.sum(axis=0))
    in_shell = window / np.maximum(window.sum(axis=0), 1e-30)  # probability that a galaxy at z is in each shell
    shell_fraction = np.trapezoid(density, zf, axis=1)
    shell_fraction /= shell_fraction.sum()
    cdf = cumulative_trapezoid(density, zf, axis=1, initial=0.0)
    cdf /= cdf[:, -1:]

    npix = hp.nside2npix(NSIDE)
    hist_edges = np.linspace(0.15, 1.5, 55)
    clustered, random, noises, theories = [], [], [], []
    hist, hist_var, stack = np.zeros((n_bins, hist_edges.size - 1)), np.zeros((n_bins, hist_edges.size - 1)), 0.0
    t0 = time.perf_counter()
    for r in range(N_REAL):
        rng = np.random.default_rng(r)
        latents = jax.random.normal(jax.random.key(r), (n_shell, 2 * sht.nalm(LMAX) - LMAX - 1))
        alms = lognormal.correlate_latents(gaussian_cls, latents, lmax=LMAX, ncorr=3, ncorr_full_below_ell=50)
        delta = np.asarray(lognormal.gaussian_alms_to_lognormal_shells(alms, variances, NSIDE, lmax=LMAX, nthreads=N_THREADS))
        pixel, z_true = [], []
        for s in range(n_shell):
            counts = rng.poisson(N_GAL * shell_fraction[s] / npix * np.clip(1.0 + delta[s], 0.0, None))
            pixel.append(np.repeat(np.arange(npix), counts))
            z_true.append(np.interp(rng.uniform(size=counts.sum()), cdf[s], zf))
        pixel, z_true = np.concatenate(pixel), np.concatenate(z_true)
        sigma = 0.05 * np.exp(0.4 * rng.normal(size=z_true.size))
        z_phot = z_true + sigma * (1.0 + z_true) * rng.normal(size=z_true.size)
        weights, stacked = weigh(z_phot, sigma, prior)

        noise = np.asarray(frostz.shot_noise_matrix(weights, 4 * np.pi))
        noises.append(noise)
        clustered.append(cross_spectra(pixel, weights))
        random.append(cross_spectra(rng.integers(0, npix, pixel.size), weights))
        # weight of each shell in each bin
        nz_fine = np.stack([np.interp(zf, Z, n) for n in stacked])
        m = np.trapezoid(nz_fine[:, None] * in_shell, zf, axis=-1)
        m /= np.trapezoid(nz_fine, zf, axis=-1)[:, None]
        theories.append(np.einsum("as,stl,bt->abl", m, np.asarray(shell_cls), m))
        if r == 0:
            pk = lambda c, k, z: theory.nonlinear_matter_power(c, k, z)
            pk_lin = lambda c, k, z: theory.linear_matter_power(c, k, z)
            continuous = np.asarray(spectra.angular_cls(cosmo, [spectra.NumberCounts(Z, stacked)], np.arange(LMAX + 1), pk, pk_lin_fn=pk_lin))
        for b in range(n_bins):
            hist[b] += np.histogram(z_true, hist_edges, weights=weights[:, b])[0]
            hist_var[b] += np.histogram(z_true, hist_edges, weights=weights[:, b] ** 2)[0]
        stack = stack + stacked
        print(f"mock {r}: {pixel.size} galaxies, {time.perf_counter() - t0:.0f} s", flush=True)

    clustered, random, noises, theories = (np.array(x) for x in (clustered, random, noises, theories))
    pairs = [(a, b) for a in range(n_bins) for b in range(a, n_bins)]
    ia, ib = np.array(pairs).T
    noise = noises.mean(axis=0)
    corr = noise / np.sqrt(np.outer(np.diag(noise), np.diag(noise)))
    out = {"n_realisations": N_REAL, "n_galaxies": N_GAL, "nside": NSIDE, "lmax": LMAX, "n_shells": n_shell, "bin_edges": EDGES.tolist(),
           "shot_noise_sr": noise.tolist(), "shot_noise_correlation": corr.tolist()}

    # redshift distributions: posterior stacks against true redshifts
    expected = np.diff(CubicSpline(Z, stack, axis=1).antiderivative()(hist_edges), axis=1)
    use = hist > 1e-3 * hist.max(axis=1, keepdims=True)
    pulls = np.where(use, (hist - expected) / np.sqrt(np.maximum(hist_var, 1e-30)), 0.0)
    mid = 0.5 * (hist_edges[1:] + hist_edges[:-1])
    mean = lambda h: (h @ mid) / h.sum(axis=1)
    out["nz"] = {"mean_z_true_minus_stacked": (mean(hist) - mean(expected)).tolist(), "max_abs_rel_diff_where_above_10pc_of_peak":
                 float(np.max(np.abs(hist / expected - 1)[hist > 0.1 * hist.max(axis=1, keepdims=True)])),
                 "chi2_diagonal": float(np.sum(pulls**2)), "n_points": int(use.sum())}

    # unclustered galaxies: all multipoles measure one number per pair
    ell = np.arange(LMAX + 1)
    flat = np.average(random[..., 2:], axis=-1, weights=2 * ell[2:] + 1)  # (n_real, n_bins, n_bins)
    ratio = flat / noises
    out["random_over_matrix"] = {f"{a + 1}x{b + 1}": [float(ratio[:, a, b].mean()), float(ratio[:, a, b].std(ddof=1) / np.sqrt(N_REAL))] for a, b in pairs}

    # clustered galaxies: theory plus noise, with and without the off-diagonal noise
    sample = band(clustered)[:, ia, ib]
    signal = band(theories)[:, ia, ib]
    with_noise = signal + noises[:, ia, ib, None]
    diagonal = signal + (noises * np.eye(n_bins))[:, ia, ib, None]
    out["clustered"] = {"n_points": int(len(pairs) * (BANDS.size - 1)),
                        "chi2_full_matrix": chi2((sample - with_noise).mean(axis=0), sample - with_noise),
                        "chi2_diagonal_only": chi2((sample - diagonal).mean(axis=0), sample - diagonal),
                        "noise_over_signal_top_band": {f"{a + 1}x{b + 1}": float(noise[a, b] / signal.mean(axis=0)[i, -1]) for i, (a, b) in enumerate(pairs)},
                        "continuous_over_shell_theory": {f"{a + 1}x{b + 1}": [float(x) for x in (band(continuous)[a, b] / band(theories[0])[a, b])[[0, -1]]] for a, b in pairs}}
    print(json.dumps(out, indent=1))
    (ROOT / "validation" / "results" / "tomographic_weights.json").write_text(json.dumps(out, indent=2) + "\n")

    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), constrained_layout=True)
    ax = axes[0]
    norm = np.trapezoid(stack, Z, axis=1)
    for b in range(n_bins):
        ax.axvspan(EDGES[b], EDGES[b + 1], color=f"C{b}", alpha=0.07, lw=0)
        ax.plot(Z, stack[b] / norm[b], color=f"C{b}", label=f"bin {b + 1}")
        ax.plot(mid, hist[b] / norm[b] / np.diff(hist_edges), "o", ms=3, mfc="none", color=f"C{b}")
    ax.plot([], [], "k-", label="stacked posteriors")
    ax.plot([], [], "ko", ms=3, mfc="none", label="true redshifts")
    ax.set(xlabel="redshift $z$", ylabel="$n_b(z)$", xlim=(0.1, 1.6))
    ax.legend(fontsize=7)
    ax = axes[1]
    im = ax.imshow(corr, vmin=0, vmax=1)
    for a in range(n_bins):
        for b in range(n_bins):
            ax.text(b, a, f"{corr[a, b]:.2f}", ha="center", va="center", color="k" if corr[a, b] > 0.5 else "w", fontsize=9)
    ax.set(xticks=range(n_bins), yticks=range(n_bins), xticklabels=range(1, n_bins + 1), yticklabels=range(1, n_bins + 1), xlabel="bin", ylabel="bin")
    ax.grid(False)
    fig.colorbar(im, ax=ax, label=r"$N_{ab} / \sqrt{N_{aa} N_{bb}}$", shrink=0.85)
    ax = axes[2]
    ell_b = band(ell.astype(float))
    for c, (a, b) in enumerate([(0, 1), (1, 2), (0, 2)]):
        i = pairs.index((a, b))
        ax.errorbar(ell_b, sample.mean(axis=0)[i] * 1e6, sample.std(axis=0, ddof=1)[i] / np.sqrt(N_REAL) * 1e6, fmt="o", ms=3, color=f"C{c}", label=f"bins {a + 1} × {b + 1}")
        ax.plot(ell_b, with_noise.mean(axis=0)[i] * 1e6, color=f"C{c}")
        ax.plot(ell_b, diagonal.mean(axis=0)[i] * 1e6, "--", color=f"C{c}", lw=1)
    ax.plot([], [], "k-", label="theory + shot-noise matrix")
    ax.plot([], [], "k--", lw=1, label="theory alone")
    ax.set(xscale="log", yscale="log", xlabel=r"multipole $\ell$", ylabel=r"$10^6\, C_\ell^{ab}$ [sr]")
    ax.legend(fontsize=7)
    fig.savefig(ROOT / "docs" / "figures" / "tomographic_weights.png")


if __name__ == "__main__":
    main()
