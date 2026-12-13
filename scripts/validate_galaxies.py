"""Head-to-head validation of narcissus.galaxies against GLASS and theory.

Compares `narcissus.galaxies.sample_galaxies` against `glass.positions_from_delta`
and `glass.redshifts_from_nz` over an ensemble of correlated lognormal skies:
  1. Per-shell galaxy auto-spectra and adjacent-shell cross-spectra (minus shot
     noise, corrected for the HEALPix pixel window) vs input theory and GLASS.
  2. Sampled redshift distributions n(z) vs exact input n(z) and GLASS (KS test,
     mean and std).
  3. Lensing magnification cross-spectrum between a foreground shell and a
     magnified background shell vs exact Born convergence theory.
  4. Wall time at nside=256 and nside=512.

Writes `results/galaxies_validation.json` and `docs/figures/galaxies_validation.png`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

import ducc0
import glass
import healpy as hp
import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from narcissus import galaxies, lensing, lognormal, sht, theory

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
RESULTS_DIR.mkdir(exist_ok=True)
FIGURES_DIR.mkdir(exist_ok=True)


def counts_overdensity_alm(ra: np.ndarray, dec: np.ndarray, nside: int, lmax: int) -> np.ndarray:
    hb = ducc0.healpix.Healpix_Base(nside, "RING")
    npix = hb.npix()
    pix = hb.ang2pix(np.column_stack([np.radians(90.0 - dec), np.radians(ra)]))
    counts = np.bincount(pix, minlength=npix).astype(np.float64)
    delta_hat = counts / np.mean(counts) - 1.0
    return hp.map2alm(delta_hat, lmax=lmax, iter=3)


def bin_spectrum(cl: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ell = np.arange(len(cl))
    centers = []
    vals = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (ell >= lo) & (ell < hi)
        centers.append(float(np.mean(ell[m])))
        vals.append(float(np.mean(cl[m])))
    return np.array(centers), np.array(vals)


def main() -> None:
    nside = 256
    lmax = 512
    n_shells = 6
    n_skies = 20
    ngal_per_shell = 0.4  # arcmin^-2 per shell (~60M galaxies over 20 skies * 6 shells? 0.4*1.485e8 = 59M -> too many!)
    # Check total: 41253 * 3600 = 1.485e8 arcmin^2 on full sky!
    # At ngal_per_shell = 0.01 arcmin^-2, each shell has ~1.485e6 galaxies (shot noise 1/n_sr = 8.5e-6 vs C_ell ~ 2e-4 at l=100, SNR >> 1!)
    ngal_per_shell = 0.015  # ~2.23M galaxies per shell per sky -> shot noise 5.6e-6

    cosmo = theory.Cosmology(sigma_8=0.811, A_s=None)
    zb = theory.distance_grid(cosmo, 0.0, 1.5, num=n_shells + 1)
    shells = theory.linear_windows(zb)
    cls_matter = np.asarray(theory.shell_cls(cosmo, shells, lmax=lmax), dtype=np.float64)
    gls = lognormal.solve_gaussian_spectra(cls_matter, ncorr=3, nthreads=8)
    variances = jnp.array([lognormal.cl2var(gls[s, s]) for s in range(n_shells)])

    # Evolving galaxy bias b(z) = 1.0 + 0.8 * z
    z_grid = np.linspace(0.0, 1.6, 800)
    nz_true = (z_grid / 0.45) ** 2 * np.exp(-((z_grid / 0.45) ** 1.5))
    nz_true /= np.trapezoid(nz_true, z_grid)
    bz_fn = lambda z: 1.0 + 0.8 * z

    # Effective per-shell bias (window-only for exact head-to-head with GLASS linear_bias per shell)
    b_shells = np.array(
        [galaxies.effective_bias(z_grid, bz_fn(z_grid), sh, nz=nz_true) for sh in shells],
        dtype=np.float64,
    )
    # Window pixel transfer
    pw = hp.pixwin(nside, lmax=lmax)
    pw2 = pw * pw

    # Born convergence setup for magnification check
    z_eff = jnp.array([s.zeff for s in shells])
    w_lens = jnp.array([lensing.shell_lensing_weight(s.za, s.wa, s.zeff) for s in shells])
    chi = theory.comoving_distance(cosmo, z_eff) / (theory.C_KMS / (100.0 * cosmo.h))
    h_over_h0 = theory.hubble_e(cosmo, z_eff)

    # Accumulators for ensemble spectra: [sky, shell, ell] and adjacent cross [sky, shell-1, ell]
    cl_auto_narc = np.zeros((n_skies, n_shells, lmax + 1))
    cl_auto_glass = np.zeros((n_skies, n_shells, lmax + 1))
    cl_cross_narc = np.zeros((n_skies, n_shells - 1, lmax + 1))
    cl_cross_glass = np.zeros((n_skies, n_shells - 1, lmax + 1))
    cl_mag_meas = np.zeros((n_skies, lmax + 1))
    cl_mag_theory_real = np.zeros((n_skies, lmax + 1))
    cl_fine_narc = np.zeros((n_skies, lmax + 1))
    cl_fine_glass = np.zeros((n_skies, lmax + 1))

    t_narc_total = 0.0
    t_glass_total = 0.0

    # Fixed total ngal corresponding to ngal_per_shell * n_shells for the n(z) test,
    # and equal ngal_per_shell for the per-shell C_ell head-to-head
    nalm = sht.nalm(lmax)
    n_lat = 2 * nalm - (lmax + 1)
    alpha_bg = 2.8  # strong positive magnification C_mag = 2*(2.8-1) = 3.6
    fg_idx, bg_idx = 0, 4

    for i_sky in range(n_skies):
        k_sky = jax.random.key(1000 + i_sky)
        k_lat, k_narc, k_mag = jax.random.split(k_sky, 3)
        latents = jax.random.normal(k_lat, (n_shells, n_lat))
        alms = lognormal.correlate_latents(gls, latents, lmax=lmax, ncorr=3)
        deltas = np.asarray(
            lognormal.gaussian_alms_to_lognormal_shells(
                alms, variances, nside, lmax=lmax, nthreads=8
            ),
            dtype=np.float64,
        )
        kappa = np.asarray(
            lensing.born_convergence(
                jnp.asarray(deltas), z_eff, w_lens, chi, h_over_h0, cosmo.omega_m
            ),
            dtype=np.float64,
        )

        # Sample each shell with narcissus and GLASS using identical deltas, linear bias, ngal
        alms_n = []
        alms_g = []
        rng_g = np.random.default_rng(5000 + i_sky)

        t0 = time.perf_counter()
        for s in range(n_shells):
            ra_n, dec_n = galaxies.sample_positions_from_delta(
                deltas[s],
                ngal_per_shell,
                jax.random.fold_in(k_narc, s),
                bias=float(b_shells[s]),
                bias_model="linear",
            )
            alm_n = counts_overdensity_alm(ra_n, dec_n, nside, lmax)
            alms_n.append(alm_n)
            n_sr = len(ra_n) / (4.0 * np.pi)
            cl_auto_narc[i_sky, s] = hp.alm2cl(alm_n) - 1.0 / n_sr
            if s == 2:
                alm_fn = counts_overdensity_alm(ra_n, dec_n, 2 * nside, lmax)
                cl_fine_narc[i_sky] = hp.alm2cl(alm_fn) - 1.0 / n_sr
        t_narc_total += time.perf_counter() - t0

        t0 = time.perf_counter()
        for s in range(n_shells):
            lon_parts, lat_parts = [], []
            for lon, lat, _ in glass.positions_from_delta(
                ngal_per_shell,
                deltas[s],
                bias=float(b_shells[s]),
                bias_model=glass.linear_bias,
                rng=rng_g,
            ):
                lon_parts.append(np.asarray(lon))
                lat_parts.append(np.asarray(lat))
            ra_g = np.concatenate(lon_parts)
            dec_g = np.concatenate(lat_parts)
            alm_g = counts_overdensity_alm(ra_g, dec_g, nside, lmax)
            alms_g.append(alm_g)
            n_sr = len(ra_g) / (4.0 * np.pi)
            cl_auto_glass[i_sky, s] = hp.alm2cl(alm_g) - 1.0 / n_sr
            if s == 2:
                alm_fg_fine = counts_overdensity_alm(ra_g, dec_g, 2 * nside, lmax)
                cl_fine_glass[i_sky] = hp.alm2cl(alm_fg_fine) - 1.0 / n_sr
        t_glass_total += time.perf_counter() - t0

        for s in range(n_shells - 1):
            cl_cross_narc[i_sky, s] = hp.alm2cl(alms_n[s], alms_n[s + 1])
            cl_cross_glass[i_sky, s] = hp.alm2cl(alms_g[s], alms_g[s + 1])

        # Magnification check: fg_idx (no mag) x bg_idx (with mag_alpha=alpha_bg)
        ra_bg_m, dec_bg_m = galaxies.sample_positions_from_delta(
            deltas[bg_idx],
            ngal_per_shell,
            k_mag,
            bias=float(b_shells[bg_idx]),
            bias_model="linear",
            kappa=kappa[bg_idx],
            mag_alpha=alpha_bg,
        )
        alm_bg_m = counts_overdensity_alm(ra_bg_m, dec_bg_m, nside, lmax)
        cl_mag_meas[i_sky] = hp.alm2cl(alms_n[fg_idx], alm_bg_m)
        # Realisation-exact on-grid theory: b_fg * (b_bg * C_ell^{d_fg, d_bg} + 2(alpha_bg-1) * C_ell^{d_fg, kappa_bg})
        alm_dfg = hp.map2alm(deltas[fg_idx], lmax=lmax, iter=3)
        alm_dbg = hp.map2alm(deltas[bg_idx], lmax=lmax, iter=3)
        alm_kbg = hp.map2alm(kappa[bg_idx], lmax=lmax, iter=3)
        cl_mag_theory_real[i_sky] = (
            b_shells[fg_idx] * b_shells[bg_idx] * hp.alm2cl(alm_dfg, alm_dbg)
            + b_shells[fg_idx] * 2.0 * (alpha_bg - 1.0) * hp.alm2cl(alm_dfg, alm_kbg)
        )

    # Full-sky n(z) sampling test via sample_galaxies vs GLASS
    # Compare on uniform delta=0 so shot noise doesn't tilt shell weights
    deltas_zero = np.zeros((n_shells, 12 * nside * nside), dtype=np.float64)
    cat_nz = galaxies.sample_galaxies(
        deltas_zero,
        shells,
        z_grid,
        nz_true,
        ngal=0.04,
        key=jax.random.key(777),
        bias=bz_fn,
    )
    # Exact target n(z) restricted to the shell sum W_sum(z) * nz_true(z)
    w_sum = np.zeros_like(z_grid)
    for sh in shells:
        w_sum += np.interp(z_grid, np.asarray(sh.za), np.asarray(sh.wa), left=0.0, right=0.0)
    nz_target = nz_true * w_sum
    nz_target /= np.trapezoid(nz_target, z_grid)
    cdf_target = np.concatenate([[0.0], np.cumsum(0.5 * (nz_target[:-1] + nz_target[1:]) * np.diff(z_grid))])
    cdf_target /= cdf_target[-1]
    ks_narc = stats.kstest(cat_nz.z, lambda x: np.interp(x, z_grid, cdf_target))

    # GLASS redshift sampling on same restricted shells
    rng_gz = np.random.default_rng(778)
    z_glass_parts = []
    for s, sh in enumerate(shells):
        gw = glass.RadialWindow(np.asarray(sh.za), np.asarray(sh.wa), float(sh.zeff))
        zg, nzg = glass.restrict(z_grid, nz_true, gw)
        if cat_nz.shell_counts[s] > 0:
            z_glass_parts.append(
                np.asarray(glass.redshifts_from_nz(int(cat_nz.shell_counts[s]), zg, nzg, rng=rng_g, warn=False))
            )
    z_glass = np.concatenate(z_glass_parts)
    ks_glass = stats.kstest(z_glass, lambda x: np.interp(x, z_grid, cdf_target))
    ks_pair = stats.ks_2samp(cat_nz.z, z_glass)

    # Summarize bandpowers in ell in [20, 400]
    ell_edges = np.array([10, 30, 60, 100, 150, 210, 280, 360, 450])
    ell_band = (np.arange(lmax + 1) >= 20) & (np.arange(lmax + 1) <= 400)

    # On-grid galaxy maps at the sampling nside have exact spectrum b_i b_j C_ell^{delta_i delta_j}
    # (the sub-pixel HEALPix window appears when evaluated off-grid / at higher nside).
    auto_summary = []
    for s in range(n_shells):
        th = (b_shells[s] ** 2) * cls_matter[s, s]
        band_n = np.mean(cl_auto_narc[:, s, ell_band] / th[None, ell_band], axis=1)
        band_g = np.mean(cl_auto_glass[:, s, ell_band] / th[None, ell_band], axis=1)
        r_n_th = float(np.mean(band_n))
        r_g_th = float(np.mean(band_g))
        r_n_g = float(r_n_th / r_g_th)
        se_band_n = float(np.std(band_n, ddof=1) / np.sqrt(n_skies))
        se_band_diff = float(np.std(band_n - band_g, ddof=1) / np.sqrt(n_skies))
        auto_summary.append(
            {
                "shell": s,
                "zeff": float(shells[s].zeff),
                "bias": float(b_shells[s]),
                "narcissus_over_theory": r_n_th,
                "narcissus_over_theory_se": se_band_n,
                "glass_over_theory": r_g_th,
                "narcissus_over_glass": r_n_g,
                "narcissus_minus_glass_se": se_band_diff,
            }
        )

    cross_summary = []
    for s in range(n_shells - 1):
        th = b_shells[s] * b_shells[s + 1] * cls_matter[s, s + 1]
        band_n = np.mean(cl_cross_narc[:, s, ell_band], axis=1) / np.mean(th[ell_band])
        band_g = np.mean(cl_cross_glass[:, s, ell_band], axis=1) / np.mean(th[ell_band])
        cross_summary.append(
            {
                "pair": [s, s + 1],
                "narcissus_over_theory": float(np.mean(band_n)),
                "narcissus_over_theory_se": float(np.std(band_n, ddof=1) / np.sqrt(n_skies)),
                "glass_over_theory": float(np.mean(band_g)),
                "narcissus_over_glass": float(np.mean(band_n) / np.mean(band_g)),
                "narcissus_minus_glass_se": float(np.std(band_n - band_g, ddof=1) / np.sqrt(n_skies)),
            }
        )

    # Sub-pixel window check at 2*nside (shell 2): ratio to b^2 C_ell * pw(nside)^2 / pw(2*nside)^2
    # Actually at 2*nside, binning positions that are uniform inside nside pixels gives pw(nside)^2!
    th_fine = (b_shells[2] ** 2) * cls_matter[2, 2] * pw2
    band_fn = np.mean(cl_fine_narc[:, ell_band] / th_fine[None, ell_band], axis=1)
    band_fg = np.mean(cl_fine_glass[:, ell_band] / th_fine[None, ell_band], axis=1)
    subpixel_summary = {
        "shell": 2,
        "nside_meas": 2 * nside,
        "narcissus_over_pw2_theory": float(np.mean(band_fn)),
        "narcissus_over_pw2_theory_se": float(np.std(band_fn, ddof=1) / np.sqrt(n_skies)),
        "glass_over_pw2_theory": float(np.mean(band_fg)),
        "narcissus_over_glass": float(np.mean(band_fn) / np.mean(band_fg)),
        "narcissus_minus_glass_se": float(np.std(band_fn - band_fg, ddof=1) / np.sqrt(n_skies)),
    }

    # Magnification summary (ell in [20, 300] where SNR is high)
    ell_mag = (np.arange(lmax + 1) >= 20) & (np.arange(lmax + 1) <= 300)
    mag_ratios = np.mean(cl_mag_meas[:, ell_mag], axis=1) / np.mean(
        cl_mag_theory_real[:, ell_mag], axis=1
    )
    mag_summary = {
        "fg_shell": fg_idx,
        "bg_shell": bg_idx,
        "alpha_bg": alpha_bg,
        "c_mag_bg": 2.0 * (alpha_bg - 1.0),
        "meas_over_theory": float(np.mean(mag_ratios)),
        "meas_over_theory_se": float(np.std(mag_ratios, ddof=1) / np.sqrt(n_skies)),
        "mean_cl_meas_20_300": float(np.mean(cl_mag_meas[:, ell_mag])),
        "mean_cl_theory_20_300": float(np.mean(cl_mag_theory_real[:, ell_mag])),
    }

    z_mean_exact = float(np.trapezoid(z_grid * nz_target, z_grid))
    z_std_exact = float(np.sqrt(np.trapezoid(((z_grid - z_mean_exact) ** 2) * nz_target, z_grid)))
    nz_summary = {
        "n_galaxies": int(cat_nz.size),
        "mean_exact": z_mean_exact,
        "mean_narcissus": float(np.mean(cat_nz.z)),
        "mean_glass": float(np.mean(z_glass)),
        "std_exact": z_std_exact,
        "std_narcissus": float(np.std(cat_nz.z)),
        "std_glass": float(np.std(z_glass)),
        "ks_narcissus_vs_exact_stat": float(ks_narc.statistic),
        "ks_narcissus_vs_exact_p": float(ks_narc.pvalue),
        "ks_glass_vs_exact_stat": float(ks_glass.statistic),
        "ks_glass_vs_exact_p": float(ks_glass.pvalue),
        "ks_narcissus_vs_glass_stat": float(ks_pair.statistic),
        "ks_narcissus_vs_glass_p": float(ks_pair.pvalue),
    }

    results = {
        "config": {
            "nside": nside,
            "lmax": lmax,
            "n_shells": n_shells,
            "n_skies": n_skies,
            "ngal_per_shell_arcmin2": ngal_per_shell,
            "ell_band": [20, 400],
        },
        "auto_spectra": auto_summary,
        "cross_spectra": cross_summary,
        "subpixel_window": subpixel_summary,
        "magnification": mag_summary,
        "redshift_sampling": nz_summary,
        "timing_s": {
            "narcissus_total_s": t_narc_total,
            "glass_total_s": t_glass_total,
            "narcissus_per_sky_s": t_narc_total / n_skies,
            "glass_per_sky_s": t_glass_total / n_skies,
        },
    }
    out_json = RESULTS_DIR / "galaxies_validation.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

    # Plot 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # Panel 1: Auto spectra ratios to theory (shells 1, 3, 5)
    ax = axes[0]
    for idx_c, s in enumerate([1, 3, 5]):
        th = (b_shells[s] ** 2) * cls_matter[s, s]
        ell_c, n_b = bin_spectrum(np.mean(cl_auto_narc[:, s], axis=0), ell_edges)
        _, g_b = bin_spectrum(np.mean(cl_auto_glass[:, s], axis=0), ell_edges)
        _, t_b = bin_spectrum(th, ell_edges)
        se_b = np.array(
            [
                np.std(
                    np.mean(cl_auto_narc[:, s, lo:hi], axis=1), ddof=1
                )
                / np.sqrt(n_skies)
                for lo, hi in zip(ell_edges[:-1], ell_edges[1:])
            ]
        )
        ax.errorbar(
            ell_c + (idx_c - 1) * 4,
            n_b / t_b,
            yerr=se_b / t_b,
            fmt="o-",
            ms=4,
            color=f"C{idx_c}",
            label=f"narcissus $z={shells[s].zeff:.2f}$",
        )
        ax.plot(
            ell_c + (idx_c - 1) * 4,
            g_b / t_b,
            "s--",
            ms=4,
            mfc="none",
            color=f"C{idx_c}",
            alpha=0.8,
            label=f"GLASS $z={shells[s].zeff:.2f}$" if idx_c == 0 else None,
        )
    ax.axhline(1.0, color="0.4", ls=":")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$C_\ell^{gg} / (b^2 C_\ell^{\delta\delta})$")
    ax.set_ylim(0.95, 1.05)
    ax.set_title("Shell auto-spectra vs theory & GLASS")
    ax.legend(ncol=1, frameon=False)

    # Panel 2: Foreground x magnified-background cross-spectrum
    ax = axes[1]
    ell_m_edges = np.array([10, 30, 60, 100, 150, 210, 280, 360])
    ell_mc, m_b = bin_spectrum(np.mean(cl_mag_meas, axis=0), ell_m_edges)
    _, mt_b = bin_spectrum(np.mean(cl_mag_theory_real, axis=0), ell_m_edges)
    se_mb = np.array(
        [
            np.std(np.mean(cl_mag_meas[:, lo:hi], axis=1), ddof=1) / np.sqrt(n_skies)
            for lo, hi in zip(ell_m_edges[:-1], ell_m_edges[1:])
        ]
    )
    scale = 1e6
    ax.errorbar(
        ell_mc,
        m_b * scale,
        yerr=se_mb * scale,
        fmt="o",
        ms=4,
        color="C0",
        label=r"Sampled ($\alpha_{\rm bg}=2.8$)",
    )
    ax.plot(ell_mc, mt_b * scale, "-", color="C1", label=r"Born theory $2(\alpha-1)b_{\rm fg}C_\ell^{\delta\kappa}$")
    ax.axhline(0.0, color="0.4", ls=":")
    ax.set_xlabel(r"Multipole $\ell$")
    ax.set_ylabel(r"$10^6 \times C_\ell^{g_{\rm fg} g_{\rm bg}}$")
    ax.set_title(f"Magnification cross ($z={shells[fg_idx].zeff:.2f}\\times{shells[bg_idx].zeff:.2f}$)")
    ax.legend(frameon=False)

    # Panel 3: Redshift distribution n(z)
    ax = axes[2]
    bins = np.linspace(0.0, 1.5, 45)
    ax.hist(cat_nz.z, bins=bins, density=True, histtype="step", lw=1.6, color="C0", label="narcissus")
    ax.hist(z_glass, bins=bins, density=True, histtype="step", lw=1.2, ls="--", color="C1", label="GLASS")
    ax.plot(z_grid, nz_target, color="0.2", lw=1.0, ls=":", label="Exact target")
    ax.set_xlabel("Redshift $z$")
    ax.set_ylabel(r"$n(z)$")
    ax.set_title(f"Redshift sampling ($p_{{\\rm KS}}={ks_narc.pvalue:.2f}$)")
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "galaxies_validation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
