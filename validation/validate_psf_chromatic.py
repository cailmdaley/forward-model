"""Validate `narcissus.images.psf.chromatic` against GalSim `ChromaticAtmosphere`.

Compares `sed_weighted_psf` against `galsim.ChromaticAtmosphere` + `galsim.SED` +
`galsim.Bandpass` on bundled Pickles (1998) stellar spectra and
Blanton & Roweis (2007) kcorrect galaxy templates through real filter curves
(`cfht_megacam-r` and `lsst2023-g`).

Also benchmarks bin-centroid photon-weight quadrature (`sed_photon_weights`)
against naive point-sampling as a function of the number of wavelength bins `n_lam`.

Run on Slurm:

    sbatch --account=def-waerbeke_cpu --cpus-per-task=4 --mem=16G --time=00:20:00 \
        --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
        validation/slurm/run.sh python validation/validate_psf_chromatic.py
"""

from __future__ import annotations

import json
from pathlib import Path

import galsim
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from narcissus.galaxies.population import _library
from narcissus.images.psf.chromatic import (
    chromatic_psf_moments,
    load_bandpass,
    sed_photon_weights,
    sed_weighted_psf,
)

PIXEL_SCALE = 0.1
STAMP_SIZE = 65
FWHM_REF = 0.70
PSF_BETA = 3.5
SEEING_ALPHA = -0.2
ZENITH_DEG = 40.0
PARALLACTIC_DEG = 32.0
PRESSURE_KPA = 61.7
TEMP_K = 275.0
H2O_KPA = 0.1


def _hsm_moments(image: np.ndarray, scale: float) -> tuple[float, float, float, float, float]:
    im = galsim.Image(np.ascontiguousarray(image, dtype=np.float64), scale=scale)
    res = galsim.hsm.FindAdaptiveMom(im, strict=False)
    if res.moments_status != 0:
        raise RuntimeError(f"FindAdaptiveMom failed with status {res.moments_status}")
    cen = 0.5 * (image.shape[0] + 1)
    cx = (res.moments_centroid.x - cen) * scale
    cy = (res.moments_centroid.y - cen) * scale
    t = 2.0 * (res.moments_sigma * scale) ** 2
    return cx, cy, t, float(res.observed_shape.g1), float(res.observed_shape.g2)


def _draw_galsim_reference(
    wave_nm: np.ndarray,
    sed_flam: np.ndarray,
    bp_lam: np.ndarray,
    bp_trans: np.ndarray,
    lam_ref_nm: float,
    redshift: float = 0.0,
) -> np.ndarray:
    bp = galsim.Bandpass(galsim.LookupTable(bp_lam, bp_trans, interpolant="linear"), "nm")
    sed = galsim.SED(
        galsim.LookupTable(wave_nm * (1.0 + redshift), np.maximum(sed_flam, 0.0), interpolant="linear"),
        "nm",
        "flambda",
    )
    ca = galsim.ChromaticAtmosphere(
        galsim.Moffat(beta=PSF_BETA, fwhm=FWHM_REF),
        base_wavelength=lam_ref_nm,
        alpha=SEEING_ALPHA,
        zenith_angle=ZENITH_DEG * galsim.degrees,
        parallactic_angle=PARALLACTIC_DEG * galsim.degrees,
        pressure=PRESSURE_KPA,
        temperature=TEMP_K,
        H2O_pressure=H2O_KPA,
    )
    im = (ca * sed).drawImage(bp, nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE, method="no_pixel").array
    return im / float(im.sum())


def _naive_point_weights(
    wave_nm: np.ndarray,
    sed_flam: np.ndarray,
    bp_lam: np.ndarray,
    bp_trans: np.ndarray,
    n_lam: int,
    redshift: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    nodes = np.linspace(float(bp_lam[0]), float(bp_lam[-1]), n_lam)
    t = np.maximum(np.interp(nodes, bp_lam, bp_trans, left=0.0, right=0.0), 0.0)
    f = np.maximum(np.interp(nodes, wave_nm * (1.0 + redshift), sed_flam, left=0.0, right=0.0), 0.0)
    w = nodes * f * t * np.gradient(nodes)
    return nodes, w / float(np.sum(w))


def main() -> None:
    lib = _library()
    star_wave_nm = lib["star_wavelength"].astype(np.float64) / 10.0
    star_flam = lib["star_templates"].astype(np.float64)
    star_names = [str(s) for s in lib["star_names"]]
    gal_wave_nm = lib["galaxy_wavelength"].astype(np.float64) / 10.0
    gal_flam = lib["galaxy_templates"].astype(np.float64)

    # 1. Full spectral comparison against galsim.ChromaticAtmosphere in two bands
    bands = [
        ("cfht_megacam-r", 625.0),
        ("lsst2023-g", 480.0),
    ]
    star_indices = [0, 4, 8, 12, 16, 20, 24, 27]  # A0V -> M6V across the Pickles main sequence
    gal_cases = [(k, z) for k in range(5) for z in (0.0, 0.5, 1.0)]

    per_band: dict[str, dict[str, object]] = {}
    q_rad = np.radians(PARALLACTIC_DEG)

    for band_name, lam_ref in bands:
        bp_lam, bp_trans = load_bandpass(band_name)
        rows: list[dict[str, object]] = []

        # Pickles stars
        for idx in star_indices:
            ref_im = _draw_galsim_reference(star_wave_nm, star_flam[idx], bp_lam, bp_trans, lam_ref)
            nodes, weights = sed_photon_weights(star_wave_nm, star_flam[idx], band_name, n_lam=25)
            psf = sed_weighted_psf(
                nodes,
                weights,
                fwhm_ref_arcsec=FWHM_REF,
                lam_ref_nm=lam_ref,
                psf_beta=PSF_BETA,
                seeing_alpha=SEEING_ALPHA,
                zenith_deg=ZENITH_DEG,
                parallactic_angles_rad=q_rad,
                pressure_kpa=PRESSURE_KPA,
                temp_k=TEMP_K,
                h2o_pressure_kpa=H2O_KPA,
            )
            im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE, method="no_pixel").array
            im /= float(im.sum())

            cx_o, cy_o, t_o, g1_o, g2_o = _hsm_moments(im, PIXEL_SCALE)
            cx_r, cy_r, t_r, g1_r, g2_r = _hsm_moments(ref_im, PIXEL_SCALE)
            mom = chromatic_psf_moments(
                nodes,
                weights,
                fwhm_ref_arcsec=FWHM_REF,
                lam_ref_nm=lam_ref,
                seeing_alpha=SEEING_ALPHA,
                zenith_deg=ZENITH_DEG,
                parallactic_angles_rad=q_rad,
                psf_beta=PSF_BETA,
                pressure_kpa=PRESSURE_KPA,
                temp_k=TEMP_K,
                h2o_pressure_kpa=H2O_KPA,
            )
            rows.append(
                {
                    "kind": "star",
                    "label": star_names[idx],
                    "lam_eff_nm": mom.lam_eff_nm,
                    "t_hsm_arcsec2": t_o,
                    "t_ref_arcsec2": t_r,
                    "rel_t_err": float(t_o / t_r - 1.0),
                    "centroid_err_mas": float(np.hypot(cx_o - cx_r, cy_o - cy_r) * 1e3),
                    "dg_abs": float(np.hypot(g1_o - g1_r, g2_o - g2_r)),
                    "max_pix_rel_peak": float(np.max(np.abs(im - ref_im)) / np.max(ref_im)),
                    "dcr_mean_mas": float(mom.dcr_mean_arcsec * 1e3),
                }
            )

        # kcorrect galaxy templates at z = 0, 0.5, 1.0
        for k, z in gal_cases:
            ref_im = _draw_galsim_reference(gal_wave_nm, gal_flam[k], bp_lam, bp_trans, lam_ref, redshift=z)
            nodes, weights = sed_photon_weights(
                gal_wave_nm, gal_flam[k], band_name, n_lam=25, redshift=z
            )
            psf = sed_weighted_psf(
                nodes,
                weights,
                fwhm_ref_arcsec=FWHM_REF,
                lam_ref_nm=lam_ref,
                psf_beta=PSF_BETA,
                seeing_alpha=SEEING_ALPHA,
                zenith_deg=ZENITH_DEG,
                parallactic_angles_rad=q_rad,
                pressure_kpa=PRESSURE_KPA,
                temp_k=TEMP_K,
                h2o_pressure_kpa=H2O_KPA,
            )
            im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE, method="no_pixel").array
            im /= float(im.sum())

            cx_o, cy_o, t_o, g1_o, g2_o = _hsm_moments(im, PIXEL_SCALE)
            cx_r, cy_r, t_r, g1_r, g2_r = _hsm_moments(ref_im, PIXEL_SCALE)
            mom = chromatic_psf_moments(
                nodes,
                weights,
                fwhm_ref_arcsec=FWHM_REF,
                lam_ref_nm=lam_ref,
                seeing_alpha=SEEING_ALPHA,
                zenith_deg=ZENITH_DEG,
                parallactic_angles_rad=q_rad,
                psf_beta=PSF_BETA,
                pressure_kpa=PRESSURE_KPA,
                temp_k=TEMP_K,
                h2o_pressure_kpa=H2O_KPA,
            )
            rows.append(
                {
                    "kind": "galaxy",
                    "label": f"kcorrect_{k}_z{z:.1f}",
                    "lam_eff_nm": mom.lam_eff_nm,
                    "t_hsm_arcsec2": t_o,
                    "t_ref_arcsec2": t_r,
                    "rel_t_err": float(t_o / t_r - 1.0),
                    "centroid_err_mas": float(np.hypot(cx_o - cx_r, cy_o - cy_r) * 1e3),
                    "dg_abs": float(np.hypot(g1_o - g1_r, g2_o - g2_r)),
                    "max_pix_rel_peak": float(np.max(np.abs(im - ref_im)) / np.max(ref_im)),
                    "dcr_mean_mas": float(mom.dcr_mean_arcsec * 1e3),
                }
            )

        per_band[band_name] = {
            "lam_ref_nm": lam_ref,
            "n_cases": len(rows),
            "max_pix_rel_peak": float(max(r["max_pix_rel_peak"] for r in rows)),
            "max_abs_rel_t_err": float(max(abs(r["rel_t_err"]) for r in rows)),
            "max_centroid_err_mas": float(max(r["centroid_err_mas"] for r in rows)),
            "max_dg_abs": float(max(r["dg_abs"] for r in rows)),
            "rows": rows,
        }

    # 2. Convergence vs n_lam on an emission-line star-forming galaxy (kcorrect template 4 at z=0.0) in lsst2023-g
    bp_lam_g, bp_trans_g = load_bandpass("lsst2023-g")
    ref_conv = _draw_galsim_reference(gal_wave_nm, gal_flam[4], bp_lam_g, bp_trans_g, 480.0, redshift=0.0)
    cx_rc, cy_rc, t_rc, _, _ = _hsm_moments(ref_conv, PIXEL_SCALE)
    n_lam_list = [5, 9, 15, 25, 45]
    conv_hat = []
    conv_naive = []
    for n_lam in n_lam_list:
        for mode, out_list in (("hat", conv_hat), ("naive", conv_naive)):
            if mode == "hat":
                nodes, w = sed_photon_weights(gal_wave_nm, gal_flam[4], "lsst2023-g", n_lam=n_lam, redshift=0.0)
            else:
                nodes, w = _naive_point_weights(gal_wave_nm, gal_flam[4], bp_lam_g, bp_trans_g, n_lam=n_lam, redshift=0.0)
            psf = sed_weighted_psf(
                nodes,
                w,
                fwhm_ref_arcsec=FWHM_REF,
                lam_ref_nm=480.0,
                psf_beta=PSF_BETA,
                seeing_alpha=SEEING_ALPHA,
                zenith_deg=ZENITH_DEG,
                parallactic_angles_rad=q_rad,
                pressure_kpa=PRESSURE_KPA,
                temp_k=TEMP_K,
                h2o_pressure_kpa=H2O_KPA,
            )
            im = psf.drawImage(nx=STAMP_SIZE, ny=STAMP_SIZE, scale=PIXEL_SCALE, method="no_pixel").array
            im /= float(im.sum())
            cx_m, cy_m, t_m, _, _ = _hsm_moments(im, PIXEL_SCALE)
            out_list.append(
                {
                    "n_lam": n_lam,
                    "max_pix_rel_peak": float(np.max(np.abs(im - ref_conv)) / np.max(ref_conv)),
                    "centroid_err_mas": float(np.hypot(cx_m - cx_rc, cy_m - cy_rc) * 1e3),
                    "abs_rel_t_err": float(abs(t_m / t_rc - 1.0)),
                }
            )

    summary = {
        "galsim_version": galsim.__version__,
        "config": {
            "fwhm_ref_arcsec": FWHM_REF,
            "psf_beta": PSF_BETA,
            "seeing_alpha": SEEING_ALPHA,
            "zenith_deg": ZENITH_DEG,
            "parallactic_deg": PARALLACTIC_DEG,
            "pressure_kpa": PRESSURE_KPA,
            "temp_k": TEMP_K,
            "h2o_pressure_kpa": H2O_KPA,
            "n_lam_default": 25,
        },
        "bands": per_band,
        "convergence_lsst_g_kcorrect4_z0": {
            "bin_centroid_quadrature": conv_hat,
            "naive_point_sampling": conv_naive,
        },
    }

    out_json = Path("validation/results/psf_chromatic_validation.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Figure
    plt.style.use("docs/assets/narcissus.mplstyle")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8))

    # Left panel: chromatic PSF size T(lam_eff) across Pickles stars & kcorrect galaxies vs GalSim ChromaticAtmosphere
    ax = axes[0]
    r_rows = per_band["cfht_megacam-r"]["rows"]
    stars_r = [r for r in r_rows if r["kind"] == "star"]
    gals_r = [r for r in r_rows if r["kind"] == "galaxy"]
    t_mid = np.median([r["t_ref_arcsec2"] for r in stars_r])
    ax.plot(
        [r["lam_eff_nm"] for r in stars_r],
        [100.0 * (r["t_ref_arcsec2"] / t_mid - 1.0) for r in stars_r],
        "-",
        label="GalSim ChromaticAtmosphere (stars)",
    )
    ax.plot(
        [r["lam_eff_nm"] for r in stars_r],
        [100.0 * (r["t_hsm_arcsec2"] / t_mid - 1.0) for r in stars_r],
        "o",
        label="sed_weighted_psf (Pickles stars)",
    )
    ax.plot(
        [r["lam_eff_nm"] for r in gals_r],
        [100.0 * (r["t_hsm_arcsec2"] / t_mid - 1.0) for r in gals_r],
        "s",
        alpha=0.85,
        label="sed_weighted_psf (kcorrect galaxies)",
    )
    ax.set_xlabel(r"Effective wavelength $\lambda_{\mathrm{eff}}$ [nm]")
    ax.set_ylabel(r"Chromatic size shift $\Delta T / T_{\mathrm{ref}}$ [%]")
    ax.set_title("CFHT MegaCam $r$, $z = 40^\\circ$")
    ax.legend()

    # Right panel: quadrature convergence vs n_lam (bin-centroid quadrature vs naive point sampling)
    ax = axes[1]
    ax.loglog(
        [c["n_lam"] for c in conv_hat],
        [c["max_pix_rel_peak"] for c in conv_hat],
        "o-",
        label="Bin-centroid quadrature (pixel)",
    )
    ax.loglog(
        [c["n_lam"] for c in conv_naive],
        [c["max_pix_rel_peak"] for c in conv_naive],
        "s--",
        label="Point sampling (pixel)",
    )
    ax.loglog(
        [c["n_lam"] for c in conv_hat],
        [c["abs_rel_t_err"] for c in conv_hat],
        "^-",
        label=r"Bin-centroid quadrature ($|\Delta T / T|$)",
    )
    ax.loglog(
        [c["n_lam"] for c in conv_naive],
        [c["abs_rel_t_err"] for c in conv_naive],
        "v--",
        label=r"Point sampling ($|\Delta T / T|$)",
    )
    ax.set_xlabel(r"Wavelength nodes $n_\lambda$")
    ax.set_ylabel("Error vs GalSim ChromaticAtmosphere")
    ax.set_title("LSST $g$, emission-line galaxy ($z=0$)")
    ax.legend()

    fig.tight_layout()
    out_fig = Path("docs/figures/psf_chromatic_validation.png")
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig)
    plt.close(fig)

    for b, d in per_band.items():
        print(
            f"{b}: max_pix={d['max_pix_rel_peak']:.3e}, "
            f"max_|dT/T|={d['max_abs_rel_t_err']:.3e}, "
            f"max_cen={d['max_centroid_err_mas']:.4f} mas, "
            f"max_|dg|={d['max_dg_abs']:.3e}"
        )


if __name__ == "__main__":
    main()
