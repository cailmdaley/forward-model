"""PSF model benchmark harness: progressive difficulty ladder, randomised UNIONS conditions, and held-out pathologies.

Provides :func:`benchmark`, a single-call evaluator taking only
``fit_predict(train_stars, test_positions) -> model_moments`` and a JAX PRNG key.
Every call draws fresh observing conditions (seeing, airmass, wind speed and direction,
outer scale, optical state, and star density) covering the UNIONS MegaCam range, simulates
true star moments with GalSim phase screens (distinct from any fitted model's prior), and
returns headline additive and multiplicative cosmic-shear biases alongside the full
frame-by-frame closure breakdown, Wiener bound, and shrinkage bias.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from jaxtyping import PRNGKeyArray
import numpy as np

from .physical import (
    DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2,
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    AtmosphereConfig,
    ChromaticConfig,
    DriftConfig,
    FreshSpatialConfig,
    OpticsConfig,
    SiteConfig,
    StarContaminationConfig,
    ccd_pathologies_from_latents,
    chip_flatness_from_latents,
    draw_psf_latents,
    megacam_layout,
    simulate_star_moments,
)
from .scoring import closure, slice_trace

__all__ = [
    "BENCHMARK_LEVELS",
    "HELDOUT_LEVEL",
    "benchmark",
    "evaluate_benchmark_case",
    "generate_benchmark_case",
]

BENCHMARK_LEVELS: tuple[str, ...] = (
    "optics",
    "atmosphere",
    "jitter",
    "chip_edges",
    "drift",
    "sparse_binaries",
)
HELDOUT_LEVEL: str = "heldout"

_DEV_SEED_SALT: int = 0x1A2B3C4D
_HELDOUT_SEED_SALT: int = 0x5E6F7081

_TRAIN_PUBLIC_KEYS: tuple[str, ...] = (
    "exp_idx",
    "ccd",
    "u_arcmin",
    "v_arcmin",
    "snr",
    "gi_color",
    "measured",
    "exposure_times_s",
    "ccd_centers_arcmin",
)
_TEST_PUBLIC_KEYS: tuple[str, ...] = (
    "exp_idx",
    "ccd",
    "u_arcmin",
    "v_arcmin",
    "snr",
    "gi_color",
    "exposure_times_s",
    "ccd_centers_arcmin",
)


def _level_flags(level: str) -> dict[str, bool]:
    if level == HELDOUT_LEVEL:
        return {
            "include_optics": True,
            "include_atmosphere": True,
            "include_jitter": True,
            "include_ccd": True,
            "include_chip_flatness": True,
            "include_drift": True,
            "sparse": True,
            "include_binaries": True,
            "include_brighter_fatter": True,
            "include_chromatic": True,
            "include_fresh_spatial": True,
            "sub_unity_seeing": True,
        }
    if level not in BENCHMARK_LEVELS:
        valid = ", ".join((*BENCHMARK_LEVELS, HELDOUT_LEVEL))
        raise ValueError(f"Unknown benchmark level {level!r}; expected one of: {valid}")
    rank = BENCHMARK_LEVELS.index(level)
    return {
        "include_optics": True,
        "include_atmosphere": rank >= 1,
        "include_jitter": rank >= 2,
        "include_ccd": rank >= 3,
        "include_chip_flatness": rank >= 3,
        "include_drift": rank >= 4,
        "sparse": rank >= 5,
        "include_binaries": rank >= 5,
        "include_brighter_fatter": False,
        "include_chromatic": False,
        "include_fresh_spatial": False,
        "sub_unity_seeing": False,
    }


def _exposure_cadence_seconds(n_exp: int, rng: np.random.Generator) -> np.ndarray:
    """Realistic multi-timescale observing cadence covering ~3 min, ~1.5 h, and next night."""
    if n_exp <= 1:
        return np.zeros(n_exp, dtype=np.float64)
    times = [0.0]
    for e in range(1, n_exp):
        if e == n_exp - 1 and n_exp >= 5:
            # Next-night exposure (+22 to +26 h) probing ~0.20 temporal correlation.
            step = float(rng.uniform(22.0, 26.0) * 3600.0)
        elif e == n_exp // 2 and n_exp >= 4:
            # 1–2 h gap probing ~0.40 temporal correlation.
            step = float(rng.uniform(1.0, 2.0) * 3600.0)
        else:
            # Consecutive dithered exposure (2.5–4.0 min) probing 0.71–0.80 correlation.
            step = float(rng.uniform(150.0, 240.0))
        times.append(times[-1] + step)
    return np.asarray(times, dtype=np.float64)


def generate_benchmark_case(
    key: PRNGKeyArray,
    *,
    level: str = "jitter",
    heldout_seed: bool = False,
    n_exp: int = 5,
    nx_ccd: int = 3,
    ny_ccd: int = 2,
    test_per_ccd: int = 20,
    exptime_s: float = 200.0,
    n_photons: int = 80_000,
    stamp_size: int = 37,
    screen_scale_m: float = 0.5,
    max_screen_size_m: float = 512.0,
    kcrit: float | None = 0.2,
) -> dict[str, Any]:
    """Draw randomised UNIONS-like conditions from `key` and simulate a physical PSF benchmark case.

    The oracle uses GalSim phase-screen and Fourier-optics simulations (never draws from any
    PSF model's prior). Passing ``heldout_seed=True`` or ``level="heldout"`` hashes `key` into
    a disjoint seed family separate from the default development seeds.
    """
    import jax

    flags = _level_flags(level)
    use_heldout_family = bool(heldout_seed or level == HELDOUT_LEVEL)
    salt = _HELDOUT_SEED_SALT if use_heldout_family else _DEV_SEED_SALT
    root_key = jax.random.fold_in(key, salt)
    k_cond, k_lat = jax.random.split(root_key, 2)
    cond_seed = int(jax.random.randint(k_cond, (), 1, 2**31 - 1, dtype=jax.numpy.int32))
    rng = np.random.default_rng(cond_seed)

    layout, centers_as = megacam_layout(nx_ccd=nx_ccd, ny_ccd=ny_ccd)
    n_ccd = layout.n_ccd

    train_per_ccd = int(rng.integers(14, 25)) if flags["sparse"] else int(rng.integers(32, 54))
    stars_per_ccd = train_per_ccd + int(test_per_ccd)
    n_stars = int(n_exp) * n_ccd * stars_per_ccd

    exp_list, ccd_list, x_list, y_list, test_list = [], [], [], [], []
    for e in range(int(n_exp)):
        for c in range(n_ccd):
            exp_list.append(np.full(stars_per_ccd, e, dtype=np.int64))
            ccd_list.append(np.full(stars_per_ccd, c, dtype=np.int64))
            x_list.append(rng.uniform(0.0, layout.ccd_shape_px[0], size=stars_per_ccd))
            y_list.append(rng.uniform(0.0, layout.ccd_shape_px[1], size=stars_per_ccd))
            is_te = np.zeros(stars_per_ccd, dtype=bool)
            is_te[train_per_ccd:] = True
            test_list.append(is_te)

    exp_idx = np.concatenate(exp_list)
    ccd = np.concatenate(ccd_list)
    x_px = np.concatenate(x_list)
    y_px = np.concatenate(y_list)
    is_test = np.concatenate(test_list)
    uv = layout.pixel_to_uv(ccd, x_px, y_px)

    snr = np.exp(rng.uniform(np.log(45.0), np.log(280.0), size=n_stars))
    # For chromatic held-out pathology, test objects carry galaxy-like colours shifted from stars.
    gi_color = np.where(
        is_test & flags["include_chromatic"],
        np.clip(rng.normal(0.55, 0.45, size=n_stars), -0.3, 2.2),
        np.clip(rng.normal(1.15, 0.35, size=n_stars), 0.1, 2.4),
    )

    latents = draw_psf_latents(k_lat, int(n_exp), n_stars, n_ccd=n_ccd)
    times_s = _exposure_cadence_seconds(int(n_exp), rng)

    # Randomised UNIONS-covering optical state.
    night_state = tuple(float(v) for v in rng.normal(0.0, 0.06, size=3))
    astig_field = float(rng.uniform(0.18, 0.32))
    coma_field = float(rng.uniform(0.08, 0.16))
    heights, tilts = (
        ccd_pathologies_from_latents(
            latents["ccd"], centers_as, sigma_height_waves=0.10, sigma_tilt_waves=0.08
        )
        if flags["include_ccd"]
        else ({}, {})
    )
    flat_amps, flat_phases = (
        chip_flatness_from_latents(
            latents["flatness"], list(range(n_ccd)), amp_arcsec2=DEFAULT_CHIP_FLATNESS_AMP_ARCSEC2
        )
        if flags["include_chip_flatness"]
        else ({}, {})
    )
    optics = OpticsConfig(
        astig_field=astig_field,
        coma_field=coma_field,
        night_state=night_state,
        astig_mult_shear=0.008 if flags["sub_unity_seeing"] else 0.0,
        ccd_height=heights,
        ccd_tilt=tilts,
        ccd_centers_arcsec=centers_as,
        ccd_flatness_amp_arcsec2=flat_amps,
        ccd_flatness_phase=flat_phases,
    )

    # Per-exposure randomised atmospheric conditions spanning UNIONS Maunakea weather.
    atms: list[AtmosphereConfig] = []
    seeing_list, airmass_list, wind_speed_list, wind_dir_list = [], [], [], []
    for _ in range(int(n_exp)):
        dimm = float(rng.uniform(0.50, 1.05))
        mass = float(rng.uniform(0.20, min(0.55, 0.85 * dimm)))
        airmass = float(rng.uniform(1.02, 1.55))
        alt_deg = float(np.degrees(np.arcsin(1.0 / airmass)))
        wind_spd = float(rng.uniform(2.0, 14.0))
        wind_dir = float(rng.uniform(0.0, 360.0))
        outer_scale = float(rng.uniform(20.0, 60.0))
        seeing_list.append(dimm)
        airmass_list.append(airmass)
        wind_speed_list.append(wind_spd)
        wind_dir_list.append(wind_dir)
        atms.append(
            AtmosphereConfig(
                airmass=airmass,
                alt_deg=alt_deg,
                dimm_seeing_arcsec=dimm,
                mass_seeing_arcsec=mass,
                wind_speed_mps=wind_spd,
                wind_dir_deg=wind_dir,
                outer_scale_m=outer_scale,
                exptime_s=float(exptime_s),
                screen_scale_m=float(screen_scale_m),
                max_screen_size_m=float(max_screen_size_m),
                kcrit=kcrit,
                free_alt_km=(0.5, 2.0, 5.0),
                free_cn2_m13=(0.30, 0.40, 0.30),
                ground_alt_km=(0.05,),
                ground_weights=(1.0,),
            )
        )

    trace = simulate_star_moments(
        exp_idx,
        ccd,
        uv[:, 0],
        uv[:, 1],
        snr,
        optics=optics,
        atmosphere=atms,
        latents=latents,
        site=SiteConfig(),
        jitter_sigma_aniso_arcsec=DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
        jitter_sigma_iso_arcsec=DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
        n_photons=int(n_photons),
        stamp_size=int(stamp_size),
        include_atmosphere=flags["include_atmosphere"],
        include_optics=flags["include_optics"],
        include_ccd=flags["include_ccd"],
        include_chip_flatness=flags["include_chip_flatness"],
        include_drift=flags["include_drift"],
        include_fresh_spatial=flags["include_fresh_spatial"],
        include_jitter=flags["include_jitter"],
        include_chromatic=flags["include_chromatic"],
        include_diffusion=True,
        include_dcr=False,
        include_binaries=flags["include_binaries"],
        include_brighter_fatter=flags["include_brighter_fatter"],
        drift_config=DriftConfig(),
        exposure_times_s=times_s,
        fresh_spatial_config=FreshSpatialConfig(),
        chromatic_config=ChromaticConfig(),
        gi_color=gi_color,
        contamination_config=StarContaminationConfig(),
        ccd_centers_arcmin=layout.ccd_centers_arcmin,
    )

    train_truth = slice_trace(trace, ~is_test)
    test_truth = slice_trace(trace, is_test)

    # Public observable dicts passed to fit_predict (no truth leakage).
    train_stars = {k: train_truth[k] for k in _TRAIN_PUBLIC_KEYS if k in train_truth}
    train_stars["ccd_shape_px"] = layout.ccd_shape_px
    test_positions = {k: test_truth[k] for k in _TEST_PUBLIC_KEYS if k in test_truth}
    test_positions["ccd_shape_px"] = layout.ccd_shape_px

    lu = float(uv[:, 0].max() - uv[:, 0].min())
    lv = float(uv[:, 1].max() - uv[:, 1].min())
    area = max(lu * lv, 1e-6)
    train_density = (n_ccd * train_per_ccd) / area

    res = trace["additivity_residual"]
    t_tot = trace["total"][:, 0]
    additivity_rms = {
        "dT_over_T": float(np.sqrt(np.mean((res[:, 0] / t_tot) ** 2))),
        "dM1_over_T": float(np.sqrt(np.mean((res[:, 1] / t_tot) ** 2))),
        "dM2_over_T": float(np.sqrt(np.mean((res[:, 2] / t_tot) ** 2))),
    }

    return {
        "level": level,
        "heldout_seed": use_heldout_family,
        "flags": flags,
        "conditions": {
            "n_exp": int(n_exp),
            "n_ccd": int(n_ccd),
            "train_per_ccd": int(train_per_ccd),
            "test_per_ccd": int(test_per_ccd),
            "area_arcmin2": area,
            "train_star_density_per_arcmin2": float(train_density),
            "exptime_s": float(exptime_s),
            "dimm_seeing_arcsec": seeing_list,
            "airmass": airmass_list,
            "wind_speed_mps": wind_speed_list,
            "wind_dir_deg": wind_dir_list,
            "exposure_times_s": times_s.tolist(),
            "median_snr": float(np.median(snr)),
            "n_binaries_train": int(np.sum(train_truth["is_binary"])),
        },
        "additivity_rms": additivity_rms,
        "train_stars": train_stars,
        "test_positions": test_positions,
        "train_truth": train_truth,
        "test_truth": test_truth,
    }


def evaluate_benchmark_case(
    fit_predict: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    case: Mapping[str, Any],
    *,
    r_gal: float = 0.75,
    alpha_psf: float = 0.03,
) -> dict[str, Any]:
    """Run `fit_predict(train_stars, test_positions)` on a pre-generated case and score it."""
    model_moments = np.asarray(fit_predict(case["train_stars"], case["test_positions"]), dtype=np.float64)
    report = closure(
        case["test_truth"],
        model_moments,
        train_truth=case["train_truth"],
        train_star_density_per_arcmin2=case["conditions"]["train_star_density_per_arcmin2"],
        r_gal=r_gal,
        alpha_psf=alpha_psf,
    )
    f = report["frames"]
    sb = report["shear_bias"]
    wb = report["wiener_bound"]
    sh = report["shrinkage_bias"]
    headline = {
        "additive_shear_rms": float(sb["additive_shear_rms"]),
        "multiplicative_bias": float(sb["multiplicative_bias"]),
        "multiplicative_rms": float(sb["multiplicative_rms"]),
        "delta_xi_plus_1_10_arcmin": float(sb["delta_xi_plus_1_10_arcmin"]),
        "rms_e": float(f["total"]["rms_e"]),
        "rms_dT_over_T": float(f["total"]["rms"][0]),
        "wiener_rms_e": float(wb["mean_rms_e"]) if wb is not None else float("nan"),
        "ratio_to_wiener_rms_e": (
            float(wb["model_to_wiener_rms_ratio_e"]) if wb is not None else float("nan")
        ),
        "shrinkage_slope_e": float(sh["slope_e"]),
        "rounding_at_3x_rms": float(sh["rounding_at_3x_rms"]),
        "edge_jump_rms_e": float(f["atmosphere"]["chip_edge"]["edge_jump_rms_e"]),
    }
    return {
        "level": case["level"],
        "heldout_seed": case["heldout_seed"],
        "conditions": case["conditions"],
        "additivity_rms": case["additivity_rms"],
        "headline": headline,
        "closure": report,
    }


def benchmark(
    fit_predict: Callable[[Mapping[str, Any], Mapping[str, Any]], Any],
    key: PRNGKeyArray,
    *,
    level: str = "jitter",
    heldout_seed: bool = False,
    n_exp: int = 5,
    nx_ccd: int = 3,
    ny_ccd: int = 2,
    test_per_ccd: int = 20,
    exptime_s: float = 200.0,
    n_photons: int = 80_000,
    stamp_size: int = 37,
    screen_scale_m: float = 0.5,
    max_screen_size_m: float = 512.0,
    kcrit: float | None = 0.2,
    r_gal: float = 0.75,
    alpha_psf: float = 0.03,
) -> dict[str, Any]:
    """Score any PSF model ``fit_predict(train_stars, test_positions) -> moments`` on one level.

    Parameters
    ----------
    fit_predict : callable
        Function taking ``(train_stars, test_positions)`` dicts and returning predicted moments
        ``[T, M1, M2]`` [arcsec^2] of shape ``(n_test, 3)``.
    key : PRNGKeyArray
        JAX PRNG key driving all randomised observing conditions, atmospheric screens, jitter,
        pathologies, and star noise.
    level : str, optional
        Difficulty level from ``BENCHMARK_LEVELS`` (``"optics"``, ``"atmosphere"``,
        ``"jitter"``, ``"chip_edges"``, ``"drift"``, ``"sparse_binaries"``) or ``"heldout"``
        (disjoint seed family plus chromatic wedge, brighter-fatter, and seeing-independent
        fresh spatial pathologies).
    heldout_seed : bool, optional
        Use the disjoint held-out seed family even on a standard level.

    Returns
    -------
    dict
        Contains ``"headline"`` (additive and multiplicative shear bias, ellipticity and size
        RMS, Wiener bound ratio, shrinkage bias, chip-edge jump), ``"closure"`` (full
        frame-by-frame split, ``rho1``–``rho5``, Wiener bound, shrinkage bias, power spectrum),
        ``"conditions"``, and ``"additivity_rms"``.
    """
    case = generate_benchmark_case(
        key,
        level=level,
        heldout_seed=heldout_seed,
        n_exp=n_exp,
        nx_ccd=nx_ccd,
        ny_ccd=ny_ccd,
        test_per_ccd=test_per_ccd,
        exptime_s=exptime_s,
        n_photons=n_photons,
        stamp_size=stamp_size,
        screen_scale_m=screen_scale_m,
        max_screen_size_m=max_screen_size_m,
        kcrit=kcrit,
    )
    return evaluate_benchmark_case(fit_predict, case, r_gal=r_gal, alpha_psf=alpha_psf)
