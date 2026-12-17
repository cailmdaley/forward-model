"""PSF models (`psf_model`) and physical PSF simulation (`psf_true`) for `narcissus`.

Separates fitted/assumed PSF models from physical ground-based PSF truth:
- `focal_plane`: MegaCam focal-plane layout and `fp6` dilation-preserving hierarchical
  moment-space PSF correction (`FocalPlaneLayout`, `Fp6Prior`, `Fp6Fit`, `MomentPsfField`).
- `atmosphere_gp`: S/N-weighted atmospheric coherence Gaussian-process PSF interpolator
  (`Gp8Hyperparams`, `Gp8Model`, `matern_5_6`, `gp8_kernel`, `fit_gp8_hyperparams`, `predict_gp8`).
- `wrappers`: `PsfField`-compliant Piff and PSFEx model wrappers (`PiffPsfField`, `fit_piff_ccd`,
  `PsfExField`, `PsfExModel`).
- `physical`: Physical `psf_true` phase-screen, Zernike optics, chromatic DCR, and
  anisotropic zenith-stretch simulation (`PhysicalPsfField`, `PhysicalPsfConfig`,
  `AtmosphereConfig`, `OpticsConfig`, `SiteConfig`).
- `chromatic`: PSF averaged over an object's spectrum, with wavelength-dependent seeing
  and DCR (`load_bandpass`, `sed_photon_weights`, `chromatic_psf_moments`,
  `sed_weighted_psf`).
- `scoring`: PSF closure diagnostics splitting model error by frame (jitter, focal-plane
  optics, spatially correlated atmosphere, white remainder), Rowe/Jarvis `rho1`..`rho5`
  statistics, 2D error power spectra, and reference model fitters (`closure`,
  `rho_statistics`, `angular_power_spectrum`, `fit_predict_poly_ccd`, `fit_predict_fp6_gp8`).
"""

from . import atmosphere_gp, chromatic, focal_plane, physical, scoring, wrappers
from .atmosphere_gp import (
    Gp8Hyperparams,
    Gp8Model,
    fit_gp8_hyperparams,
    gp8_kernel,
    matern_5_6,
    predict_gp8,
)
from .chromatic import (
    ChromaticPsfMoments,
    chromatic_psf_moments,
    load_bandpass,
    sed_photon_weights,
    sed_weighted_psf,
)
from .focal_plane import (
    FocalPlaneLayout,
    Fp6Fit,
    Fp6Prior,
    MomentPsfField,
    coarse_cell_index,
    fine_cell_index,
    fit_focal_plane_layout,
    fit_fp6_exposure,
    fp6_design_matrix,
    learn_fp6_prior,
    predict_fp6_moments,
    render_gaussian_psf_stamp,
)
from .physical import (
    DEFAULT_JITTER_SIGMA_ANISO_ARCSEC,
    DEFAULT_JITTER_SIGMA_ISO_ARCSEC,
    AtmosphereConfig,
    AtmosphereLayer,
    GriddedPsfField,
    JitterKernel,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    anisotropic_zenith_stretch,
    build_atmosphere_layers,
    bufton_wind,
    ccd_pathologies_from_latents,
    cn2_from_seeing,
    draw_psf_latents,
    enu_sky_basis,
    jitter_from_latents,
    megacam_layout,
    noll_zernikes,
    powerlaw_lam_eff,
    project_enu_to_sky,
    r0_from_cn2,
    render_physical_psf_grid,
    sed_beta_from_gi,
    simulate_star_moments,
    unweighted_moments,
    zenith_direction_sky,
)
from .scoring import (
    angular_power_spectrum,
    closure,
    fit_predict_fp6_gp8,
    fit_predict_poly_ccd,
    moments_to_et,
    rho_statistics,
    slice_trace,
)
from .wrappers import (
    PiffPsfField,
    PsfExField,
    PsfExModel,
    fit_piff_ccd,
)

__all__ = [
    "AtmosphereConfig",
    "AtmosphereLayer",
    "ChromaticPsfMoments",
    "DEFAULT_JITTER_SIGMA_ANISO_ARCSEC",
    "DEFAULT_JITTER_SIGMA_ISO_ARCSEC",
    "FocalPlaneLayout",
    "Fp6Fit",
    "Fp6Prior",
    "Gp8Hyperparams",
    "Gp8Model",
    "GriddedPsfField",
    "JitterKernel",
    "MomentPsfField",
    "OpticsConfig",
    "PhysicalPsfConfig",
    "PhysicalPsfField",
    "PiffPsfField",
    "PsfExField",
    "PsfExModel",
    "SiteConfig",
    "angular_power_spectrum",
    "anisotropic_zenith_stretch",
    "atmosphere_gp",
    "bufton_wind",
    "build_atmosphere_layers",
    "ccd_pathologies_from_latents",
    "chromatic",
    "chromatic_psf_moments",
    "closure",
    "cn2_from_seeing",
    "coarse_cell_index",
    "draw_psf_latents",
    "enu_sky_basis",
    "fine_cell_index",
    "fit_focal_plane_layout",
    "fit_fp6_exposure",
    "fit_gp8_hyperparams",
    "fit_piff_ccd",
    "fit_predict_fp6_gp8",
    "fit_predict_poly_ccd",
    "focal_plane",
    "fp6_design_matrix",
    "gp8_kernel",
    "jitter_from_latents",
    "learn_fp6_prior",
    "load_bandpass",
    "matern_5_6",
    "megacam_layout",
    "moments_to_et",
    "noll_zernikes",
    "physical",
    "powerlaw_lam_eff",
    "predict_fp6_moments",
    "predict_gp8",
    "project_enu_to_sky",
    "r0_from_cn2",
    "render_gaussian_psf_stamp",
    "render_physical_psf_grid",
    "rho_statistics",
    "scoring",
    "sed_beta_from_gi",
    "sed_photon_weights",
    "sed_weighted_psf",
    "simulate_star_moments",
    "slice_trace",
    "unweighted_moments",
    "wrappers",
    "zenith_direction_sky",
]
