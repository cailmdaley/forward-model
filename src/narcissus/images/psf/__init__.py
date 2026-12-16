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
"""

from . import atmosphere_gp, chromatic, focal_plane, physical, wrappers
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
    AtmosphereConfig,
    AtmosphereLayer,
    GriddedPsfField,
    OpticsConfig,
    PhysicalPsfConfig,
    PhysicalPsfField,
    SiteConfig,
    anisotropic_zenith_stretch,
    build_atmosphere_layers,
    bufton_wind,
    cn2_from_seeing,
    enu_sky_basis,
    noll_zernikes,
    powerlaw_lam_eff,
    project_enu_to_sky,
    r0_from_cn2,
    render_physical_psf_grid,
    sed_beta_from_gi,
    zenith_direction_sky,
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
    "FocalPlaneLayout",
    "Fp6Fit",
    "Fp6Prior",
    "Gp8Hyperparams",
    "Gp8Model",
    "GriddedPsfField",
    "MomentPsfField",
    "OpticsConfig",
    "PhysicalPsfConfig",
    "PhysicalPsfField",
    "PiffPsfField",
    "PsfExField",
    "PsfExModel",
    "SiteConfig",
    "anisotropic_zenith_stretch",
    "atmosphere_gp",
    "bufton_wind",
    "build_atmosphere_layers",
    "chromatic",
    "chromatic_psf_moments",
    "cn2_from_seeing",
    "coarse_cell_index",
    "enu_sky_basis",
    "fine_cell_index",
    "fit_focal_plane_layout",
    "fit_fp6_exposure",
    "fit_gp8_hyperparams",
    "fit_piff_ccd",
    "focal_plane",
    "fp6_design_matrix",
    "gp8_kernel",
    "learn_fp6_prior",
    "load_bandpass",
    "matern_5_6",
    "noll_zernikes",
    "physical",
    "powerlaw_lam_eff",
    "predict_fp6_moments",
    "predict_gp8",
    "project_enu_to_sky",
    "r0_from_cn2",
    "render_gaussian_psf_stamp",
    "render_physical_psf_grid",
    "sed_beta_from_gi",
    "sed_photon_weights",
    "sed_weighted_psf",
    "wrappers",
    "zenith_direction_sky",
]
