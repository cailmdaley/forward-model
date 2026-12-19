"""Images: from a truth catalogue and observing conditions to survey pixels.

- `psf`: point-spread-function models and physical PSF simulation.
- `sampling`: paired truth catalogues of sources to inject into a tile.
- `rendering`: galaxy and star stamps, with GalSim or the differentiable JAX-GalSim.
- `injection`: sources added to single exposures.
- `coaddition`: injected exposures coadded with SWarp.

The functions of `rendering`, `injection` and `coaddition` are also available from the package itself.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(
    __name__,
    ["psf", "sampling", "rendering", "injection", "coaddition", "systematics"],
    {
        "rendering": [
            "JAX_SUPPORTED_PROFILES",
            "JAX_SUPPORTED_PSFS",
            "GalaxyParams",
            "PsfSpec",
            "get_backend_module",
            "render_batch",
            "render_stamp",
        ],
        "injection": [
            "DEFAULT_FOLDING_THRESHOLD",
            "DEFAULT_MAX_FFT_SIZE",
            "DEFAULT_STAMP_MAX",
            "ImageSet",
            "InjectedExposure",
            "default_gsparams",
            "inject",
            "inject_arms",
        ],
        "coaddition": ["CoaddSet", "coadd", "coadd_psf_stamps"],
        "systematics": [
            "CompanionSpec",
            "EpochCondition",
            "SEXTRACTOR_GAUSS_3P0_7X7",
            "ab_mag_to_adu",
            "compose_reduced_shear",
            "compute_template_snr",
            "cross_ccd_exposure_covariance",
            "detect_and_mask_stamp",
            "make_counter_stretched_kernel",
            "render_multiepoch_scene",
        ],
    },
)
