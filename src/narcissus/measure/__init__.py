"""External survey-pipeline measurement adapters and baseline-aware truth matching.

Submodules and symbols are imported lazily so container-isolated adapters such as
`narcissus.measure.tractor.fit_tractor_stamp` work in environments without `pyarrow` or `jax`.
"""

from __future__ import annotations

import importlib
from typing import Any

_SUBMODULES = frozenset({"genshear", "metadetect", "sextractor", "shapepipe", "size_split", "tractor"})

_EXPORTS: dict[str, tuple[str, str]] = {
    "GenshearConfig": ("genshear", "GenshearConfig"),
    "genshear_estimate_to_measured_catalog": ("genshear", "genshear_estimate_to_measured_catalog"),
    "psf_matched_detect": ("genshear", "psf_matched_detect"),
    "run_genshear": ("genshear", "run_genshear"),
    "match": ("match", "match"),
    "MetadetectConfig": ("metadetect", "MetadetectConfig"),
    "build_metadetect_config": ("metadetect", "build_metadetect_config"),
    "capped_recon_psf": ("metadetect", "capped_recon_psf"),
    "make_ngmix_mbobs": ("metadetect", "make_ngmix_mbobs"),
    "metadetect_results_to_measured_catalog": ("metadetect", "metadetect_results_to_measured_catalog"),
    "patch_piff_header_wcs_loader": ("metadetect", "patch_piff_header_wcs_loader"),
    "run_metadetect_cell": ("metadetect", "run_metadetect_cell"),
    "SExtractorConfig": ("sextractor", "SExtractorConfig"),
    "resolve_container": ("sextractor", "resolve_container"),
    "run_sextractor": ("sextractor", "run_sextractor"),
    "sextractor_fits_to_measured_catalog": ("sextractor", "sextractor_fits_to_measured_catalog"),
    "ShapePipeConfig": ("shapepipe", "ShapePipeConfig"),
    "run_shapepipe": ("shapepipe", "run_shapepipe"),
    "shapepipe_cat_to_measured_catalog": ("shapepipe", "shapepipe_cat_to_measured_catalog"),
    "GenshearSizeSplitResult": ("size_split", "GenshearSizeSplitResult"),
    "MetacalHalfResponse": ("size_split", "MetacalHalfResponse"),
    "PairedSizeSplitResult": ("size_split", "PairedSizeSplitResult"),
    "SmoothSizeSplitSpec": ("size_split", "SmoothSizeSplitSpec"),
    "calibrate_genshear_paired_size_split": ("size_split", "calibrate_genshear_paired_size_split"),
    "calibrate_paired_size_split": ("size_split", "calibrate_paired_size_split"),
    "compute_metacal_response": ("size_split", "compute_metacal_response"),
    "decompose_size_split_selection_response": ("size_split", "decompose_size_split_selection_response"),
    "evaluate_smooth_size_split_weights": ("size_split", "evaluate_smooth_size_split_weights"),
    "smooth_window_weight": ("size_split", "smooth_window_weight"),
    "TractorConfig": ("tractor", "TractorConfig"),
    "TractorExposure": ("tractor", "TractorExposure"),
    "fit_tractor_stamp": ("tractor", "fit_tractor_stamp"),
    "run_tractor_stamp": ("tractor", "run_tractor_stamp"),
    "tractor_sources_to_measured_catalog": ("tractor", "tractor_sources_to_measured_catalog"),
}

__all__ = sorted(_SUBMODULES | _EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(f".{mod_name}", __name__)
        val = getattr(mod, attr)
        if name == mod_name:
            globals()[name] = val
        return val
    if name in _SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
