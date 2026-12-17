"""Redshift distributions: what photometry and clustering say about the redshifts of a sample.

- `calibration`: self-organising maps, direct and two-map calibration, and weak-lensing modes of `n(z)`.
- `redshift_clustering`: `n(z)` from cross-correlation with a spectroscopic sample.
- `frostz`: differentiable template-fitting photometric redshifts.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["calibration", "redshift_clustering", "frostz"])
