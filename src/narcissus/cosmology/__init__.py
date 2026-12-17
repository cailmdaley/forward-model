"""Cosmology: from cosmological parameters to power spectra.

- `theory`: background, growth, matter power spectrum, and the angular power spectra of matter shells.
- `spectra`: tomographic 3x2pt and 6x2pt angular power spectra and correlation functions.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["theory", "spectra"])
