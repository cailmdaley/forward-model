"""Survey: observing conditions and loaders that build `cond`.

- `skymaps`: survey-property maps, foregrounds, footprints and randoms.
- `surveys`: loaders for particular surveys.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["skymaps", "surveys"])
