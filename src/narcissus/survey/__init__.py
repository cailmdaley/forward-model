"""Survey: how the sky was observed, and what that does to a catalogue without rendering images.

- `skymaps`: survey-property maps, foregrounds, footprints and randoms.
- `selection`: the imprint of observing conditions on a galaxy sample.
- `transfer`: an emulator of detection and measurement, fitted on source injections.
- `surveys`: loaders for particular surveys.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["skymaps", "selection", "transfer", "surveys"])
