"""Lazy package exports: a name is imported the first time it is used."""

from __future__ import annotations

import importlib
import sys
from collections.abc import Callable, Mapping, Sequence


def lazy_exports(
    package: str, modules: Sequence[str], names: Mapping[str, Sequence[str]] | None = None
) -> tuple[Callable[[str], object], Callable[[], list[str]], list[str]]:
    """Return the `__getattr__`, `__dir__` and `__all__` of a package whose contents load on first use.

    Importing the package then needs none of the dependencies of its modules.

    Parameters
    ----------
    package
        `__name__` of the package.
    modules
        Public submodules.
    names
        Public functions, classes and constants, listed under the submodule that defines them.
    """
    origin = {name: module for module, listed in (names or {}).items() for name in listed}
    public = sorted({*modules, *origin})

    def __getattr__(name: str) -> object:
        if name in origin:
            value = getattr(importlib.import_module(f"{package}.{origin[name]}"), name)
        elif name in modules:
            value = importlib.import_module(f"{package}.{name}")
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        setattr(sys.modules[package], name, value)
        return value

    return __getattr__, lambda: public, public
