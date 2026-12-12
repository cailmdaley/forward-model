"""Minimal standalone reproducer for JAX-GalSim / GalSim 2.6.1 ImportError.

`jax_galsim/errors.py` imports `GalSimFFTSizeWarning` from `galsim.errors`, which
was added in GalSim 2.7.0. `JAX-GalSim`'s packaging metadata already declares
`Requires-Dist: galsim>=2.7.0`, so this ImportError occurs only when `JAX-GalSim`
is installed with `--no-deps` against an older GalSim (such as GalSim 2.6.1 in the
Alliance wheelhouse).
"""

from __future__ import annotations

import importlib.metadata

import galsim


def main() -> None:
    meta = importlib.metadata.metadata("JAX-GalSim")
    req_galsim = [r for r in (meta.get_all("Requires-Dist") or []) if "galsim" in r.lower()]
    print(f"galsim={galsim.__version__}")
    print(f"JAX-GalSim={importlib.metadata.version('JAX-GalSim')} requires={req_galsim}")
    print(f"hasattr(galsim.errors, 'GalSimFFTSizeWarning') = {hasattr(galsim.errors, 'GalSimFFTSizeWarning')}")
    try:
        import jax_galsim  # noqa: F401
        print("import jax_galsim: OK")
    except Exception as exc:
        print(f"import jax_galsim: RAISES {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
