"""Continuous spherical cosmological fields (`SkyFields`) as a JAX pytree.

Harmonic fields stay unwindowed (`pixel_window=None`) by default. Tools that
grid a field onto HEALPix pixels attach a `PixelWindow(nside, spin)` tag so
downstream power spectra cannot double-apply the pixel window.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax

from .. import sht
from .truth import Spin2Convention


@dataclass(frozen=True)
class PixelWindow:
    """HEALPix pixel-window tag attached whenever a field is gridded onto pixels."""

    nside: int
    spin: int

    def __post_init__(self) -> None:
        if self.nside < 1 or (self.nside & (self.nside - 1)) != 0:
            raise ValueError(f"nside must be a power of two >= 1, got {self.nside}")
        if self.spin not in (0, 2):
            raise ValueError(f"spin must be 0 or 2, got {self.spin}")


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SkyFields:
    """Upstream spherical harmonic fields produced by the lightcone engine.

    Array leaves (differentiable):
        z_eff: `(S,)` effective redshift of each radial shell.
        delta_alm: `(S, nalm)` complex overdensity spherical harmonic coefficients.
        kappa_alm: `(S, nalm)` complex convergence per shell or tomographic bin.
        gamma_alm: `(S, 2, nalm)` complex `[E, B]` shear in `spin2` convention.
        kappa_cmb_alm: `(nalm,)` complex CMB lensing convergence.
        truth_cls: forward-transformed truth angular power spectra.

    Static metadata (auxiliary pytree data):
        lmax: maximum multipole of the `alm` arrays.
        spin2: `Spin2Convention` of `gamma_alm` (defaults to `HEALPix`).
        pixel_window: `None` for unwindowed harmonic fields; `PixelWindow` if gridded.
    """

    z_eff: jax.Array
    lmax: int
    delta_alm: jax.Array | None = None
    kappa_alm: jax.Array | None = None
    gamma_alm: jax.Array | None = None
    kappa_cmb_alm: jax.Array | None = None
    truth_cls: jax.Array | None = None
    spin2: Spin2Convention = Spin2Convention.HEALPIX
    pixel_window: PixelWindow | None = None

    def __post_init__(self) -> None:
        if self.lmax < 0:
            raise ValueError(f"lmax must be >= 0, got {self.lmax}")
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        if self.pixel_window is not None and not isinstance(self.pixel_window, PixelWindow):
            raise ValueError(
                f"pixel_window must be a PixelWindow or None, got {self.pixel_window!r}"
            )
        expected_nalm = sht.nalm(self.lmax)
        for name, arr, expected_ndim in (
            ("delta_alm", self.delta_alm, 2),
            ("kappa_alm", self.kappa_alm, 2),
            ("gamma_alm", self.gamma_alm, 3),
            ("kappa_cmb_alm", self.kappa_cmb_alm, 1),
        ):
            if arr is None:
                continue
            if arr.ndim != expected_ndim:
                raise ValueError(f"{name} must have ndim={expected_ndim}, got {arr.ndim}")
            if arr.shape[-1] != expected_nalm:
                raise ValueError(
                    f"{name} trailing dimension {arr.shape[-1]} != nalm(lmax={self.lmax})={expected_nalm}"
                )
        if self.gamma_alm is not None and self.gamma_alm.shape[-2] != 2:
            raise ValueError(
                f"gamma_alm axis -2 must have length 2 ([E, B]), got {self.gamma_alm.shape}"
            )

    def tree_flatten(self):
        children = (
            self.z_eff,
            self.delta_alm,
            self.kappa_alm,
            self.gamma_alm,
            self.kappa_cmb_alm,
            self.truth_cls,
        )
        aux_data = (self.lmax, self.spin2, self.pixel_window)
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        lmax, spin2, pixel_window = aux_data
        z_eff, delta_alm, kappa_alm, gamma_alm, kappa_cmb_alm, truth_cls = children
        return cls(
            z_eff=z_eff,
            lmax=lmax,
            delta_alm=delta_alm,
            kappa_alm=kappa_alm,
            gamma_alm=gamma_alm,
            kappa_cmb_alm=kappa_cmb_alm,
            truth_cls=truth_cls,
            spin2=spin2,
            pixel_window=pixel_window,
        )
