"""The contract between a shear estimator and the validation harness.

The harness (``validation/``) knows nothing about how an estimator works, and an
estimator knows nothing about simulations, truth or calibration.  They meet here:

* :class:`StampBatch` is what an estimator receives: multi-epoch postage stamps
  of a batch of objects, with everything needed to model them (PSF image, local
  WCS Jacobian, noise level, pixel mask).  Epochs of all objects are stored flat
  and grouped per object by ``obj_start`` (CSR layout), because the number of
  epochs varies from object to object.
* :class:`ShearEstimate` is what it returns: per-object ellipticity ``e``, the
  response ``R = de/dg`` (2x2), an optional additive term ``c`` to subtract,
  a weight and a flag.  The harness forms the response-weighted shear
  ``g = (sum w R)^-1 sum w (e - c)`` and compares it with the input shear.
  A data-dependent weight (a selection) has a response of its own: an estimator
  that measures w from the same pixels returns ``Rw`` = d(w e)/dg per object,
  and then ``g = (sum Rw)^-1 sum w (e - c)``.
* :class:`ShearEstimator` is the protocol: a ``name`` and a batched ``measure``.

Conventions
-----------
* Ellipticity and shear are in the local sky frame (u, v) defined by the
  Jacobian, in the reduced-shear convention used by GalSim and ngmix
  (``|g| = (a - b)/(a + b)``).  Estimators measuring a distortion-like quantity
  just return their own e and R: the harness only needs ``e`` and ``de/dg``
  to be consistent.
* Jacobians follow GalSim: ``jac = [[du/dx, du/dy], [dv/dx, dv/dy]]`` in arcsec
  per pixel, where x is the column and y the row of the stamp array.
* ``centre`` is the object position in stamp pixel coordinates (row, col),
  0-based, so a stamp of size N centred exactly on a pixel has centre
  ((N - 1)/2, (N - 1)/2).  The PSF image is centred on its central pixel.
* ``mask`` is True for pixels that must be ignored (off the CCD, unsimulated,
  flagged).  The stamp holds 0 there.
* ``seed`` is a per-object random seed that is identical for the same object in
  every shear branch.  Estimators that draw random numbers (metacal's noise,
  stochastic trace estimators) must use it so that the paired +/-g analysis
  cancels their noise too.
* ``noise_sign`` (optional, +1 or -1 per object; default +1) multiplies any noise
  the estimator draws from ``seed``.  Simulations with antithetic pixel noise
  (the same object seen with +n and -n) give both images the same seed and
  opposite signs, so that the added noise is antithetic too and the odd-in-noise
  terms cancel in the pair, as in Phase 2's design; real data never set it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import numpy as np


@dataclass
class StampBatch:
    """Multi-epoch postage stamps for ``n_obj`` objects (``n_ep`` epochs in all)."""

    images: np.ndarray      # (n_ep, N, N) float32, ADU
    masks: np.ndarray       # (n_ep, N, N) bool, True = ignore
    psfs: np.ndarray        # (n_ep, Np, Np) float32, unit sum, centred
    jacobians: np.ndarray   # (n_ep, 2, 2) arcsec/pixel, GalSim convention
    centres: np.ndarray     # (n_ep, 2) object (row, col) in stamp pixels
    sigma: np.ndarray       # (n_ep,) white-noise standard deviation, ADU
    obj_start: np.ndarray   # (n_obj + 1,) epoch offsets: object i owns epochs [start[i], start[i+1])
    seed: np.ndarray        # (n_obj,) uint64, same object -> same seed in every branch
    object_id: np.ndarray   # (n_obj,) int64, identifies the object across branches
    noise_sign: np.ndarray | None = None   # (n_obj,) +-1: sign of the estimator's added noise (antithetic sims)

    @property
    def n_obj(self) -> int:
        return len(self.obj_start) - 1

    @property
    def n_epoch(self) -> np.ndarray:
        return np.diff(self.obj_start)

    def epochs(self, i: int) -> slice:
        """Slice of the flat epoch arrays that belongs to object ``i``."""
        return slice(int(self.obj_start[i]), int(self.obj_start[i + 1]))

    def validate(self) -> None:
        n_ep = self.images.shape[0]
        for name in ("masks", "psfs", "jacobians", "centres", "sigma"):
            if getattr(self, name).shape[0] != n_ep:
                raise ValueError(f"{name} has {getattr(self, name).shape[0]} epochs, images {n_ep}")
        if self.obj_start[0] != 0 or self.obj_start[-1] != n_ep or np.any(np.diff(self.obj_start) < 0):
            raise ValueError("obj_start must run monotonically from 0 to the number of epochs")
        if self.noise_sign is not None and not np.all(np.abs(self.noise_sign) == 1):
            raise ValueError("noise_sign must be +1 or -1")
        for name in ("seed", "object_id") + (("noise_sign",) if self.noise_sign is not None else ()):
            if len(getattr(self, name)) != self.n_obj:
                raise ValueError(f"{name} must have one entry per object")


@dataclass
class ShearEstimate:
    """Per-object output of an estimator; arrays have length ``n_obj``.

    ``extra`` carries estimator-specific columns that the harness may use for
    selections or diagnostics (e.g. metacal's sheared s/n for the selection
    response); every array in it must have ``n_obj`` as its first dimension.
    """

    e: np.ndarray                    # (n, 2)
    R: np.ndarray                    # (n, 2, 2), R[:, i, j] = d e_i / d g_j
    w: np.ndarray                    # (n,)
    flags: np.ndarray                # (n,) int, 0 = good
    c: np.ndarray | None = None      # (n, 2) additive term, subtracted from e
    extra: dict[str, np.ndarray] = field(default_factory=dict)
    Rw: np.ndarray | None = None     # (n, 2, 2) response of w e (selection response included), replaces w R

    @classmethod
    def from_diagonal(cls, e, R_diag, w=None, flags=None, c=None, extra=None) -> "ShearEstimate":
        """Build an estimate from a diagonal response given as (n, 2)."""
        e = np.asarray(e, float)
        n = e.shape[0]
        R = np.zeros((n, 2, 2))
        R[:, 0, 0], R[:, 1, 1] = np.asarray(R_diag, float).T
        return cls(e=e, R=R, w=np.ones(n) if w is None else np.asarray(w, float),
                   flags=np.zeros(n, int) if flags is None else np.asarray(flags, int),
                   c=c, extra={} if extra is None else extra)

    def validate(self, n_obj: int) -> None:
        shapes = {"e": (n_obj, 2), "R": (n_obj, 2, 2), "w": (n_obj,), "flags": (n_obj,)}
        if self.c is not None:
            shapes["c"] = (n_obj, 2)
        if self.Rw is not None:
            shapes["Rw"] = (n_obj, 2, 2)
        for name, shape in shapes.items():
            if getattr(self, name).shape != shape:
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {shape}")
        for name, arr in self.extra.items():
            if arr.shape[0] != n_obj:
                raise ValueError(f"extra[{name!r}] has {arr.shape[0]} rows, expected {n_obj}")


@runtime_checkable
class ShearEstimator(Protocol):
    """Anything with a ``name`` and a batched ``measure`` is an estimator."""

    name: str

    def measure(self, batch: StampBatch) -> ShearEstimate:
        ...
