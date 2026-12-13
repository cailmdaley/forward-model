"""Public entry point: ``measure(batch, config) -> ShearEstimate``.

Two estimators implement ``genshear.interface.ShearEstimator``:

* ``GaussFit`` (recommended, note 20 sec. 0): joint MAP elliptical-Gaussian fit in
  reconvolved space, 90-degree symmetrising noise, exact low-rank Stein trace.
* ``Moments``: pole-free weighted moments with a closed-form trace.  Twenty times
  cheaper, n_eff about 1.3x lower than the fit at SNR 10, and 20x less sensitive to a
  mis-estimated sigma.

Both return e in the sky frame (reduced-shear convention for the fit, distortion-like
for moments), the full 2x2 response R = de/dg per object (unbiased in the mean: average
R over objects, never divide per object) and no additive term (c = 0 by symmetry).

Selection (production default, ``Config.selection``; notes/33).  Each object gets a smooth
weight w from its OWN measured S/N and size (10 < S/N < 500, 0.707 < T/T_psf < 3, sigmoid
width 0.075 in the logs; ``genshear.selection``), and ``Rw`` = R^[w e], the exact Stein
response of the weighted ellipticity, selection response included.  The shear of a sample is
g = (sum Rw)^-1 sum w e; never sum w R, which misses the selection response.  ``extra``
carries ln S/N and the Stein pieces (R_lnsnr, P_lnsnr, Q_lnsnr) from which a smooth bin in
measured S/N composes its own exact response (``validation.calib.smooth``).  With
``selection=None``, w = 1 and Rw = R, as before.

Padded operator (v1 default, notes/34).  L X and L Sigma on a periodic stamp are wrong near its edge (x X jumps
across the periodic boundary, K = Gamma/Psi wraps light round), which biased extended galaxies by up to 1.5% in
R (notes/33 sec. 0.2, notes/44 issue 1).  Now the estimator sees the central ``stamp_size`` (51) pixels of the
input stamps, and the reconvolution, L and the noise act on the whole input (tapered over its outer
``edge_taper`` px) zero-padded by ``pad`` px: the estimator's gradient and low-rank Hessian are embedded in that
grid (``stein.embed_lowrank``).  Exact up to the light beyond the input stamp: needs ``margin`` = 12 px of real
data around the footprint, i.e. 75-px input stamps for the 51-px footprint (smaller stamps shrink the
footprint).  ``margin = pad = 0`` is the old periodic stamp.

Detection (``Config.detection``, notes/34, ``genshear.detection``).  A smooth peak-weight detection weight W of
the stamp's coadd-like detection field multiplies w, and Rw is the exact response of W w e, detection response
included; ``extra`` carries the selection-only ``w_sel``/``Rw_sel`` (truth-position analysis on the same
objects), ``Rw_fixdet`` = W R^[w e] (detection uncalibrated) and diagnostics (``det_*``).  ``flags`` marks
objects with no usable epoch, and (never seen so far) non-finite results; diagnostics
such as the fit's final gradient decrement are in ``extra`` and never select anything,
because a flag that differs between shear branches is a selection.

Outliers (notes/35 issue 1).  Never exclude an object because its fit looks unconverged or its R^ is extreme: that is
a noise-dependent cut.  The extreme GaussFit case seen so far (R^ ~ 1e5 with w = 1) was a very extended galaxy whose
epochs disagreed (the simulation had not drawn it in one exposure): the joint MAP then has nearly degenerate secondary
solutions and R^ a heavy tail.  The production size window removes such objects smoothly (T/T_psf >> 3 gives
w < 1e-12 and |Rw| < 1e-7 in every noise realisation; tests/genshear/test_extended.py), so it is calibrated and
finite-variance by construction.  Inconsistent epochs themselves are a data problem, to be removed by geometry (masks,
off-chip, missing exposures), never by a test on the measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from genshear.estimators.gaussfit import Prior
from genshear.interface import ShearEstimate, StampBatch
from genshear.detection import Detection
from genshear.selection import Selection
from genshear.multiepoch import embed_psf, epoch_keys, measure_object, usable_epochs
from genshear.operators import make_grid, to_fft_order

FLAG_NO_EPOCHS = 1      # every epoch masked near the object (mask-dependent, the same in every shear branch)
FLAG_NONFINITE = 2      # non-finite e or R: data-dependent, so a selection; not expected to occur
DETECTION_KEYS = ("Rw_fixdet", "Rw_naive", "R_det", "det_w", "det_snr", "det_y", "det_nw", "det_ncand", "det_npeak",
                  "det_dropped", "det_truncated")


@dataclass(frozen=True)
class Config:
    """Everything that defines the estimator (all fixed numbers, none data-dependent)."""

    estimator: str = "gaussfit"      # "gaussfit" or "moments"
    gamma_scale: float = 1.25        # sigma_Gamma / PSF major-axis sigma
    symmetrise: bool = True          # add the minimal 90-degree symmetrising noise (c = 0)
    weight_floor: float = 0.01       # W = 1/(S + floor max S)
    prior: Prior = field(default_factory=Prior)
    gn_steps: int = 8                # damped Gauss-Newton steps of the fit (a fixed map, no convergence test)
    damping: float = 0.1             # initial Levenberg damping; decays by 0.3 per step
    gn_init: str = "prior"           # fit initialiser: "prior" (size at the prior mean) or "moments" (notes/35)
    conv_weight: tuple[float, float] | None = None   # GaussFit with selection: smooth weight on the fit's final
                                     # decrement, e.g. (1, 3): 1 below 1, 0 above 3.  Exact, but does NOT remove the
                                     # response tail of blends (notes/35), so off by default
    moments_size2: float = 0.09      # arcsec^2 added to Gamma's variance for the moments weight
    moments_kfac: float = 2.0        # kappa = kfac sqrt(Var B)
    gain: float | None = None        # e-/ADU; enables source Poisson noise and the Price term (gaussfit; padded or
                                     # periodic, notes/35)
    mask_radius: float | None = None  # pixels; an epoch with a masked pixel this close is dropped
                                      # (None: the estimator's footprint, 8 px fit, 12 px moments)
    selection: Selection | None = field(default_factory=Selection)   # smooth S/N and size selection (None: w = 1)
    detection: Detection | None = None   # smooth peak-weight detection about the stamp centre (genshear.detection)
    apodize: tuple[float, float] | None = None   # (r0, r1) px: the estimator sees T X, T = 1 inside r0, 0 beyond r1
    # Padded operator (notes/34).  The estimator sees the central N = min(stamp_size, n_in - 2 margin) pixels of
    # the n_in-px input stamps; L, the reconvolution and the noise act on the input tapered over its outer
    # edge_taper px and zero-padded by pad px per side.  Default: 75-px inputs -> 51-px footprint, 99-px operator
    # grid.  margin = pad = 0 is the pre-v1 periodic stamp (exact only for compact objects: notes/33, 44).
    stamp_size: int = 51
    margin: int = 12
    pad: int = 12
    edge_taper: int = 4
    batch_size: int = 128            # objects per jitted call (pad to this: one compilation per epoch count)
    epoch_budget: int | None = 512   # at most this many object-epochs per call (memory: smaller batches for
                                     # objects with many epochs; None: always batch_size)
    dtype: str = "float32"

    def __post_init__(self):
        if self.estimator not in ("gaussfit", "moments"):
            raise ValueError(f"unknown estimator {self.estimator!r}")
        if self.conv_weight is not None and not 0 < self.conv_weight[0] < self.conv_weight[1]:
            raise ValueError("conv_weight must be (lo, hi) with 0 < lo < hi")
        if self.gn_init not in ("prior", "moments"):
            raise ValueError(f"unknown gn_init {self.gn_init!r}")
        if self.gain is not None and self.estimator != "gaussfit":
            raise ValueError("the Price term needs a model of the noiseless image: gaussfit only")
        if self.dtype == "float64" and not jax.config.jax_enable_x64:
            raise ValueError("float64 needs jax_enable_x64")
        if self.stamp_size % 2 != 1:
            raise ValueError("stamp_size must be odd")
        if self.margin > 0 and self.edge_taper > self.margin:
            raise ValueError("the edge taper must lie inside the margin")
        if self.mask_radius is None:
            object.__setattr__(self, "mask_radius", 8.0 if self.estimator == "gaussfit" else 12.0)


MIN_FOOTPRINT = 21


def grid_sizes(n_in: int, cfg: Config) -> tuple[int, int]:
    """(estimator footprint N, operator grid M') for input stamps of size n_in.

    N = min(stamp_size, n_in - 2 margin); M' = n_in + 2 pad.  M' = N is the periodic stamp (no padding)."""
    n_est = min(cfg.stamp_size, n_in - 2 * cfg.margin)
    if n_est < MIN_FOOTPRINT:
        raise ValueError(f"{n_in}-px stamps leave a {n_est}-px footprint inside the {cfg.margin}-px margin: cut "
                         f"stamps of at least {cfg.stamp_size + 2 * cfg.margin} px, or set margin=pad=0 (periodic)")
    n_op = n_in + 2 * cfg.pad
    return n_est, n_op


@partial(jax.jit, static_argnames=("cfg",))
def _measure_batch(images, masks, psfs, jac, offset, sigma, seed_hi, seed_lo, ep_index, sign, cfg):
    n_in = images.shape[-1]
    n_est, n_op = grid_sizes(n_in, cfg)
    grid = make_grid(n_est, images.dtype)
    grid_op = None if n_op == n_est else make_grid(n_op, images.dtype)

    def one(im, ma, ps, ja, of, si, hi, lo, idx, sg):
        keys = epoch_keys(hi, lo, idx)
        return measure_object(to_fft_order(im), to_fft_order(ma), to_fft_order(ps), ja, of, si, keys, grid, cfg,
                              sign=sg, grid_op=grid_op)

    return jax.vmap(one)(images, masks, psfs, jac, offset, sigma, seed_hi, seed_lo, ep_index, sign)


def measure(batch: StampBatch, config: Config = Config()) -> ShearEstimate:
    """Measure every object of ``batch`` (any mix of epoch counts)."""
    batch.validate()
    n_obj, size = batch.n_obj, batch.images.shape[-1]
    dt = np.dtype(config.dtype)
    usable = usable_epochs(batch.masks, batch.centres, config.mask_radius)
    obj_of_epoch = np.repeat(np.arange(n_obj), batch.n_epoch)
    index_in_obj = np.arange(len(obj_of_epoch)) - batch.obj_start[obj_of_epoch]
    n_used = np.bincount(obj_of_epoch, usable, n_obj).astype(int)
    psfs = embed_psf(batch.psfs, size)
    seed = np.asarray(batch.seed, np.uint64)
    seed_hi, seed_lo = (seed >> np.uint64(32)).astype(np.uint32), (seed & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    sign = np.ones(n_obj) if batch.noise_sign is None else np.asarray(batch.noise_sign, float)
    offset = np.stack([batch.centres[:, 1], batch.centres[:, 0]], 1) - (size - 1) / 2.0     # (x, y)

    keys = ("e", "R", "R_naive", "max_abs_K") + (("decrement", "flux", "size2") if config.estimator == "gaussfit" else ())
    if config.selection is not None:
        keys += ("w", "Rw", "lnsnr", "R_lnsnr", "P_lnsnr", "Q_lnsnr", "T_psf") \
            + (("ln_size_ratio",) if config.estimator == "gaussfit" else ("ln_rho",)) \
            + (("w_conv", "dec_conv") if config.estimator == "gaussfit" and config.conv_weight is not None else ())
    if config.detection is not None:
        keys += (() if config.selection is not None else ("w", "Rw")) + DETECTION_KEYS \
            + (("w_sel", "Rw_sel") if config.selection is not None else ())
    shapes = {"e": (2,), "R": (2, 2), "R_naive": (2, 2), "Rw": (2, 2), "R_lnsnr": (2,), "P_lnsnr": (2, 2),
              "Q_lnsnr": (2,), "Rw_fixdet": (2, 2), "Rw_naive": (2, 2), "Rw_sel": (2, 2), "R_det": (2,), "det_y": (2,)}
    out = {k: np.full((n_obj,) + shapes.get(k, ()), np.nan) for k in keys}
    jit_config = replace(config, mask_radius=0.0, batch_size=0, epoch_budget=None)   # host-side fields: no recompilation
    pending = []                       # dispatch every batch before reading any: host prep overlaps compute
    for n_ep in np.unique(n_used[n_used > 0]):
        bs = config.batch_size if config.epoch_budget is None else \
            max(1, min(config.batch_size, 2 ** int(np.log2(max(1, config.epoch_budget // n_ep)))))
        objs = np.flatnonzero(n_used == n_ep)
        # usable epochs of these objects, in object order: (n_b, n_ep)
        sel = np.flatnonzero(usable & (n_used[obj_of_epoch] == n_ep)).reshape(len(objs), n_ep)
        for s in range(0, len(objs), bs):
            o, ep = objs[s:s + bs], sel[s:s + bs]
            pad = np.concatenate([np.arange(len(o)), np.full(bs - len(o), len(o) - 1)])
            o_p, ep_p = o[pad], ep[pad]
            pending.append((o, _measure_batch(
                jnp.asarray(batch.images[ep_p], dt), jnp.asarray(batch.masks[ep_p]), jnp.asarray(psfs[ep_p], dt),
                jnp.asarray(batch.jacobians[ep_p], dt), jnp.asarray(offset[ep_p], dt),
                jnp.asarray(batch.sigma[ep_p], dt), jnp.asarray(seed_hi[o_p]), jnp.asarray(seed_lo[o_p]),
                jnp.asarray(index_in_obj[ep_p], jnp.int32), jnp.asarray(sign[o_p], dt), jit_config)))
    for o, res in pending:
        for k in keys:
            out[k][o] = np.asarray(res[k], np.float64)[:len(o)]
    finite = np.isfinite(out["e"]).all(1) & np.isfinite(out["R"]).all((1, 2))
    weighted = config.selection is not None or config.detection is not None
    if weighted:
        finite &= np.isfinite(out["w"]) & np.isfinite(out["Rw"]).all((1, 2))
    flags = np.where(n_used == 0, FLAG_NO_EPOCHS, np.where(finite, 0, FLAG_NONFINITE))
    good = flags == 0
    e, R = np.where(good[:, None], out.pop("e"), 0.0), np.where(good[:, None, None], out.pop("R"), 0.0)
    if not weighted:
        w, Rw = np.ones(n_obj), None
    else:
        w, Rw = np.where(good, out.pop("w"), 0.0), np.where(good[:, None, None], out.pop("Rw"), 0.0)
    extra = dict(out, n_epoch_used=n_used, n_epoch_dropped=np.asarray(batch.n_epoch) - n_used)
    return ShearEstimate(e=e, R=R, w=w, flags=flags, c=None, extra=extra, Rw=Rw)


class GaussFit:
    """Joint MAP Gaussian fit + exact Stein response (the recommended configuration)."""

    name = "genshear_gaussfit"

    def __init__(self, config: Config | None = None):
        self.config = config or Config(estimator="gaussfit")

    def measure(self, batch: StampBatch) -> ShearEstimate:
        return measure(batch, self.config)


class Moments:
    """Pole-free weighted moments + closed-form Stein response."""

    name = "genshear_moments"

    def __init__(self, config: Config | None = None):
        self.config = config or Config(estimator="moments")

    def measure(self, batch: StampBatch) -> ShearEstimate:
        return measure(batch, self.config)
