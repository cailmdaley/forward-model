"""Sky-noise variance of a single exposure CCD from its blank pixels (notes/60 sec. 2, notes/61 sec. 1).

Why this exists.  The estimator needs the white-noise sigma of every epoch to ~1% in variance (GaussFit's Stein trace
scales with sigma^2, about -1e-3 in m per 1%; Moments is ~20x less sensitive).  UNIONS weight maps are binary (0/1),
and the header prediction sky/gain + RN^2 is off by -3 +- 6% per CCD, so sigma^2 has to come from the pixels.  The
variance also varies within a CCD (3.6% rms over 4 x 8 blocks, up to 13% in corners), so a local map is needed.

What it does.  ``tail_sigma`` is a lower-tail scale estimator, sigma = q(Phi(-1)) - q(Phi(-2)) (the -1 sigma and
-2 sigma quantiles): insensitive to the positive tail that faint sources put in "blank" sky, insensitive to the
background level (it is a difference of quantiles), and exact for Gaussian noise.  ``NoiseMap`` applies it in
mesh x mesh cells of blank pixels (default 256 px), fills empty cells from the nearest valid one, median-filters
3 x 3 and interpolates with a bicubic spline; ``NoiseMap(y, x)`` is the variance at CCD pixel positions.

Which pixels are blank is the caller's choice; it must not depend on the noise of the objects being measured.  The
recommended mask (and what notes/60-61 use) is the deep-coadd segmentation map (here UNIONS DR6), dilated, OR flags,
weight 0, saturation and cosmic rays.  The coadd is ~3x deeper than an exposure, so the mask covers sources too faint
to see in the exposure; it shares that exposure's noise only at the ~1/N_exp level, and only near sources.

Noise-independence of the map from a measured object.  sigma enters the estimator through its spectrum and trace, as
a number assumed fixed.  The map depends on the object's own stamp noise only through the blank pixels inside the
stamp: ~51^2 x (blank fraction) of the ~40k blank pixels of a 256-px cell, and the 3 x 3 median filter dilutes it
further.  The resulting X-dependence of sigma^2 is a relative fluctuation of order 5.3/sqrt(n_cell) x (stamp share)
~ 1e-3 x 0.05, whose effect on e is second order in a quantity Moments barely depends on.  It is not in the Stein
Hessian; it is bounded here rather than removed.

Bias of the lower-tail estimator (all for sigma^2; ``tail_bias`` evaluates these):

* **Statistical.**  For Gaussian noise the asymptotic variance of the quantile difference is
  [p1(1-p1)/f1^2 + p2(1-p2)/f2^2 - 2 p2(1-p1)/(f1 f2)] sigma^2/n = 6.98 sigma^2/n (p1 = Phi(-1), p2 = Phi(-2),
  f = phi at those points), so sd(sigma^2_hat)/sigma^2 = 5.28/sqrt(n): 0.24% for a 5M-pixel CCD, 2.6% for a
  40k-pixel 256-px cell, ~1% after the 3 x 3 median filter (the plain variance would give 1.41/sqrt(n): the
  robustness costs a factor 14 in effective pixels).  The finite-n bias of the quantiles is O(1/n), < 1e-4 here.
* **Positive contamination** (a fraction eps of blank pixels carrying source flux s): the quantiles solve
  (1 - eps) Phi(q/sigma) + eps E[Phi((q - s)/sigma)] = p.  For s >> sigma, d ln sigma/d eps = p1/f1 - p2/f2 = 0.234,
  i.e. **+0.47 eps in sigma^2** (the plain variance gains eps <s^2>/sigma^2, unbounded).  Faint contamination
  (s ~ sigma) biases less per pixel: ``tail_bias`` integrates any s distribution.  On UNIONS exposures with the
  dilated DR6 mask the blank-pixel mean exceeds the median by 0.011 sigma (notes/60), which bounds eps <s> and gives
  a sigma^2 bias below ~0.5%.
* **Negative outliers** (cold pixels, a fraction delta far below): sigma gains (1/f2 - 1/f1) delta = 14.4 delta;
  UNIONS P(z < -5) = 6.6e-6 gives +2e-4 in sigma^2.
* **Background errors** shift both quantiles equally: no bias (a gradient within a cell broadens the distribution
  by its variance, (grad x cell)^2/12, negligible for a 128-px-mesh background).
* **Spatial smoothing.**  The map is a smoothed version of the true variance field: structure on scales < ~2 meshes
  (the 3 x 3 median filter) is lost, so corners and amplifier boundaries are biased by up to the variation there.
  ``NoiseMap.residual_rms`` (cell values against the smoothed map) measures it per CCD.

Nothing here is data-dependent in its constants; everything is numpy (host side).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, stats
from scipy.interpolate import RectBivariateSpline

P1, P2 = stats.norm.cdf(-1.0), stats.norm.cdf(-2.0)
F1, F2 = stats.norm.pdf(-1.0), stats.norm.pdf(-2.0)
TAIL_VAR_FACTOR = (P1 * (1 - P1) / F1 ** 2 + P2 * (1 - P2) / F2 ** 2 - 2 * P2 * (1 - P1) / (F1 * F2))   # 6.98


def tail_sigma(x) -> float:
    """Lower-tail sigma: q(Phi(-1)) - q(Phi(-2)) of the values x (any shape; NaNs must be removed first)."""
    q1, q2 = np.percentile(np.asarray(x, np.float64).ravel(), [100 * P1, 100 * P2])
    return float(q1 - q2)


def tail_sigma_sd(n: int) -> float:
    """Asymptotic fractional standard deviation of tail_sigma(x)^2 for n Gaussian values (5.28/sqrt(n))."""
    return 2.0 * np.sqrt(TAIL_VAR_FACTOR / n)


def tail_bias(eps: float, s=None, delta: float = 0.0) -> float:
    """Fractional bias of tail_sigma^2 for Gaussian noise (unit sigma) contaminated by

    * a fraction ``eps`` of pixels with added positive signal ``s`` (array of values drawn from the contamination
      distribution, in sigma units; None: far above the noise), and
    * a fraction ``delta`` of pixels far below the noise (cold pixels).

    Exact (solves the mixture's quantile equations), not the linearised coefficients of the module docstring."""
    from scipy.optimize import brentq
    s = None if s is None else np.asarray(s, float).ravel()

    def cdf(q):
        c = (1.0 - eps - delta) * stats.norm.cdf(q) + delta
        if eps > 0:
            c = c + eps * (0.0 if s is None else float(np.mean(stats.norm.cdf(q - s))))
        return c

    q1 = brentq(lambda q: cdf(q) - P1, -10, 10)
    q2 = brentq(lambda q: cdf(q) - P2, -10, 10)
    return (q1 - q2) ** 2 - 1.0


@dataclass
class NoiseMap:
    """A smooth local noise-variance map of one CCD from its blank pixels.

    ``cells`` (my, mx) are the per-mesh tail variances (NaN where a cell had too few blank pixels), ``smooth`` the
    filled and median-filtered values the spline interpolates, ``n_blank`` the blank-pixel counts per cell, and
    ``total`` the tail variance of all blank pixels of the CCD together."""

    cells: np.ndarray
    smooth: np.ndarray
    n_blank: np.ndarray
    total: float
    shape: tuple[int, int]
    mesh: int

    @classmethod
    def from_pixels(cls, image, blank, mesh: int = 256, min_frac: float = 0.25, filter_size: int = 3) -> "NoiseMap":
        """image: background-subtracted CCD pixels (ny, nx); blank: bool (ny, nx), True where usable as sky.

        A cell is used if at least ``min_frac`` of its pixels are blank.  Returns None if no cell is."""
        image = np.asarray(image)
        blank = np.asarray(blank, bool)
        ny, nx = image.shape
        my, mx = int(np.ceil(ny / mesh)), int(np.ceil(nx / mesh))
        v = np.full((my, mx), np.nan)
        cnt = np.zeros((my, mx), np.int64)
        for j in range(my):
            for i in range(mx):
                sl = (slice(j * mesh, (j + 1) * mesh), slice(i * mesh, (i + 1) * mesh))
                b = blank[sl]
                cnt[j, i] = int(b.sum())
                if cnt[j, i] > min_frac * mesh * mesh:
                    v[j, i] = tail_sigma(image[sl][b]) ** 2
        if np.all(np.isnan(v)):
            return None
        s = v.copy()
        if np.isnan(s).any():
            idx = ndimage.distance_transform_edt(np.isnan(s), return_distances=False, return_indices=True)
            s = s[tuple(idx)]
        if filter_size > 1:
            s = ndimage.median_filter(s, size=filter_size, mode="nearest")
        return cls(cells=v, smooth=s, n_blank=cnt, total=tail_sigma(image[blank]) ** 2, shape=(ny, nx), mesh=mesh)

    def _spline(self):
        my, mx = self.smooth.shape
        if my < 2 or mx < 2:
            return None
        yc = (np.arange(my) + 0.5) * self.mesh - 0.5
        xc = (np.arange(mx) + 0.5) * self.mesh - 0.5
        return RectBivariateSpline(yc, xc, self.smooth, kx=min(3, my - 1), ky=min(3, mx - 1))

    def __call__(self, y, x):
        """Variance at CCD pixel positions (0-based row y, column x); positions are clipped to the CCD."""
        y, x = np.asarray(y, float), np.asarray(x, float)
        spl = self._spline()
        if spl is None:
            return np.full(np.broadcast(y, x).shape, float(np.median(self.smooth)))
        ny, nx = self.shape
        return spl.ev(np.clip(y, 0, ny - 1), np.clip(x, 0, nx - 1))

    def residual_rms(self) -> float:
        """rms of (cell value / map at the cell centre - 1) over valid cells: unresolved structure plus the cells'
        statistical noise (5.28/sqrt(n_blank) each), a per-CCD check of the smoothing."""
        my, mx = self.cells.shape
        yc = (np.arange(my) + 0.5) * self.mesh - 0.5
        xc = (np.arange(mx) + 0.5) * self.mesh - 0.5
        m = self(*np.meshgrid(yc, xc, indexing="ij"))
        ok = np.isfinite(self.cells)
        return float(np.sqrt(np.mean((self.cells[ok] / m[ok] - 1.0) ** 2))) if ok.any() else np.nan

    def statistical_sd(self) -> np.ndarray:
        """Per-cell fractional sd of the tail variance, 5.28/sqrt(n_blank) (inf for empty cells)."""
        with np.errstate(divide="ignore"):
            return np.where(self.n_blank > 0, 2.0 * np.sqrt(TAIL_VAR_FACTOR / np.maximum(self.n_blank, 1)), np.inf)
