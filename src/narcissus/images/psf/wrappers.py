"""`psf_model` wrappers for Piff and PSFEx conforming to `narcissus.contracts.PsfField`.

Provides:
- `PiffPsfField`: evaluates fitted `piff.PSF` models per `(exp_id, ccd_id, band)` as
  unit-sum `PsfStamp` objects (`includes_pixel=True`, `StampOrigin.TRUE_CENTER`).
- `fit_piff_ccd`: fits a `piff.SimplePSF` (`PixelGrid` + `BasisPolynomial`) on one CCD's
  star postage stamps.
- Re-exports `PsfExField` and `PsfExModel` from `narcissus.survey.surveys.unions_conditions`.

Not differentiable: external PSF model wrappers.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from narcissus.contracts import PsfStamp, RenderMode, StampOrigin
from narcissus.survey.surveys.unions_conditions import PsfExField, PsfExModel

__all__ = [
    "PiffPsfField",
    "PsfExField",
    "PsfExModel",
    "fit_piff_ccd",
]


def fit_piff_ccd(
    stamps: np.ndarray,
    variances: np.ndarray,
    u_arcsec: np.ndarray,
    v_arcsec: np.ndarray,
    *,
    pixel_scale: float = 0.187,
    model_scale: float | None = None,
    model_size: int = 25,
    poly_order: int = 2,
    max_iter: int = 10,
) -> tuple[Any, tuple[float, float]]:
    """Fit a Piff `SimplePSF` (`PixelGrid` + `BasisPolynomial`) to one CCD's star stamps.

    Parameters
    ----------
    stamps : np.ndarray
        Star postage stamps of shape `(N, ny, nx)`.
    variances : np.ndarray
        Per-star sky variance `(N,)` used for inverse-variance pixel weights.
    u_arcsec, v_arcsec : np.ndarray
        Star coordinates `(N,)` in arcseconds on the tangent plane.
    pixel_scale : float, optional
        Native CCD pixel scale in arcsec/pixel.
    model_scale : float, optional
        `PixelGrid` sampling scale in arcsec/pixel (defaults to `pixel_scale`; use
        `0.7 * pixel_scale` for PSFEx-like oversampling).
    model_size : int, optional
        Number of `PixelGrid` samples along each axis.
    poly_order : int, optional
        Spatial polynomial degree (`BasisPolynomial(poly_order)`).
    max_iter : int, optional
        Maximum Piff fitting iterations.

    Returns
    -------
    psf : piff.SimplePSF
        Fitted Piff PSF object.
    center_arcsec : tuple[float, float]
        Mean `(u_center, v_center)` subtracted when converting to local pixel coordinates.
    """
    import galsim
    import piff

    scale = pixel_scale if model_scale is None else float(model_scale)
    wcs = galsim.PixelScale(pixel_scale)
    u_arr = np.asarray(u_arcsec, dtype=np.float64)
    v_arr = np.asarray(v_arcsec, dtype=np.float64)
    uc, vc = float(np.mean(u_arr)), float(np.mean(v_arr))

    stars = []
    for stamp, var, uu, vv in zip(stamps, variances, u_arr, v_arr):
        arr = np.asarray(stamp, dtype=np.float64)
        ny, nx = arr.shape
        x = (uu - uc) / pixel_scale
        y = (vv - vc) / pixel_scale
        x0 = int(np.floor(x)) - nx // 2
        y0 = int(np.floor(y)) - ny // 2
        im = galsim.Image(arr, xmin=x0, ymin=y0, wcs=wcs)
        w = galsim.Image(np.full_like(arr, 1.0 / float(var), dtype=np.float64), xmin=x0, ymin=y0, wcs=wcs)
        stars.append(piff.Star(piff.StarData(im, im.true_center, weight=w), None))

    psf = piff.SimplePSF(
        piff.PixelGrid(scale, model_size),
        piff.BasisPolynomial(poly_order),
        outliers=None,
        max_iter=max_iter,
    )
    psf.fit(stars, {0: wcs}, None)
    return psf, (uc, vc)


@dataclass(frozen=True)
class PiffPsfField:
    """`PsfField`-compliant evaluator for fitted Piff PSF models (`psf_model`).

    Parameters
    ----------
    models : Mapping[tuple[int, int, str], Any]
        Mapping from `(exp_id, ccd_id, band)` to a fitted `piff.PSF` object (anything
        exposing `.draw(x, y, chipnum=..., stamp_size=...)`).
    world_to_pixel : Callable[[float, float, int, int, str], tuple[float, float]]
        Maps `(ra, dec, exp_id, ccd_id, band)` to `(x, y)` in the Piff model's pixel frame.
    pixel_scale : float
        Native pixel scale in arcsec/pixel.
    stamp_size : int, optional
        Output postage-stamp size in pixels (odd integer recommended).
    chipnum_map : Mapping[tuple[int, int, str], int], optional
        Optional override for the `chipnum` argument passed to `psf.draw`. Defaults to `0`.
    """

    models: Mapping[tuple[int, int, str], Any]
    world_to_pixel: Callable[[float, float, int, int, str], tuple[float, float]]
    pixel_scale: float
    stamp_size: int = 33
    chipnum_map: Mapping[tuple[int, int, str], int] = field(default_factory=dict)
    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    color_bounds: Mapping[str, tuple[float, float]] | None = None
    apodize_params: tuple[float, float] | None = None
    calib_flux_radius: float | None = None

    def eval(
        self,
        ra: float,
        dec: float,
        *,
        exp_id: int,
        ccd_id: int,
        band: str,
        sed_id: int | None = None,
        flux: float | None = None,
        color: float | Mapping[str, float] | None = None,
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp:
        del sed_id, flux, render_mode
        key = (int(exp_id), int(ccd_id), str(band))
        if key not in self.models:
            raise KeyError(f"No Piff model registered for (exp_id, ccd_id, band)={key}")
        psf = self.models[key]
        x, y = self.world_to_pixel(float(ra), float(dec), int(exp_id), int(ccd_id), str(band))
        chipnum = self.chipnum_map.get(key, 0)

        draw_kwargs: dict[str, Any] = {"chipnum": chipnum, "stamp_size": self.stamp_size}
        if color is not None:
            if isinstance(color, Mapping):
                if len(color) == 1:
                    draw_kwargs["color"] = float(next(iter(color.values())))
            else:
                draw_kwargs["color"] = float(color)
        try:
            drawn = psf.draw(float(x), float(y), **draw_kwargs)
        except TypeError:
            draw_kwargs.pop("color", None)
            drawn = psf.draw(float(x), float(y), **draw_kwargs)

        arr = np.asarray(drawn.array if hasattr(drawn, "array") else drawn, dtype=np.float64)
        total = float(arr.sum())
        if total != 0.0:
            arr = arr / total
        return PsfStamp(
            image=arr,
            pixel_scale=float(self.pixel_scale),
            includes_pixel=self.includes_pixel,
            stamp_origin=self.stamp_origin,
            interpolant=self.interpolant,
        )
