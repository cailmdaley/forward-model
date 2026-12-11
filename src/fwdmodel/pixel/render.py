"""Dual-backend galaxy stamp renderer written once against the GalSim API.

Runs C++ ``galsim`` by default and switches to ``jax_galsim`` when ``backend="jax"``
is requested for automatic differentiation or batched GPU/CPU ``vmap`` rendering on
the supported profile subset.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

import numpy as np

BackendName = Literal["galsim", "jax"]

JAX_SUPPORTED_PROFILES = frozenset(
    {"point", "gaussian", "exponential", "spergel", "bdf_spergel", "stamp"}
)
JAX_SUPPORTED_PSFS = frozenset({"gaussian", "moffat", "interpolated"})


@dataclass(frozen=True)
class PsfSpec:
    """Backend-agnostic PSF specification.

    Parameters
    ----------
    kind : {"interpolated", "moffat", "gaussian", "kolmogorov", "airy"}
        PSF profile family. ``kolmogorov`` and ``airy`` require ``backend="galsim"``.
    image : array-like or None
        2D PSF postage stamp for ``kind="interpolated"``.
    scale : float or None
        Pixel scale [arcsec/px] of ``image`` for ``kind="interpolated"``.
    x_interpolant : str
        Interpolant name (``"lanczos3"``, ``"lanczos5"``, ``"quintic"``) for ``kind="interpolated"``.
    fwhm : float or None
        FWHM [arcsec] for parametric PSFs.
    beta : float
        Moffat power-law index (must exceed 1.1 on ``backend="jax"``).
    g1, g2 : float
        Optional PSF shear components (reduced-shear convention).
    lam_over_diam : float or None
        Diffraction scale [arcsec] for ``kind="airy"`` (C++ GalSim only).
    """

    kind: str
    image: Any = None
    scale: float | None = None
    x_interpolant: str = "lanczos3"
    fwhm: float | None = None
    beta: float = 3.5
    g1: float = 0.0
    g2: float = 0.0
    lam_over_diam: float | None = None


@dataclass(frozen=True)
class GalaxyParams:
    """Backend-agnostic single-object morphology and lensing parameters.

    All numeric fields may be Python floats or JAX tracers when ``backend="jax"``.
    """

    profile: str
    flux: Any = 1.0
    hlr: Any = 0.5
    g1: Any = 0.0
    g2: Any = 0.0
    mu: Any = 1.0
    dx: Any = 0.0
    dy: Any = 0.0
    sersic_n: Any = 1.0
    spergel_nu: Any = -0.6
    bulge_frac: Any = 0.0
    bulge_hlr: Any = 0.25
    stamp_image: Any = None
    stamp_scale: float | None = None


@lru_cache(maxsize=2)
def get_backend_module(backend: BackendName = "galsim"):
    """Return ``galsim`` or ``jax_galsim``, shimming GalSim 2.6.1 if needed."""
    if backend == "galsim":
        import galsim

        return galsim
    if backend == "jax":
        import galsim
        import galsim.errors

        if not hasattr(galsim.errors, "GalSimFFTSizeWarning"):
            class _GalSimFFTSizeWarning(galsim.errors.GalSimWarning):
                pass

            galsim.errors.GalSimFFTSizeWarning = _GalSimFFTSizeWarning

        import jax_galsim

        return jax_galsim
    raise ValueError(f"Unknown render backend {backend!r}; expected 'galsim' or 'jax'.")


def _make_gsparams(gs, backend: BackendName, fft_size: int | None):
    if fft_size is None:
        return None
    return gs.GSParams(minimum_fft_size=int(fft_size), maximum_fft_size=int(fft_size))


def _make_interpolant(gs, name: str):
    key = name.lower()
    if key == "lanczos3":
        return gs.Lanczos(3)
    if key == "lanczos5":
        return gs.Lanczos(5)
    if key == "quintic":
        return gs.Quintic()
    raise ValueError(f"Unsupported x_interpolant {name!r}.")


def build_psf(
    psf: PsfSpec | Any,
    *,
    backend: BackendName = "galsim",
    fft_size: int | None = None,
    dtype: Any = None,
):
    """Construct a ``GSObject`` PSF on the chosen backend.

    If ``psf`` is already a ``GSObject`` for the chosen backend, it is returned directly.
    """
    gs = get_backend_module(backend)
    if isinstance(psf, gs.GSObject):
        return psf
    if not isinstance(psf, PsfSpec):
        raise TypeError(f"Expected PsfSpec or {backend} GSObject, got {type(psf).__name__}.")

    kind = psf.kind.lower()
    if backend == "jax" and kind not in JAX_SUPPORTED_PSFS:
        raise NotImplementedError(
            f"PSF kind {kind!r} is not implemented in jax_galsim; "
            f"use backend='galsim' or one of {sorted(JAX_SUPPORTED_PSFS)}."
        )

    gsparams = _make_gsparams(gs, backend, fft_size)

    if kind == "interpolated":
        if psf.image is None or psf.scale is None:
            raise ValueError("PsfSpec(kind='interpolated') requires both image and scale.")
        if backend == "jax":
            import jax.numpy as jnp

            arr = jnp.asarray(psf.image, dtype=dtype if dtype is not None else jnp.float64)
            im = gs.Image(arr, scale=psf.scale)
        else:
            arr = np.ascontiguousarray(psf.image, dtype=dtype if dtype is not None else np.float64)
            im = gs.Image(arr, scale=psf.scale)
        obj = gs.InterpolatedImage(
            im,
            x_interpolant=_make_interpolant(gs, psf.x_interpolant),
            gsparams=gsparams,
        )
    elif kind == "moffat":
        if psf.fwhm is None:
            raise ValueError("PsfSpec(kind='moffat') requires fwhm.")
        obj = gs.Moffat(beta=psf.beta, fwhm=psf.fwhm, flux=1.0, gsparams=gsparams)
    elif kind == "gaussian":
        if psf.fwhm is None:
            raise ValueError("PsfSpec(kind='gaussian') requires fwhm.")
        obj = gs.Gaussian(fwhm=psf.fwhm, flux=1.0, gsparams=gsparams)
    elif kind == "kolmogorov":
        if psf.fwhm is None:
            raise ValueError("PsfSpec(kind='kolmogorov') requires fwhm.")
        obj = gs.Kolmogorov(fwhm=psf.fwhm, flux=1.0, gsparams=gsparams)
    elif kind == "airy":
        if psf.lam_over_diam is None:
            raise ValueError("PsfSpec(kind='airy') requires lam_over_diam.")
        obj = gs.Airy(lam_over_diam=psf.lam_over_diam, flux=1.0, gsparams=gsparams)
    else:
        raise ValueError(f"Unknown PSF kind {psf.kind!r}.")

    if psf.g1 != 0.0 or psf.g2 != 0.0:
        obj = obj.shear(g1=psf.g1, g2=psf.g2)
    return obj


def build_galaxy(
    params: GalaxyParams,
    *,
    backend: BackendName = "galsim",
    fft_size: int | None = None,
    dtype: Any = None,
):
    """Construct a sheared, magnified galaxy ``GSObject`` on the chosen backend."""
    gs = get_backend_module(backend)
    gsparams = _make_gsparams(gs, backend, fft_size)
    kind = params.profile.lower()

    if kind == "point":
        gal = gs.DeltaFunction(flux=params.flux, gsparams=gsparams)
    elif kind == "gaussian":
        gal = gs.Gaussian(half_light_radius=params.hlr, flux=params.flux, gsparams=gsparams)
    elif kind == "exponential":
        gal = gs.Exponential(half_light_radius=params.hlr, flux=params.flux, gsparams=gsparams)
    elif kind == "spergel":
        gal = gs.Spergel(
            nu=params.spergel_nu,
            half_light_radius=params.hlr,
            flux=params.flux,
            gsparams=gsparams,
        )
    elif kind == "bdf_spergel":
        bulge = gs.Spergel(
            nu=params.spergel_nu,
            half_light_radius=params.bulge_hlr,
            flux=params.flux * params.bulge_frac,
            gsparams=gsparams,
        )
        disc = gs.Exponential(
            half_light_radius=params.hlr,
            flux=params.flux * (1.0 - params.bulge_frac),
            gsparams=gsparams,
        )
        gal = gs.Add([bulge, disc], gsparams=gsparams)
    elif kind == "stamp":
        if params.stamp_image is None or params.stamp_scale is None:
            raise ValueError("GalaxyParams(profile='stamp') requires stamp_image and stamp_scale.")
        if backend == "jax":
            import jax.numpy as jnp

            arr = jnp.asarray(params.stamp_image, dtype=dtype if dtype is not None else jnp.float64)
            im = gs.Image(arr, scale=params.stamp_scale)
        else:
            arr = np.ascontiguousarray(params.stamp_image, dtype=dtype if dtype is not None else np.float64)
            im = gs.Image(arr, scale=params.stamp_scale)
        gal = gs.InterpolatedImage(im, flux=params.flux, gsparams=gsparams)
    elif kind == "sersic":
        if backend == "jax":
            # Exact analytic special cases (n=0.5 Gaussian, n=1.0 Exponential) work natively.
            if isinstance(params.sersic_n, (int, float)) and abs(params.sersic_n - 0.5) < 1e-12:
                gal = gs.Gaussian(half_light_radius=params.hlr, flux=params.flux, gsparams=gsparams)
            elif isinstance(params.sersic_n, (int, float)) and abs(params.sersic_n - 1.0) < 1e-12:
                gal = gs.Exponential(half_light_radius=params.hlr, flux=params.flux, gsparams=gsparams)
            else:
                raise NotImplementedError(
                    f"Sersic(n={params.sersic_n!r}) is not implemented in jax_galsim "
                    "(only n=0.5 via Gaussian and n=1.0 via Exponential are exact); "
                    "use backend='galsim' or profile='spergel'."
                )
        else:
            gal = gs.Sersic(
                n=float(params.sersic_n),
                half_light_radius=float(params.hlr),
                flux=float(params.flux),
                gsparams=gsparams,
            )
    elif kind in ("devaucouleurs", "bdf"):
        if backend == "jax":
            raise NotImplementedError(
                f"Profile {kind!r} requires DeVaucouleurs, which is not implemented in jax_galsim; "
                "use backend='galsim' or profile='bdf_spergel'."
            )
        if kind == "devaucouleurs":
            gal = gs.DeVaucouleurs(
                half_light_radius=float(params.hlr),
                flux=float(params.flux),
                gsparams=gsparams,
            )
        else:
            bulge = gs.DeVaucouleurs(
                half_light_radius=float(params.bulge_hlr),
                flux=float(params.flux) * float(params.bulge_frac),
                gsparams=gsparams,
            )
            disc = gs.Exponential(
                half_light_radius=float(params.hlr),
                flux=float(params.flux) * (1.0 - float(params.bulge_frac)),
                gsparams=gsparams,
            )
            gal = gs.Add([bulge, disc], gsparams=gsparams)
    else:
        raise ValueError(f"Unknown galaxy profile {params.profile!r}.")

    if kind != "point":
        gal = gal.shear(g1=params.g1, g2=params.g2).magnify(params.mu)
    return gal


def render_stamp(
    params: GalaxyParams,
    psf: PsfSpec | Any,
    *,
    nx: int,
    ny: int,
    scale: float,
    backend: BackendName = "galsim",
    fft_size: int | None = None,
    method: str = "fft",
    dtype: Any = None,
):
    """Render a single PSF-convolved, pixel-integrated stamp on either backend.

    Returns a 2D ``np.ndarray`` (``backend="galsim"``) or ``jax.Array`` (``backend="jax"``)
    of shape ``(ny, nx)``. When ``backend="jax"`` and ``fft_size`` is set to a fixed power
    of two (e.g. ``128`` or ``256``), this function is compatible with ``jax.jit``,
    ``jax.vmap``, and ``jax.grad`` / ``jax.jacfwd``.
    """
    gs = get_backend_module(backend)
    if backend == "jax":
        import jax.numpy as jnp

        draw_dtype = dtype if dtype is not None else jnp.float64
    else:
        draw_dtype = dtype if dtype is not None else np.float64

    gsparams = _make_gsparams(gs, backend, fft_size)
    psf_obj = build_psf(psf, backend=backend, fft_size=fft_size, dtype=draw_dtype)
    gal_obj = build_galaxy(params, backend=backend, fft_size=fft_size, dtype=draw_dtype)
    conv = gs.Convolve([gal_obj, psf_obj], gsparams=gsparams)
    im = conv.drawImage(
        nx=int(nx),
        ny=int(ny),
        scale=scale,
        offset=(params.dx, params.dy),
        method=method,
        dtype=draw_dtype,
    )
    return im.array


def render_batch(
    profile: str,
    columns: dict[str, Any],
    psf: PsfSpec | Any,
    *,
    nx: int,
    ny: int,
    scale: float,
    backend: BackendName = "galsim",
    fft_size: int | None = 128,
    method: str = "fft",
    dtype: Any = None,
    spergel_nu: float = -0.6,
):
    """Render a batch of ``N`` galaxies sharing one PSF and profile family.

    ``columns`` must contain 1D arrays of length ``N`` for ``flux``, ``hlr``, ``g1``,
    ``g2``, ``mu``, ``dx``, ``dy`` (and ``bulge_frac``, ``bulge_hlr`` for ``bdf`` /
    ``bdf_spergel``, or ``sersic_n`` for ``sersic``).
    """
    if backend == "jax":
        import jax
        import jax.numpy as jnp

        if fft_size is None:
            raise ValueError("render_batch(backend='jax') requires a static integer fft_size for vmap/jit.")
        draw_dtype = dtype if dtype is not None else jnp.float64
        psf_obj = build_psf(psf, backend="jax", fft_size=fft_size, dtype=draw_dtype)

        flux = jnp.asarray(columns["flux"], dtype=draw_dtype)
        hlr = jnp.asarray(columns["hlr"], dtype=draw_dtype)
        g1 = jnp.asarray(columns["g1"], dtype=draw_dtype)
        g2 = jnp.asarray(columns["g2"], dtype=draw_dtype)
        mu = jnp.asarray(columns["mu"], dtype=draw_dtype)
        dx = jnp.asarray(columns["dx"], dtype=draw_dtype)
        dy = jnp.asarray(columns["dy"], dtype=draw_dtype)
        n = flux.shape[0]
        bf = jnp.asarray(columns.get("bulge_frac", np.zeros(n)), dtype=draw_dtype)
        bhlr = jnp.asarray(columns.get("bulge_hlr", np.full(n, 0.25)), dtype=draw_dtype)

        def _one(f, r, e1, e2, m, x, y, b_f, b_r):
            p = GalaxyParams(
                profile=profile,
                flux=f,
                hlr=r,
                g1=e1,
                g2=e2,
                mu=m,
                dx=x,
                dy=y,
                spergel_nu=spergel_nu,
                bulge_frac=b_f,
                bulge_hlr=b_r,
            )
            return render_stamp(
                p, psf_obj, nx=nx, ny=ny, scale=scale, backend="jax",
                fft_size=fft_size, method=method, dtype=draw_dtype,
            )

        return jax.jit(jax.vmap(_one))(flux, hlr, g1, g2, mu, dx, dy, bf, bhlr)

    if backend == "galsim":
        draw_dtype = dtype if dtype is not None else np.float64
        psf_obj = build_psf(psf, backend="galsim", fft_size=fft_size, dtype=draw_dtype)
        flux = np.asarray(columns["flux"])
        n = len(flux)
        out = np.empty((n, ny, nx), dtype=draw_dtype)
        for i in range(n):
            p = GalaxyParams(
                profile=profile,
                flux=float(flux[i]),
                hlr=float(columns["hlr"][i]),
                g1=float(columns["g1"][i]),
                g2=float(columns["g2"][i]),
                mu=float(columns["mu"][i]),
                dx=float(columns["dx"][i]),
                dy=float(columns["dy"][i]),
                sersic_n=float(columns["sersic_n"][i]) if "sersic_n" in columns else 1.0,
                spergel_nu=float(columns["spergel_nu"][i]) if "spergel_nu" in columns else spergel_nu,
                bulge_frac=float(columns["bulge_frac"][i]) if "bulge_frac" in columns else 0.0,
                bulge_hlr=float(columns["bulge_hlr"][i]) if "bulge_hlr" in columns else 0.25,
            )
            out[i] = render_stamp(
                p, psf_obj, nx=nx, ny=ny, scale=scale, backend="galsim",
                fft_size=fft_size, method=method, dtype=draw_dtype,
            )
        return out

    raise ValueError(f"Unknown render backend {backend!r}; expected 'galsim' or 'jax'.")
