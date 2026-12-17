"""ShapePipe-compatible 40-CCD MegaCam static optical template export and standalone evaluator.

Exports a versioned, self-contained artifact (FITS + NPZ + Parquet + schema.json +
zero-dependency pure-NumPy/SciPy standalone evaluator) so `CosmoStat/shapepipe` and
`[[unions/psf]]` can adopt static-template-residual PSF interpolation (`static_res_deg1`
and `static_res_rbf`) without depending on `narcissus`.

HARD BLINDING WALL: Strictly star/PSF optical template and residual interpolation utilities.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import importlib.util
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .sparse_interp import (
    StaticOpticalTemplate,
    eval_static_optical_template,
    fit_static_template_residual_psf,
    predict_static_template_residual_psf,
)

__all__ = [
    "SCHEMA_VERSION",
    "ShapePipeTemplateMetadata",
    "STANDALONE_EVALUATOR_SOURCE",
    "compute_template_sha256",
    "export_shapepipe_static_template",
    "load_shapepipe_static_template",
    "verify_standalone_evaluator_parity",
]

SCHEMA_VERSION = "1.0.0"


@dataclass(frozen=True)
class ShapePipeTemplateMetadata:
    """Provenance and schema metadata for an exported ShapePipe static optical template."""

    schema_version: str = SCHEMA_VERSION
    artifact_name: str = "megacam_static_psf_template_v1"
    instrument: str = "CFHT/MegaCam"
    survey: str = "UNIONS/CFIS-r"
    n_ccds: int = 40
    nx: int = 8
    ny: int = 16
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0
    pixel_scale_arcsec: float = 0.187
    shrink_n0: float = 20.0
    t_mode: str = "additive"
    n_exposures: int = 0
    n_stars: int = 0
    n_nights: int = 0
    date_min: str = ""
    date_max: str = ""
    source_git_sha: str = ""
    created_utc: str = ""
    template_sha256: str = ""
    default_methods: dict[str, dict[str, float | int | str]] = field(
        default_factory=lambda: {
            "static_res_deg1": {"method": "poly", "degree": 1, "ridge": 1e-2},
            "static_res_rbf": {
                "method": "rbf",
                "rbf_length_scale_px": 1200.0,
                "rbf_noise_var": 0.05,
            },
        }
    )


def compute_template_sha256(grid: np.ndarray, counts: np.ndarray) -> str:
    """Compute deterministic SHA-256 digest over float64 little-endian `(grid, counts)` arrays."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(grid, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(counts, dtype="<f8").tobytes())
    return h.hexdigest()


STANDALONE_EVALUATOR_SOURCE = '''"""Standalone ShapePipe-compatible 40-CCD MegaCam static PSF template evaluator.

Zero-dependency (pure NumPy + optional astropy.io.fits for .fits artifacts) drop-in
evaluator for static-template-residual MegaCam PSF interpolation (`static_res_deg1`
and `static_res_rbf`). Numerically identical (< 1e-12) to `narcissus.psf.sparse_interp`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StandaloneStaticTemplate:
    """Loaded 40-CCD static optical template `(dT_static, de1_static, de2_static)`."""

    grid: np.ndarray  # shape (n_ccds, ny, nx, 3), float64
    counts: np.ndarray  # shape (n_ccds, ny, nx), float64
    n_ccds: int = 40
    nx: int = 8
    ny: int = 16
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0
    shrink_n0: float = 20.0
    t_mode: str = "additive"
    metadata: dict[str, Any] | None = None


@dataclass(frozen=True)
class StandalonePolyFit:
    """Fitted per-CCD 2D polynomial residual model."""

    degree: int
    coeffs: np.ndarray
    n_train: int
    ridge: float
    ccd_nx: float = 2048.0
    ccd_ny: float = 4612.0


@dataclass(frozen=True)
class StandaloneResidualFit:
    """Fitted per-CCD static-template-residual PSF interpolator."""

    ccd: int
    method: str
    n_train: int
    t_mode: str = "additive"
    poly_fit: StandalonePolyFit | None = None
    train_x: np.ndarray | None = None
    train_y: np.ndarray | None = None
    rbf_mean: np.ndarray | None = None
    rbf_alpha: np.ndarray | None = None
    rbf_length_scale_px: float = 1200.0
    rbf_noise_var: float = 0.05


def _sha256_arrays(grid: np.ndarray, counts: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(grid, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(counts, dtype="<f8").tobytes())
    return h.hexdigest()


def load_static_template(path: str | Path, *, verify_sha256: bool = True) -> StandaloneStaticTemplate:
    """Load a ShapePipe-ready static optical template from `.fits`, `.npz`, or an artifact directory."""
    p = Path(path)
    if p.is_dir():
        fits_cands = sorted(p.glob("*.fits"))
        npz_cands = sorted(p.glob("*.npz"))
        if fits_cands:
            p = fits_cands[0]
        elif npz_cands:
            p = npz_cands[0]
        else:
            raise FileNotFoundError(f"No .fits or .npz template artifact found in {p}")

    suffix = p.suffix.lower()
    meta: dict[str, Any] = {}
    if suffix == ".npz":
        d = np.load(p, allow_pickle=False)
        grid = np.asarray(d["grid"], dtype=np.float64)
        counts = np.asarray(d["counts"], dtype=np.float64)
        if "metadata_json" in d.files:
            meta = json.loads(str(d["metadata_json"].item()))
        n_ccds = int(meta.get("n_ccds", grid.shape[0]))
        ny = int(meta.get("ny", grid.shape[1]))
        nx = int(meta.get("nx", grid.shape[2]))
        ccd_nx = float(meta.get("ccd_nx", 2048.0))
        ccd_ny = float(meta.get("ccd_ny", 4612.0))
        shrink_n0 = float(meta.get("shrink_n0", 20.0))
        t_mode = str(meta.get("t_mode", "additive"))
    elif suffix in (".fits", ".fit", ".fts"):
        from astropy.io import fits

        with fits.open(p) as hdul:
            hdr = hdul[0].header
            grid = np.asarray(hdul["TEMPLATE"].data, dtype=np.float64)
            counts = np.asarray(hdul["COUNTS"].data, dtype=np.float64)
            n_ccds = int(hdr.get("NCCDS", grid.shape[0]))
            ny = int(hdr.get("NYCELL", grid.shape[1]))
            nx = int(hdr.get("NXCELL", grid.shape[2]))
            ccd_nx = float(hdr.get("CCDNX", 2048.0))
            ccd_ny = float(hdr.get("CCDNY", 4612.0))
            shrink_n0 = float(hdr.get("SHRNKN0", 20.0))
            t_mode = str(hdr.get("TMODE", "additive"))
            meta = {
                "schema_version": str(hdr.get("SCHEMAV", "")),
                "instrument": str(hdr.get("INSTRUME", "")),
                "survey": str(hdr.get("SURVEY", "")),
                "template_sha256": str(hdr.get("TPLSHA25", "")) + str(hdr.get("TPLSHA2B", "")),
                "n_exposures": int(hdr.get("NEXP", 0)),
                "n_stars": int(hdr.get("NSTARS", 0)),
                "n_nights": int(hdr.get("NNIGHTS", 0)),
                "date_min": str(hdr.get("DATEMIN", "")),
                "date_max": str(hdr.get("DATEMAX", "")),
                "t_mode": t_mode,
            }
    else:
        raise ValueError(f"Unsupported template artifact format: {p}")

    expected_sha = str(meta.get("template_sha256", "")).strip()
    if verify_sha256 and expected_sha:
        actual_sha = _sha256_arrays(grid, counts)
        if actual_sha != expected_sha:
            raise ValueError(
                f"Template SHA-256 mismatch for {p}: expected {expected_sha}, got {actual_sha}"
            )

    return StandaloneStaticTemplate(
        grid=grid,
        counts=counts,
        n_ccds=n_ccds,
        nx=nx,
        ny=ny,
        ccd_nx=ccd_nx,
        ccd_ny=ccd_ny,
        shrink_n0=shrink_n0,
        t_mode=t_mode,
        metadata=meta,
    )


def eval_static_template(
    template: StandaloneStaticTemplate,
    ccd: np.ndarray | int,
    x: np.ndarray,
    y: np.ndarray,
    *,
    bilinear: bool = True,
) -> np.ndarray:
    """Evaluate `(dT_static, de1_static, de2_static)` at 1-based pixel coordinates `(ccd, x, y)`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if np.ndim(ccd) == 0:
        c_arr = np.full(len(x_arr), int(ccd), dtype=np.int64)
    else:
        c_arr = np.asarray(ccd, dtype=np.int64)

    c_arr = np.clip(c_arr, 0, template.n_ccds - 1)
    if not bilinear:
        ix = np.clip(np.floor((x_arr - 1.0) / template.ccd_nx * template.nx).astype(np.int64), 0, template.nx - 1)
        iy = np.clip(np.floor((y_arr - 1.0) / template.ccd_ny * template.ny).astype(np.int64), 0, template.ny - 1)
        cell = (c_arr * template.ny + iy) * template.nx + ix
        return template.grid.reshape(-1, 3)[cell]

    gx = (x_arr - 1.0) / template.ccd_nx * template.nx - 0.5
    gy = (y_arr - 1.0) / template.ccd_ny * template.ny - 0.5
    gx = np.clip(gx, 0.0, float(template.nx - 1))
    gy = np.clip(gy, 0.0, float(template.ny - 1))

    ix0 = np.floor(gx).astype(np.int64)
    iy0 = np.floor(gy).astype(np.int64)
    ix1 = np.minimum(ix0 + 1, template.nx - 1)
    iy1 = np.minimum(iy0 + 1, template.ny - 1)
    wx = (gx - ix0)[:, None]
    wy = (gy - iy0)[:, None]

    g = template.grid
    v00 = g[c_arr, iy0, ix0]
    v10 = g[c_arr, iy0, ix1]
    v01 = g[c_arr, iy1, ix0]
    v11 = g[c_arr, iy1, ix1]
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v10) + wy * ((1.0 - wx) * v01 + wx * v11)


def _poly2d_design_matrix(
    x: np.ndarray,
    y: np.ndarray,
    degree: int,
    *,
    ccd_nx: float = 2048.0,
    ccd_ny: float = 4612.0,
) -> np.ndarray:
    u = 2.0 * (np.asarray(x, dtype=np.float64) - 1.0) / float(ccd_nx) - 1.0
    v = 2.0 * (np.asarray(y, dtype=np.float64) - 1.0) / float(ccd_ny) - 1.0
    cols = []
    for total in range(int(degree) + 1):
        for b in range(total + 1):
            a = total - b
            cols.append((u ** a) * (v ** b))
    return np.column_stack(cols)


def _matern32_kernel(
    x1: np.ndarray,
    y1: np.ndarray,
    x2: np.ndarray,
    y2: np.ndarray,
    length_scale_px: float,
) -> np.ndarray:
    dx = x1[:, None] - x2[None, :]
    dy = y1[:, None] - y2[None, :]
    r = np.hypot(dx, dy) / max(float(length_scale_px), 1.0)
    s = np.sqrt(3.0) * r
    return (1.0 + s) * np.exp(-s)


def fit_static_residual_psf(
    ccd: int,
    x: np.ndarray,
    y: np.ndarray,
    T: np.ndarray,
    e1: np.ndarray,
    e2: np.ndarray,
    template: StandaloneStaticTemplate,
    *,
    method: str = "poly",
    degree: int = 1,
    weights: np.ndarray | None = None,
    ridge: float = 1e-2,
    rbf_length_scale_px: float = 1200.0,
    rbf_noise_var: float = 0.05,
    bilinear_template: bool = True,
) -> StandaloneResidualFit:
    """Subtract the static 40-CCD optical template and fit a per-CCD residual interpolator."""
    if method not in ("poly", "rbf"):
        raise ValueError(f"method must be 'poly' or 'rbf', got {method!r}")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    T_arr = np.asarray(T, dtype=np.float64)
    e1_arr = np.asarray(e1, dtype=np.float64)
    e2_arr = np.asarray(e2, dtype=np.float64)
    n_train = len(x_arr)
    if n_train == 0:
        raise ValueError("Cannot fit PSF residual with 0 stars")

    tpl = eval_static_template(template, int(ccd), x_arr, y_arr, bilinear=bilinear_template)
    if template.t_mode == "additive":
        res_T = T_arr - tpl[:, 0]
    else:
        res_T = T_arr / np.clip(1.0 + tpl[:, 0], 0.5, 1.5)
    res = np.column_stack([res_T, e1_arr - tpl[:, 1], e2_arr - tpl[:, 2]])

    if method == "poly":
        eff_deg = int(degree)
        if ridge <= 0.0:
            while eff_deg > 0 and (eff_deg + 1) * (eff_deg + 2) // 2 > n_train:
                eff_deg -= 1
        A = _poly2d_design_matrix(x_arr, y_arr, eff_deg, ccd_nx=template.ccd_nx, ccd_ny=template.ccd_ny)
        n_terms = A.shape[1]
        if weights is None:
            w = np.ones(n_train, dtype=np.float64)
        else:
            w = np.asarray(weights, dtype=np.float64)
            w = np.where(np.isfinite(w) & (w > 0.0), w, 0.0)
            w_mean = float(np.mean(w))
            w = w / w_mean if w_mean > 0.0 else np.ones(n_train, dtype=np.float64)
        sw = np.sqrt(w)[:, None]
        Aw = A * sw
        Yw = res * sw
        if ridge > 0.0:
            ata = Aw.T @ Aw
            pen = np.eye(n_terms, dtype=np.float64) * float(ridge)
            pen[0, 0] = 0.0
            coeffs = np.linalg.solve(ata + pen, Aw.T @ Yw)
        else:
            coeffs, *_ = np.linalg.lstsq(Aw, Yw, rcond=None)
        pfit = StandalonePolyFit(
            degree=eff_deg,
            coeffs=coeffs,
            n_train=n_train,
            ridge=float(ridge),
            ccd_nx=float(template.ccd_nx),
            ccd_ny=float(template.ccd_ny),
        )
        return StandaloneResidualFit(
            ccd=int(ccd),
            method="poly",
            n_train=n_train,
            t_mode=template.t_mode,
            poly_fit=pfit,
        )

    if weights is None:
        w = np.ones(n_train, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = np.where(np.isfinite(w) & (w > 0.0), w, 1.0)
        w = w / float(np.mean(w))

    mean_res = np.sum(res * w[:, None], axis=0) / float(np.sum(w))
    centered = res - mean_res[None, :]
    K = _matern32_kernel(x_arr, y_arr, x_arr, y_arr, rbf_length_scale_px)
    K[np.diag_indices_from(K)] += float(rbf_noise_var) / np.clip(w, 0.1, 10.0)
    alpha = np.linalg.solve(K, centered)
    return StandaloneResidualFit(
        ccd=int(ccd),
        method="rbf",
        n_train=n_train,
        t_mode=template.t_mode,
        train_x=x_arr.copy(),
        train_y=y_arr.copy(),
        rbf_mean=mean_res,
        rbf_alpha=alpha,
        rbf_length_scale_px=float(rbf_length_scale_px),
        rbf_noise_var=float(rbf_noise_var),
    )


def predict_static_residual_psf(
    fit: StandaloneResidualFit,
    template: StandaloneStaticTemplate,
    x: np.ndarray,
    y: np.ndarray,
    *,
    bilinear_template: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict `(T, e1, e2)` at `(x, y)` by adding back the static 40-CCD optical template."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    tpl = eval_static_template(template, fit.ccd, x_arr, y_arr, bilinear=bilinear_template)

    if fit.method == "poly":
        assert fit.poly_fit is not None
        A = _poly2d_design_matrix(
            x_arr, y_arr, fit.poly_fit.degree,
            ccd_nx=fit.poly_fit.ccd_nx, ccd_ny=fit.poly_fit.ccd_ny,
        )
        res_pred = A @ fit.poly_fit.coeffs
    else:
        assert fit.train_x is not None and fit.train_y is not None
        assert fit.rbf_mean is not None and fit.rbf_alpha is not None
        K_star = _matern32_kernel(x_arr, y_arr, fit.train_x, fit.train_y, fit.rbf_length_scale_px)
        res_pred = fit.rbf_mean[None, :] + K_star @ fit.rbf_alpha

    if fit.t_mode == "additive":
        T_pred = res_pred[:, 0] + tpl[:, 0]
    else:
        T_pred = res_pred[:, 0] * np.clip(1.0 + tpl[:, 0], 0.5, 1.5)
    return T_pred, res_pred[:, 1] + tpl[:, 1], res_pred[:, 2] + tpl[:, 2]


class ShapePipeStaticPsfInterpolator:
    """Drop-in ShapePipe helper wrapping the 40-CCD static optical template + residual interpolator."""

    def __init__(
        self,
        template: StandaloneStaticTemplate,
        *,
        method: str = "rbf",
        degree: int = 1,
        ridge: float = 1e-2,
        rbf_length_scale_px: float = 1200.0,
        rbf_noise_var: float = 0.05,
    ) -> None:
        self.template = template
        self.method = method
        self.degree = int(degree)
        self.ridge = float(ridge)
        self.rbf_length_scale_px = float(rbf_length_scale_px)
        self.rbf_noise_var = float(rbf_noise_var)

    @classmethod
    def from_artifact(cls, path: str | Path, **kwargs: Any) -> "ShapePipeStaticPsfInterpolator":
        return cls(load_static_template(path), **kwargs)

    def fit_ccd(
        self,
        ccd: int,
        x: np.ndarray,
        y: np.ndarray,
        T: np.ndarray,
        e1: np.ndarray,
        e2: np.ndarray,
        *,
        weights: np.ndarray | None = None,
    ) -> StandaloneResidualFit:
        return fit_static_residual_psf(
            ccd, x, y, T, e1, e2, self.template,
            method=self.method,
            degree=self.degree,
            weights=weights,
            ridge=self.ridge,
            rbf_length_scale_px=self.rbf_length_scale_px,
            rbf_noise_var=self.rbf_noise_var,
        )

    def predict_ccd(
        self,
        fit: StandaloneResidualFit,
        x: np.ndarray,
        y: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return predict_static_residual_psf(fit, self.template, x, y)
'''


def export_shapepipe_static_template(
    template: StaticOpticalTemplate,
    out_dir: str | Path,
    metadata: ShapePipeTemplateMetadata | None = None,
    *,
    write_fits: bool = True,
    write_npz: bool = True,
    write_parquet: bool = True,
    write_standalone_evaluator: bool = True,
) -> dict[str, Path]:
    """Export a `StaticOpticalTemplate` to a self-contained ShapePipe-ready artifact directory."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    grid64 = np.ascontiguousarray(template.grid, dtype=np.float64)
    counts64 = np.ascontiguousarray(template.counts, dtype=np.float64)
    sha256 = compute_template_sha256(grid64, counts64)
    now_utc = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    base = metadata or ShapePipeTemplateMetadata()
    meta_dict = asdict(base)
    meta_dict.update(
        {
            "schema_version": SCHEMA_VERSION,
            "n_ccds": int(template.n_ccds),
            "nx": int(template.nx),
            "ny": int(template.ny),
            "ccd_nx": float(template.ccd_nx),
            "ccd_ny": float(template.ccd_ny),
            "shrink_n0": float(template.shrink_n0),
            "t_mode": str(template.t_mode),
            "created_utc": base.created_utc or now_utc,
            "template_sha256": sha256,
            "grid_shape": list(grid64.shape),
            "grid_axes": ["ccd", "iy", "ix", "component[dT_static,de1_static,de2_static]"],
            "units": {
                "x_y": "1-based MegaCam CCD pixels",
                "dT_static": "arcsec^2 (additive) or dimensionless (fractional)",
                "de1_static": "dimensionless HSM/KSB ellipticity",
                "de2_static": "dimensionless HSM/KSB ellipticity",
            },
        }
    )

    stem = str(meta_dict["artifact_name"])
    written: dict[str, Path] = {}

    if write_npz:
        npz_path = out_path / f"{stem}.npz"
        np.savez(
            npz_path,
            grid=grid64,
            counts=counts64,
            n_ccds=np.int64(template.n_ccds),
            nx=np.int64(template.nx),
            ny=np.int64(template.ny),
            ccd_nx=np.float64(template.ccd_nx),
            ccd_ny=np.float64(template.ccd_ny),
            shrink_n0=np.float64(template.shrink_n0),
            metadata_json=np.array(json.dumps(meta_dict, sort_keys=True)),
        )
        written["npz"] = npz_path

    if write_fits:
        from astropy.io import fits

        fits_path = out_path / f"{stem}.fits"
        pri = fits.PrimaryHDU()
        hdr = pri.header
        hdr["SCHEMAV"] = (SCHEMA_VERSION, "ShapePipe static PSF template schema version")
        hdr["INSTRUME"] = (str(meta_dict["instrument"]), "Instrument")
        hdr["SURVEY"] = (str(meta_dict["survey"]), "Survey / band")
        hdr["NCCDS"] = (int(template.n_ccds), "Number of CCDs in mosaic")
        hdr["NXCELL"] = (int(template.nx), "Grid cells along CCD X")
        hdr["NYCELL"] = (int(template.ny), "Grid cells along CCD Y")
        hdr["CCDNX"] = (float(template.ccd_nx), "CCD X width in pixels")
        hdr["CCDNY"] = (float(template.ccd_ny), "CCD Y height in pixels")
        hdr["PIXSCALE"] = (float(meta_dict["pixel_scale_arcsec"]), "Pixel scale [arcsec/px]")
        hdr["SHRNKN0"] = (float(template.shrink_n0), "Empirical-Bayes shrinkage weight n0")
        hdr["TMODE"] = (str(template.t_mode), "Size residual mode (additive or fractional)")
        hdr["NEXP"] = (int(meta_dict["n_exposures"]), "Number of training exposures")
        hdr["NSTARS"] = (int(meta_dict["n_stars"]), "Number of training stars")
        hdr["NNIGHTS"] = (int(meta_dict["n_nights"]), "Number of training nights")
        hdr["DATEMIN"] = (str(meta_dict["date_min"]), "Earliest training exposure date")
        hdr["DATEMAX"] = (str(meta_dict["date_max"]), "Latest training exposure date")
        hdr["GITSHA"] = (str(meta_dict["source_git_sha"])[:40], "Source narcissus git SHA")
        hdr["CREATED"] = (str(meta_dict["created_utc"]), "UTC creation timestamp")
        # Split 64-char SHA-256 into two 32-char FITS cards (<= 68 chars limit)
        hdr["TPLSHA25"] = (sha256[:32], "SHA-256 hi-32")
        hdr["TPLSHA2B"] = (sha256[32:], "SHA-256 lo-32")

        hdu_tpl = fits.ImageHDU(data=grid64, name="TEMPLATE")
        hdu_tpl.header["COMP0"] = ("dT_static", "Component 0: static PSF size residual")
        hdu_tpl.header["COMP1"] = ("de1_static", "Component 1: static PSF e1 residual")
        hdu_tpl.header["COMP2"] = ("de2_static", "Component 2: static PSF e2 residual")

        hdu_cnt = fits.ImageHDU(data=counts64, name="COUNTS")

        # Per-CCD summary binary table for rapid inspection
        ccd_ids = np.arange(template.n_ccds, dtype=np.int32)
        ccd_stars = counts64.sum(axis=(1, 2))
        ccd_rms_dT = np.sqrt(np.mean(grid64[:, :, :, 0] ** 2, axis=(1, 2)))
        ccd_rms_de1 = np.sqrt(np.mean(grid64[:, :, :, 1] ** 2, axis=(1, 2)))
        ccd_rms_de2 = np.sqrt(np.mean(grid64[:, :, :, 2] ** 2, axis=(1, 2)))
        hdu_sum = fits.BinTableHDU.from_columns(
            [
                fits.Column(name="CCD", format="J", array=ccd_ids),
                fits.Column(name="N_STARS", format="D", array=ccd_stars),
                fits.Column(name="RMS_DT", format="D", array=ccd_rms_dT),
                fits.Column(name="RMS_DE1", format="D", array=ccd_rms_de1),
                fits.Column(name="RMS_DE2", format="D", array=ccd_rms_de2),
            ],
            name="CCD_SUMMARY",
        )
        fits.HDUList([pri, hdu_tpl, hdu_cnt, hdu_sum]).writeto(fits_path, overwrite=True)
        written["fits"] = fits_path

    if write_parquet:
        import pyarrow as pa
        import pyarrow.parquet as pq

        pq_path = out_path / f"{stem}.parquet"
        ccds, iys, ixs = np.meshgrid(
            np.arange(template.n_ccds, dtype=np.int32),
            np.arange(template.ny, dtype=np.int32),
            np.arange(template.nx, dtype=np.int32),
            indexing="ij",
        )
        x_center = 1.0 + (ixs.ravel() + 0.5) * (template.ccd_nx / template.nx)
        y_center = 1.0 + (iys.ravel() + 0.5) * (template.ccd_ny / template.ny)
        tbl = pa.table(
            {
                "ccd": ccds.ravel(),
                "iy": iys.ravel(),
                "ix": ixs.ravel(),
                "x_center_px": x_center.astype(np.float64),
                "y_center_px": y_center.astype(np.float64),
                "dT_static": grid64[:, :, :, 0].ravel(),
                "de1_static": grid64[:, :, :, 1].ravel(),
                "de2_static": grid64[:, :, :, 2].ravel(),
                "n_stars": counts64.ravel(),
            }
        )
        pq.write_table(tbl, pq_path, compression="snappy")
        written["parquet"] = pq_path

    schema_path = out_path / "schema.json"
    schema_path.write_text(json.dumps(meta_dict, indent=2, sort_keys=True) + "\n")
    written["schema"] = schema_path

    if write_standalone_evaluator:
        eval_path = out_path / "shapepipe_static_psf_evaluator.py"
        eval_path.write_text(STANDALONE_EVALUATOR_SOURCE)
        written["evaluator"] = eval_path

        readme_path = out_path / "README.md"
        readme_path.write_text(
            f"# ShapePipe-Ready MegaCam 40-CCD Static PSF Optical Template (`v{SCHEMA_VERSION}`)\n\n"
            f"- **Instrument / Survey:** `{meta_dict['instrument']}` / `{meta_dict['survey']}`\n"
            f"- **Training baseline:** `{meta_dict['n_exposures']:,}` exposures, "
            f"`{meta_dict['n_stars']:,}` clean stars, `{meta_dict['n_nights']}` nights "
            f"(`{meta_dict['date_min']}` – `{meta_dict['date_max']}`)\n"
            f"- **Grid:** `{template.n_ccds}` CCDs × `{template.ny} × {template.nx}` cells "
            f"(`t_mode={template.t_mode}`, `shrink_n0={template.shrink_n0}`)\n"
            f"- **SHA-256:** `{sha256}`\n\n"
            "## Drop-in Usage (Zero `narcissus` Dependency)\n\n"
            "```python\n"
            "from shapepipe_static_psf_evaluator import ShapePipeStaticPsfInterpolator\n\n"
            f"interp = ShapePipeStaticPsfInterpolator.from_artifact('{stem}.fits', method='rbf')\n"
            "fit = interp.fit_ccd(ccd, x_star, y_star, T_star, e1_star, e2_star)\n"
            "T_gal, e1_gal, e2_gal = interp.predict_ccd(fit, x_gal, y_gal)\n"
            "```\n"
        )
        written["readme"] = readme_path

    return written


def load_shapepipe_static_template(
    path: str | Path,
    *,
    verify_sha256: bool = True,
) -> tuple[StaticOpticalTemplate, dict[str, Any]]:
    """Load an exported ShapePipe `.fits` or `.npz` artifact back into `StaticOpticalTemplate`."""
    p = Path(path)
    if p.is_dir():
        fits_cands = sorted(p.glob("*.fits"))
        npz_cands = sorted(p.glob("*.npz"))
        p = fits_cands[0] if fits_cands else npz_cands[0]

    meta: dict[str, Any] = {}
    if p.suffix.lower() == ".npz":
        d = np.load(p, allow_pickle=False)
        grid = np.asarray(d["grid"], dtype=np.float64)
        counts = np.asarray(d["counts"], dtype=np.float64)
        if "metadata_json" in d.files:
            meta = json.loads(str(d["metadata_json"].item()))
        tpl = StaticOpticalTemplate(
            grid=grid,
            counts=counts,
            n_ccds=int(meta.get("n_ccds", grid.shape[0])),
            nx=int(meta.get("nx", grid.shape[2])),
            ny=int(meta.get("ny", grid.shape[1])),
            ccd_nx=float(meta.get("ccd_nx", 2048.0)),
            ccd_ny=float(meta.get("ccd_ny", 4612.0)),
            shrink_n0=float(meta.get("shrink_n0", 20.0)),
            t_mode=str(meta.get("t_mode", "additive")),
        )
    elif p.suffix.lower() in (".fits", ".fit", ".fts"):
        from astropy.io import fits

        with fits.open(p) as hdul:
            hdr = hdul[0].header
            grid = np.asarray(hdul["TEMPLATE"].data, dtype=np.float64)
            counts = np.asarray(hdul["COUNTS"].data, dtype=np.float64)
            meta = {
                "schema_version": str(hdr.get("SCHEMAV", "")),
                "instrument": str(hdr.get("INSTRUME", "")),
                "survey": str(hdr.get("SURVEY", "")),
                "template_sha256": str(hdr.get("TPLSHA25", "")) + str(hdr.get("TPLSHA2B", "")),
                "n_exposures": int(hdr.get("NEXP", 0)),
                "n_stars": int(hdr.get("NSTARS", 0)),
                "n_nights": int(hdr.get("NNIGHTS", 0)),
                "date_min": str(hdr.get("DATEMIN", "")),
                "date_max": str(hdr.get("DATEMAX", "")),
                "t_mode": str(hdr.get("TMODE", "additive")),
            }
            tpl = StaticOpticalTemplate(
                grid=grid,
                counts=counts,
                n_ccds=int(hdr.get("NCCDS", grid.shape[0])),
                nx=int(hdr.get("NXCELL", grid.shape[2])),
                ny=int(hdr.get("NYCELL", grid.shape[1])),
                ccd_nx=float(hdr.get("CCDNX", 2048.0)),
                ccd_ny=float(hdr.get("CCDNY", 4612.0)),
                shrink_n0=float(hdr.get("SHRNKN0", 20.0)),
                t_mode=str(hdr.get("TMODE", "additive")),
            )
    else:
        raise ValueError(f"Unsupported artifact format: {p}")

    expected_sha = str(meta.get("template_sha256", "")).strip()
    if verify_sha256 and expected_sha:
        actual_sha = compute_template_sha256(tpl.grid, tpl.counts)
        if actual_sha != expected_sha:
            raise ValueError(f"SHA-256 mismatch: expected {expected_sha}, got {actual_sha}")

    return tpl, meta


def verify_standalone_evaluator_parity(
    artifact_dir: str | Path,
    *,
    rng_seed: int = 20261215,
    n_test_points: int = 500,
) -> dict[str, float]:
    """Verify exact numerical agreement (< 1e-12) between standalone evaluator and `narcissus.psf`."""
    adir = Path(artifact_dir)
    eval_path = adir / "shapepipe_static_psf_evaluator.py"
    spec = importlib.util.spec_from_file_location("standalone_sp_psf_eval", eval_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules["standalone_sp_psf_eval"] = mod
    spec.loader.exec_module(mod)

    fits_files = sorted(adir.glob("*.fits"))
    npz_files = sorted(adir.glob("*.npz"))
    ref_tpl, _ = load_shapepipe_static_template(npz_files[0] if npz_files else fits_files[0])

    rng = np.random.default_rng(rng_seed)
    c_test = rng.integers(0, ref_tpl.n_ccds, size=n_test_points)
    x_test = rng.uniform(1.0, ref_tpl.ccd_nx, size=n_test_points)
    y_test = rng.uniform(1.0, ref_tpl.ccd_ny, size=n_test_points)

    results: dict[str, float] = {}
    for fmt, fpath in [("fits", fits_files[0] if fits_files else None), ("npz", npz_files[0] if npz_files else None)]:
        if fpath is None:
            continue
        st_tpl = mod.load_static_template(fpath, verify_sha256=True)
        for bil in (True, False):
            v_ref = eval_static_optical_template(ref_tpl, c_test, x_test, y_test, bilinear=bil)
            v_st = mod.eval_static_template(st_tpl, c_test, x_test, y_test, bilinear=bil)
            tag = f"eval_{fmt}_{'bilinear' if bil else 'nearest'}_max_abs_diff"
            results[tag] = float(np.max(np.abs(v_ref - v_st)))

        # Test both static_res_deg1 and static_res_rbf (weighted & unweighted) on a sparse CCD
        ccd_id = 17
        x_tr = rng.uniform(1.0, ref_tpl.ccd_nx, size=18)
        y_tr = rng.uniform(1.0, ref_tpl.ccd_ny, size=18)
        tpl_tr = eval_static_optical_template(ref_tpl, ccd_id, x_tr, y_tr)
        T_tr = 0.16 + tpl_tr[:, 0] + rng.normal(0.0, 0.005, size=18)
        e1_tr = 0.02 + tpl_tr[:, 1] + rng.normal(0.0, 0.006, size=18)
        e2_tr = -0.015 + tpl_tr[:, 2] + rng.normal(0.0, 0.006, size=18)
        w_tr = rng.uniform(0.5, 2.0, size=18)
        xq = rng.uniform(1.0, ref_tpl.ccd_nx, size=200)
        yq = rng.uniform(1.0, ref_tpl.ccd_ny, size=200)

        for method, kw in [
            ("static_res_deg1", dict(method="poly", degree=1, ridge=1e-2)),
            ("static_res_rbf", dict(method="rbf", rbf_length_scale_px=1200.0, rbf_noise_var=0.05)),
        ]:
            for w_tag, w_arg in [("unw", None), ("w", w_tr)]:
                f_ref = fit_static_template_residual_psf(ccd_id, x_tr, y_tr, T_tr, e1_tr, e2_tr, ref_tpl, weights=w_arg, **kw)
                p_ref = np.column_stack(predict_static_template_residual_psf(f_ref, ref_tpl, xq, yq))
                f_st = mod.fit_static_residual_psf(ccd_id, x_tr, y_tr, T_tr, e1_tr, e2_tr, st_tpl, weights=w_arg, **kw)
                p_st = np.column_stack(mod.predict_static_residual_psf(f_st, st_tpl, xq, yq))
                results[f"{method}_{fmt}_{w_tag}_max_abs_diff"] = float(np.max(np.abs(p_ref - p_st)))

    results["overall_max_abs_diff"] = float(max(results.values()))
    return results
