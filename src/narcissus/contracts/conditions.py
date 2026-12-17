"""Observing-conditions contracts for sky maps, single-exposure pixels, PSFs, and CMB lensing.

Separates physical truth PSF (`psf_true`) from fitted/assumed PSF (`psf_model`),
tracks pixel-level observing state strictly per `(exp_id, ccd_id, band)` exposure,
and encodes noise ordering, variance scaling, and injection mask bits as typed contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntFlag, StrEnum
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    import jax

from .truth import (
    CONVENTIONS_META_KEY,
    SCHEMA_VERSION,
    Spin2Convention,
    _ARROW_TO_NUMPY,
    _validate_seed_manifest,
)


class RenderMode(StrEnum):
    """Sub-pixel PSF rendering convention."""

    POSITION = "position"
    CENTRED = "centred"


class StampOrigin(StrEnum):
    """PSF postage-stamp center convention (`((n - 1) / 2, (n - 1) / 2)` only)."""

    TRUE_CENTER = "true_center"


class BackgroundMode(StrEnum):
    """Background image source for single-exposure pixel injection."""

    REAL = "real"
    SYNTHETIC = "synthetic"


class NoiseCancellation(StrEnum):
    """Paired-arm background/shot noise control mode for `images.inject`."""

    NONE = "none"
    COMMON = "common"
    INVERT = "invert"


class NoiseOrder(StrEnum):
    """Strict noise-addition order enforced by `images.inject`."""

    RENDER_POISSON_THEN_ADD_BACKGROUND = "render_poisson_then_add_background"
    RENDER_THEN_ADD_SYNTHETIC_NOISE = "render_then_add_synthetic_noise"


class InjectionMask(IntFlag):
    """Pixel-plane mask bits written by `images.inject`."""

    NONE = 0
    INJECTED = 1 << 0
    INJECTED_CORE = 1 << 1
    SATURATED = 1 << 2
    EDGE_BUFFER = 1 << 3


@dataclass(frozen=True)
class NoiseMetadata:
    """Noise ordering, variance-update, and correlation metadata for single-exposure injection."""

    background_mode: BackgroundMode
    noise_order: NoiseOrder
    noise_cancellation: NoiseCancellation = NoiseCancellation.COMMON
    update_variance_plane: bool = True
    blank_sky_var_ratio: float = 1.0
    noise_corr: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.background_mode, BackgroundMode):
            raise ValueError(
                f"background_mode must be a BackgroundMode, got {self.background_mode!r}"
            )
        if not isinstance(self.noise_order, NoiseOrder):
            raise ValueError(f"noise_order must be a NoiseOrder, got {self.noise_order!r}")
        if not isinstance(self.noise_cancellation, NoiseCancellation):
            raise ValueError(
                f"noise_cancellation must be a NoiseCancellation, got {self.noise_cancellation!r}"
            )
        if self.background_mode is BackgroundMode.REAL:
            if self.noise_order is not NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND:
                raise ValueError(
                    "Real-background injection must use "
                    "NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND."
                )
            if self.noise_cancellation is NoiseCancellation.INVERT:
                raise ValueError(
                    "NoiseCancellation.INVERT is only valid for synthetic-background injection."
                )
        if not np.isfinite(self.blank_sky_var_ratio) or self.blank_sky_var_ratio <= 0.0:
            raise ValueError(
                f"blank_sky_var_ratio must be finite and > 0, got {self.blank_sky_var_ratio!r}"
            )
        if self.noise_corr is not None:
            corr = np.asarray(self.noise_corr)
            if corr.ndim != 2:
                raise ValueError(f"noise_corr must be a 2D lag array, got shape {corr.shape}")


@dataclass(frozen=True)
class InstrumentConfig:
    """Static instrument geometry, bandpass, and detector limits."""

    name: str
    pixel_scale: float
    bands: tuple[str, ...]
    detection_bands: tuple[str, ...] = ()
    edge_buffer_px: int = 250
    saturation_adu: float = float("inf")
    gain_default: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty string, got {self.name!r}")
        if self.pixel_scale <= 0.0:
            raise ValueError(f"pixel_scale must be > 0, got {self.pixel_scale!r}")
        for field_name in ("bands", "detection_bands"):
            vals = getattr(self, field_name)
            if not isinstance(vals, tuple) or not all(isinstance(b, str) and b for b in vals):
                raise ValueError(
                    f"{field_name} must be a tuple of non-empty strings, got {vals!r}"
                )
            if len(set(vals)) != len(vals):
                raise ValueError(f"{field_name} must be unique, got {vals!r}")
        if self.edge_buffer_px < 0:
            raise ValueError(f"edge_buffer_px must be >= 0, got {self.edge_buffer_px!r}")
        if self.gain_default is not None and self.gain_default <= 0.0:
            raise ValueError(f"gain_default must be > 0, got {self.gain_default!r}")


@dataclass(frozen=True)
class PsfStamp:
    """Evaluated 2D PSF postage stamp with pixel-convolution and centering conventions."""

    image: np.ndarray
    pixel_scale: float
    includes_pixel: bool = True
    stamp_origin: StampOrigin = StampOrigin.TRUE_CENTER
    interpolant: str = "lanczos15"
    offset: tuple[float, float] = (0.0, 0.0)

    def __post_init__(self) -> None:
        img = np.asarray(self.image)
        if img.ndim != 2:
            raise ValueError(f"PsfStamp.image must be 2D, got shape {img.shape}")
        if self.pixel_scale <= 0.0:
            raise ValueError(f"pixel_scale must be > 0, got {self.pixel_scale!r}")
        if not isinstance(self.includes_pixel, bool):
            raise ValueError(f"includes_pixel must be a bool, got {self.includes_pixel!r}")
        if self.stamp_origin is not StampOrigin.TRUE_CENTER:
            raise ValueError(
                f"stamp_origin must be StampOrigin.TRUE_CENTER, got {self.stamp_origin!r}"
            )
        if not isinstance(self.interpolant, str) or not self.interpolant:
            raise ValueError(f"interpolant must be a non-empty string, got {self.interpolant!r}")

    @property
    def draw_method(self) -> Literal["no_pixel", "auto"]:
        """GalSim draw method implied by `includes_pixel`."""
        return "no_pixel" if self.includes_pixel else "auto"


@runtime_checkable
class PsfField(Protocol):
    """Callable PSF model evaluated per `(exp_id, ccd_id, band)` and sky position."""

    includes_pixel: bool
    stamp_origin: StampOrigin
    interpolant: str
    color_bounds: Mapping[str, tuple[float, float]] | None
    apodize_params: tuple[float, float] | None
    calib_flux_radius: float | None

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
    ) -> PsfStamp | Any: ...


@dataclass(frozen=True)
class ExposureMetadata:
    """Convention and CRN seed metadata embedded on every `ExposureTable` Parquet file."""

    spin2: Spin2Convention = Spin2Convention.IAU
    seed_manifest: Mapping[str, int] | None = None
    survey: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        object.__setattr__(self, "seed_manifest", _validate_seed_manifest(self.seed_manifest))
        if self.survey is not None and (not isinstance(self.survey, str) or not self.survey):
            raise ValueError(f"survey must be a non-empty string or None, got {self.survey!r}")

    def to_json(self) -> bytes:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "catalog_type": "exposures",
            "spin2": self.spin2.value,
        }
        if self.seed_manifest is not None:
            payload["seed_manifest"] = dict(self.seed_manifest)
        if self.survey is not None:
            payload["survey"] = self.survey
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    @classmethod
    def from_arrow_metadata(
        cls, raw_metadata: Mapping[bytes, bytes] | None
    ) -> ExposureMetadata:
        if not raw_metadata or CONVENTIONS_META_KEY not in raw_metadata:
            raise ValueError(
                f"Missing required Parquet convention metadata key "
                f"{CONVENTIONS_META_KEY.decode('utf-8')!r}."
            )
        try:
            payload = json.loads(raw_metadata[CONVENTIONS_META_KEY].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Invalid JSON in Parquet convention metadata.") from exc
        if not isinstance(payload, dict):
            raise ValueError("Parquet convention metadata must be a JSON object.")
        catalog_type = payload.get("catalog_type")
        if catalog_type != "exposures":
            raise ValueError(f"Expected catalog_type='exposures', got {catalog_type!r}.")
        if "spin2" not in payload:
            raise ValueError("Missing required convention metadata key 'spin2'.")
        try:
            spin2 = Spin2Convention(payload["spin2"])
        except ValueError as exc:
            raise ValueError(f"Invalid convention enum value in metadata: {exc}") from exc
        return cls(
            spin2=spin2,
            seed_manifest=payload.get("seed_manifest"),
            survey=payload.get("survey"),
        )


EXPOSURE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("exp_id", pa.int64()),
    ("ccd_id", pa.int32()),
    ("band", pa.string()),
    ("ra_min", pa.float64()),
    ("ra_max", pa.float64()),
    ("dec_min", pa.float64()),
    ("dec_max", pa.float64()),
    ("wcs_header", pa.string()),
    ("naxis1", pa.int32()),
    ("naxis2", pa.int32()),
    ("pixel_scale", pa.float32()),
    ("trim_offset_x", pa.float32()),
    ("trim_offset_y", pa.float32()),
    ("zeropoint", pa.float32()),
    ("exptime", pa.float32()),
    ("sky_bg", pa.float32()),
    ("noise_var", pa.float32()),
    ("gain", pa.float32()),
    ("blank_sky_var_ratio", pa.float32()),
    ("saturation_adu", pa.float32()),
    ("airmass", pa.float32()),
    ("zenith_pa", pa.float32()),
    ("mjd", pa.float64()),
    ("mask_flags", pa.int32()),
    ("image_path", pa.string()),
    ("weight_path", pa.string()),
    ("mask_path", pa.string()),
    ("noise_corr_path", pa.string()),
)

EXPOSURE_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("amp_gains", pa.list_(pa.float32())),
    ("gain_is_empirical", pa.bool_()),
    ("psf_fwhm", pa.float32()),
)


def exposure_arrow_schema(
    metadata: ExposureMetadata | None = None,
    *,
    optional_columns: Sequence[str] = (),
) -> pa.Schema:
    """Return the canonical Arrow schema for an `ExposureTable`."""
    meta = ExposureMetadata() if metadata is None else metadata
    opt_map = dict(EXPOSURE_OPTIONAL_FIELDS)
    unknown = [c for c in optional_columns if c not in opt_map]
    if unknown:
        raise ValueError(f"Unknown ExposureTable optional columns: {unknown}")
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in EXPOSURE_FIELDS]
    for name in optional_columns:
        fields.append(pa.field(name, opt_map[name], nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: meta.to_json()})


@dataclass(frozen=True)
class ExposureTable:
    """Single-exposure per-CCD metadata table keyed by `(exp_id, ccd_id, band)`."""

    table: pa.Table
    metadata: ExposureMetadata = field(default_factory=ExposureMetadata)

    def __post_init__(self) -> None:
        if not isinstance(self.metadata, ExposureMetadata):
            raise ValueError(f"metadata must be an ExposureMetadata, got {self.metadata!r}")
        expected = dict(EXPOSURE_FIELDS)
        optional = dict(EXPOSURE_OPTIONAL_FIELDS)
        present = {f.name: f.type for f in self.table.schema}
        missing = [name for name in expected if name not in present]
        if missing:
            raise ValueError(f"ExposureTable missing required columns: {missing}")
        for name, expected_type in {**expected, **optional}.items():
            if name in present and present[name] != expected_type:
                raise ValueError(
                    f"ExposureTable column {name!r} has type {present[name]}, "
                    f"expected {expected_type}."
                )
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json()
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    def __len__(self) -> int:
        return self.table.num_rows

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self.table.column_names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.table[name].to_numpy(zero_copy_only=False)

    @classmethod
    def from_columns(
        cls,
        columns: Mapping[str, Sequence | np.ndarray],
        *,
        metadata: ExposureMetadata | None = None,
    ) -> ExposureTable:
        """Construct an `ExposureTable` from column sequences or NumPy arrays."""
        meta = ExposureMetadata() if metadata is None else metadata
        schema = exposure_arrow_schema(meta)
        expected = {f.name: f.type for f in schema}
        optional = dict(EXPOSURE_OPTIONAL_FIELDS)
        known = {**expected, **optional}
        missing = [name for name in expected if name not in columns]
        if missing:
            raise ValueError(f"ExposureTable missing required columns: {missing}")

        arrays: dict[str, pa.Array] = {}
        n_rows: int | None = None
        for name, values in columns.items():
            if name in known and pa.types.is_list(known[name]):
                rows = list(values)
                length = len(rows)
                if n_rows is None:
                    n_rows = length
                elif length != n_rows:
                    raise ValueError(f"Column {name!r} has length {length}, expected {n_rows}.")
                arrays[name] = pa.array(rows, type=known[name])
                continue

            arr = np.asarray(values)
            if arr.ndim != 1:
                raise ValueError(f"Column {name!r} must be 1D, got shape {arr.shape}.")
            if n_rows is None:
                n_rows = arr.shape[0]
            elif arr.shape[0] != n_rows:
                raise ValueError(
                    f"Column {name!r} has length {arr.shape[0]}, expected {n_rows}."
                )
            if name in known:
                dtype = known[name]
                if name in ("ra_min", "ra_max", "dec_min", "dec_max") and arr.dtype != np.float64:
                    raise ValueError(
                        f"Bounding-box column {name!r} must be float64, got {arr.dtype}."
                    )
                if pa.types.is_string(dtype):
                    arrays[name] = pa.array([str(v) for v in values], type=dtype)
                else:
                    arrays[name] = pa.array(
                        arr.astype(_ARROW_TO_NUMPY[dtype], copy=False), type=dtype
                    )
            else:
                arrays[name] = pa.array(arr)

        ordered = (
            [f.name for f in schema]
            + [n for n in optional if n in columns]
            + [n for n in columns if n not in known]
        )
        fields = [
            pa.field(name, arrays[name].type, nullable=(name not in known))
            for name in ordered
        ]
        table = pa.Table.from_arrays(
            [arrays[n] for n in ordered], schema=pa.schema(fields, metadata=schema.metadata)
        )
        return cls(table=table, metadata=meta)

    def query(
        self,
        ra: float | np.ndarray,
        dec: float | np.ndarray,
        *,
        band: str | None = None,
    ) -> ExposureTable:
        """Return exposures whose sky bounding box overlaps any `(ra, dec)` position."""
        ra_arr = np.atleast_1d(np.asarray(ra, dtype=np.float64))
        dec_arr = np.atleast_1d(np.asarray(dec, dtype=np.float64))
        ra_min = self["ra_min"][:, None]
        ra_max = self["ra_max"][:, None]
        dec_min = self["dec_min"][:, None]
        dec_max = self["dec_max"][:, None]

        # Handle boxes that cross the RA = 0 / 360 boundary (ra_min > ra_max).
        ra_ok = np.where(
            ra_min <= ra_max,
            (ra_arr[None, :] >= ra_min) & (ra_arr[None, :] <= ra_max),
            (ra_arr[None, :] >= ra_min) | (ra_arr[None, :] <= ra_max),
        )
        dec_ok = (dec_arr[None, :] >= dec_min) & (dec_arr[None, :] <= dec_max)
        hit = np.any(ra_ok & dec_ok, axis=1)
        if band is not None:
            hit = hit & (self["band"] == band)
        return ExposureTable(table=self.table.filter(pa.array(hit)), metadata=self.metadata)

    def write_parquet(self, path: str | Path) -> None:
        """Write the exposure table to Parquet with convention metadata embedded."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(cls, path: str | Path) -> ExposureTable:
        """Read and validate an `ExposureTable` from Parquet, refusing missing metadata."""
        table = pq.read_table(Path(path))
        metadata = ExposureMetadata.from_arrow_metadata(table.schema.metadata)
        return cls(table=table, metadata=metadata)


CANONICAL_SKY_FIELDS: tuple[str, ...] = (
    "footprint_mask",
    "sel_p",
    "weight_sum",
    "sum_w2",
    "sigma_shape_pix",
    "ebv_dust",
    "star_density",
    "sky_bg",
)


@runtime_checkable
class SkyConditions(Protocol):
    """Coarse sky-map conditions (HEALPix or HealSparse) for catalogue-level tools."""

    spin2: Spin2Convention
    footprint_mask: Any

    def query(
        self,
        ra: np.ndarray | jax.Array,
        dec: np.ndarray | jax.Array,
        fields: Sequence[str],
    ) -> dict[str, np.ndarray | jax.Array]: ...


_FULL_SKY_DEG2 = 4.0 * math.pi * (180.0 / math.pi) ** 2


@dataclass(frozen=True)
class HealpixSkyConditions:
    """Full-sky HEALPix container implementing `SkyConditions`.

    Stores full-sky HEALPix maps (`npix = 12 * nside**2`) in RING (default) or
    NEST ordering, queried at sky coordinates `(ra, dec)` in degrees via
    `ducc0.healpix`.

    Attributes
    ----------
    nside
        HEALPix resolution parameter (power of two).
    footprint_mask
        1D HEALPix mask of length `12 * nside**2`; positive values lie inside
        the footprint.
    maps
        Mapping from field name to 1D HEALPix array of length `12 * nside**2`.
    spin2
        Spin-2 sign convention of any ellipticity or shear maps stored.
    nest
        If ``True``, maps use NEST ordering; otherwise RING (default).
    """

    nside: int
    footprint_mask: np.ndarray | jax.Array
    maps: Mapping[str, np.ndarray | jax.Array]
    spin2: Spin2Convention = Spin2Convention.IAU
    nest: bool = False

    def __post_init__(self) -> None:
        nside = int(self.nside)
        if nside <= 0 or (nside & (nside - 1)) != 0:
            raise ValueError(f"nside must be a positive power of two, got {self.nside!r}")
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        object.__setattr__(self, "nside", nside)
        object.__setattr__(self, "nest", bool(self.nest))
        npix = 12 * nside * nside
        if self.footprint_mask.shape != (npix,):
            raise ValueError(
                f"footprint_mask shape {self.footprint_mask.shape} != expected ({npix},)"
            )
        frozen_maps = dict(self.maps)
        for name, arr in frozen_maps.items():
            if arr.shape != (npix,):
                raise ValueError(f"Map {name!r} shape {arr.shape} != expected ({npix},)")
        object.__setattr__(self, "maps", frozen_maps)

    @property
    def npix(self) -> int:
        """Total number of full-sky HEALPix pixels (`12 * nside**2`)."""
        return 12 * self.nside * self.nside

    @property
    def pixel_area_deg2(self) -> float:
        """Solid angle of one pixel in square degrees."""
        return _FULL_SKY_DEG2 / self.npix

    @property
    def footprint_pixels(self) -> np.ndarray:
        """Sorted indices of pixels with `footprint_mask > 0`."""
        return np.flatnonzero(np.asarray(self.footprint_mask) > 0)

    @property
    def area_deg2(self) -> float:
        """Footprint area in square degrees (count of `footprint_mask > 0` pixels)."""
        return float(np.count_nonzero(np.asarray(self.footprint_mask) > 0)) * self.pixel_area_deg2

    @property
    def available_fields(self) -> tuple[str, ...]:
        """Field names accepted by `query`."""
        return ("footprint_mask", *sorted(k for k in self.maps if k != "footprint_mask"))

    def query(
        self,
        ra: np.ndarray | jax.Array | float,
        dec: np.ndarray | jax.Array | float,
        fields: Sequence[str],
    ) -> dict[str, np.ndarray | jax.Array]:
        """Evaluate requested sky-condition fields at `(ra, dec)` in degrees.

        Parameters
        ----------
        ra, dec
            ICRS coordinates in degrees, scalar or broadcastable arrays.
        fields
            Names from `available_fields` (including ``"footprint_mask"``).

        Returns
        -------
        dict[str, np.ndarray | jax.Array]
            Values sampled at the containing HEALPix pixel, matching the
            broadcast shape of ``(ra, dec)`` and preserving each stored map's
            array type (NumPy or JAX).
        """
        import ducc0

        ra_b, dec_b = np.broadcast_arrays(
            np.asarray(ra, dtype=np.float64), np.asarray(dec, dtype=np.float64)
        )
        shape = ra_b.shape
        if ra_b.size == 0:
            pix = np.empty(shape, dtype=np.int64)
        else:
            theta = np.clip(np.radians(90.0 - dec_b.ravel()), 0.0, math.pi)
            phi = np.radians(np.mod(ra_b.ravel(), 360.0))
            scheme = "NEST" if self.nest else "RING"
            pix = (
                ducc0.healpix.Healpix_Base(self.nside, scheme)
                .ang2pix(np.column_stack([theta, phi]))
                .reshape(shape)
            )
        out: dict[str, np.ndarray | jax.Array] = {}
        for name in fields:
            if name == "footprint_mask":
                out[name] = self.footprint_mask[pix]
            elif name in self.maps:
                out[name] = self.maps[name][pix]
            else:
                raise KeyError(
                    f"Unknown sky condition {name!r}; available: {self.available_fields}"
                )
        return out

    @classmethod
    def from_sparse(
        cls,
        nside: int,
        pixels: np.ndarray,
        maps: Mapping[str, np.ndarray],
        *,
        footprint_values: np.ndarray | None = None,
        fill_value: float = 0.0,
        spin2: Spin2Convention = Spin2Convention.IAU,
        nest: bool = False,
        dtype: np.dtype | type = np.float32,
    ) -> HealpixSkyConditions:
        """Build a full-sky `HealpixSkyConditions` by scattering sparse pixel values.

        Parameters
        ----------
        nside
            HEALPix resolution parameter (power of two).
        pixels
            1D integer pixel indices in `[0, 12 * nside**2)`.
        maps
            Mapping from field name to 1D array aligned with `pixels`. Non-finite
            entries are left at `fill_value`.
        footprint_values
            Optional 1D array of mask weights at `pixels`; defaults to `1.0`.
        fill_value
            Background value written outside `pixels` and at non-finite entries.
        spin2
            Spin-2 sign convention of stored maps.
        nest
            Whether `pixels` are NEST-ordered (default RING).
        dtype
            Floating-point dtype for the dense full-sky arrays.
        """
        nside_int = int(nside)
        if nside_int <= 0 or (nside_int & (nside_int - 1)) != 0:
            raise ValueError(f"nside must be a positive power of two, got {nside!r}")
        npix = 12 * nside_int * nside_int
        pix = np.asarray(pixels, dtype=np.int64)
        if pix.ndim != 1:
            raise ValueError(f"pixels must be 1D, got shape {pix.shape}")
        if pix.size > 0 and (int(pix.min()) < 0 or int(pix.max()) >= npix):
            raise ValueError(f"pixels out of range [0, {npix})")

        footprint = np.zeros(npix, dtype=dtype)
        if footprint_values is None:
            footprint[pix] = 1.0
        else:
            fv = np.asarray(footprint_values, dtype=dtype)
            if fv.shape != pix.shape:
                raise ValueError(
                    f"footprint_values shape {fv.shape} != pixels shape {pix.shape}"
                )
            ok_fp = np.isfinite(fv)
            footprint[pix[ok_fp]] = fv[ok_fp]

        dense: dict[str, np.ndarray] = {}
        for name, vals in maps.items():
            v = np.asarray(vals)
            if v.shape != pix.shape:
                raise ValueError(f"Map {name!r} shape {v.shape} != pixels shape {pix.shape}")
            arr = np.full(npix, fill_value, dtype=dtype)
            ok = np.isfinite(v)
            arr[pix[ok]] = v[ok].astype(dtype, copy=False)
            dense[name] = arr

        return cls(
            nside=nside_int,
            footprint_mask=footprint,
            maps=dense,
            spin2=spin2,
            nest=nest,
        )


@dataclass(frozen=True)
class CmbLensingConditions:
    """CMB lensing observation model inputs matching `narcissus.fields.cmb.observe_cmb`."""

    footprint_mask: np.ndarray | jax.Array | None = None
    noise_mask: np.ndarray | jax.Array | None = None
    response_ell: np.ndarray | jax.Array | None = None
    filter_ell: np.ndarray | jax.Array | None = None
    noise_cl: np.ndarray | jax.Array | None = None
    kappa_in_alm: np.ndarray | jax.Array | None = None
    nside: int | None = None
    lmax: int | None = None

    def observe_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments accepted directly by `narcissus.fields.cmb.observe_cmb`."""
        return {
            "nside": self.nside,
            "lmax": self.lmax,
            "response_ell": self.response_ell,
            "filter_ell": self.filter_ell,
            "mask": self.footprint_mask,
            "noise_cl": self.noise_cl,
            "noise_mask": self.noise_mask,
        }


@runtime_checkable
class SurveyConditions(Protocol):
    """Observing state shared by catalogue-level, pixel-level, and CMB-lensing tools."""

    spin2: Spin2Convention
    instrument: InstrumentConfig | None
    sky: SkyConditions | None
    exposures: ExposureTable | None
    psf_true: PsfField | None
    psf_model: PsfField | None
    cmb_lensing: CmbLensingConditions | None

    def query_sky(
        self,
        ra: np.ndarray | jax.Array,
        dec: np.ndarray | jax.Array,
        fields: Sequence[str],
    ) -> dict[str, np.ndarray | jax.Array]: ...

    def query_exposures(
        self,
        ra: np.ndarray,
        dec: np.ndarray,
        *,
        band: str | None = None,
    ) -> ExposureTable: ...
