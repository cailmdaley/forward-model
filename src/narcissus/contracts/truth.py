"""Truth, measured, and matched catalogue contracts with strict convention metadata.

Catalogues are Arrow/Parquet columnar tables on disk and in memory, with a thin
`.to_jax(columns)` projection for differentiable catalogue tools. Parquet readers
refuse files whose convention metadata is missing, malformed, or uses unrecognized
enum values.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag, StrEnum
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

if TYPE_CHECKING:
    import jax

CONVENTIONS_META_KEY = b"narcissus.conventions"
SCHEMA_VERSION = 1


class Spin2Convention(StrEnum):
    """Sign convention for spin-2 shear and ellipticity components.

    `"HEALPix"` matches `ducc0.sht`, `healpy`, GLASS, and Euclid `dr1_cmbx`.
    `"IAU"` flips the second component (`e2 = -gamma2_HEALPix`), matching
    GalSim sky tangent `(West, North)`, ShapePipe, `metadetect`, and TreeCorr.
    """

    IAU = "IAU"
    HEALPIX = "HEALPix"


class EllipticityType(StrEnum):
    """Definition of complex ellipticity magnitude."""

    SHEAR = "shear"
    DISTORTION = "distortion"


class Reddening(StrEnum):
    """Whether broadband fluxes include Milky Way dust extinction."""

    INTRINSIC = "intrinsic"
    EXTINCTED = "extincted"


class ObjectType(IntEnum):
    """Discrete astronomical source class stored as `uint8`."""

    GALAXY = 0
    STAR = 1
    QUASAR = 2


class MorphType(IntEnum):
    """Surface-brightness profile class stored as `uint8`."""

    POINT = 0
    SERSIC = 1
    BDF = 2
    CORE_ENV = 3
    RADIAL_TWIST = 4
    STAMP = 5


class MdetStep(StrEnum):
    """Metadetect shear step label."""

    NOSHEAR = "noshear"
    STEP_1P = "1p"
    STEP_1M = "1m"
    STEP_2P = "2p"
    STEP_2M = "2m"


class InjectionFlag(IntFlag):
    """Per-object `uint32` bitmask recording non-crashing injection outcomes."""

    NONE = 0
    FFT_SIZE_ERROR = 1 << 0
    WCS_FOLD_ERROR = 1 << 1
    OUT_OF_BOUNDS = 1 << 2
    EDGE_BUFFER = 1 << 3
    SATURATED = 1 << 4
    MASKED = 1 << 5
    ZERO_FLUX = 1 << 6
    RENDER_ERROR = 1 << 7


class BlendFlag(IntFlag):
    """FoF blend-group `uint8` bitmask produced by `measure.match`."""

    ISOLATED = 0
    BLENDED_INPUT = 1 << 0
    BLENDED_DETECTION = 1 << 1
    SHREDDED = 1 << 2
    MERGED = 1 << 3


class BaselineMatchFlag(IntEnum):
    """Balrog 1.5\" real-neighbor antecedent flag stored as `uint8`."""

    NO_REAL_NEIGHBOR = 0
    INJECTED_DOMINATES = 1
    REAL_DOMINATES = 2
    REAL_NAN_APERTURE = 3


def _validate_seed_manifest(
    seed_manifest: Mapping[str, int] | None,
) -> dict[str, int] | None:
    if seed_manifest is None:
        return None
    if not isinstance(seed_manifest, Mapping):
        raise ValueError(
            f"seed_manifest must be a mapping of str -> int, got {type(seed_manifest).__name__}"
        )
    normalized: dict[str, int] = {}
    for k, v in seed_manifest.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"seed_manifest keys must be non-empty strings, got {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise ValueError(f"seed_manifest[{k!r}] must be an integer, got {v!r}")
        normalized[k] = int(v)
    return normalized


@dataclass(frozen=True)
class CatalogMetadata:
    """Convention and provenance metadata embedded on every catalogue Parquet file."""

    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    reddening: Reddening
    bands: tuple[str, ...] = ()
    detection_bands: tuple[str, ...] = ()
    adapter_version: str | None = None
    seed_manifest: Mapping[str, int] | None = None
    cosmology: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        if not isinstance(self.ellipticity_type, EllipticityType):
            raise ValueError(
                f"ellipticity_type must be an EllipticityType, got {self.ellipticity_type!r}"
            )
        if not isinstance(self.reddening, Reddening):
            raise ValueError(f"reddening must be a Reddening, got {self.reddening!r}")
        for field_name in ("bands", "detection_bands"):
            vals = getattr(self, field_name)
            if not isinstance(vals, tuple) or not all(isinstance(b, str) and b for b in vals):
                raise ValueError(
                    f"{field_name} must be a tuple of non-empty strings, got {vals!r}"
                )
            if len(set(vals)) != len(vals):
                raise ValueError(f"{field_name} must be unique, got {vals!r}")
        if self.adapter_version is not None and (
            not isinstance(self.adapter_version, str) or not self.adapter_version
        ):
            raise ValueError(
                f"adapter_version must be a non-empty string or None, got {self.adapter_version!r}"
            )
        normalized_seeds = _validate_seed_manifest(self.seed_manifest)
        object.__setattr__(self, "seed_manifest", normalized_seeds)
        if self.cosmology is not None:
            if not isinstance(self.cosmology, Mapping):
                raise ValueError(
                    f"cosmology must be a mapping or None, got {type(self.cosmology).__name__}"
                )
            object.__setattr__(self, "cosmology", dict(self.cosmology))

    def to_json(self, catalog_type: str) -> bytes:
        payload: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "catalog_type": catalog_type,
            "spin2": self.spin2.value,
            "ellipticity_type": self.ellipticity_type.value,
            "reddening": self.reddening.value,
            "bands": list(self.bands),
        }
        if self.detection_bands:
            payload["detection_bands"] = list(self.detection_bands)
        if self.adapter_version is not None:
            payload["adapter_version"] = self.adapter_version
        if self.seed_manifest is not None:
            payload["seed_manifest"] = dict(self.seed_manifest)
        if self.cosmology is not None:
            payload["cosmology"] = dict(self.cosmology)
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    @classmethod
    def from_arrow_metadata(
        cls, raw_metadata: Mapping[bytes, bytes] | None, *, expected_type: str
    ) -> CatalogMetadata:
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
        if catalog_type != expected_type:
            raise ValueError(
                f"Expected catalog_type={expected_type!r}, got {catalog_type!r}."
            )

        required_keys = ("spin2", "ellipticity_type", "reddening", "bands")
        missing = [k for k in required_keys if k not in payload]
        if missing:
            raise ValueError(f"Missing required convention metadata keys: {missing}")

        try:
            spin2 = Spin2Convention(payload["spin2"])
            ellipticity_type = EllipticityType(payload["ellipticity_type"])
            reddening = Reddening(payload["reddening"])
        except ValueError as exc:
            raise ValueError(f"Invalid convention enum value in metadata: {exc}") from exc

        bands = payload["bands"]
        if not isinstance(bands, list):
            raise ValueError(f"Convention metadata 'bands' must be a list, got {type(bands)}")
        det_bands = payload.get("detection_bands", [])
        if not isinstance(det_bands, list):
            raise ValueError(
                f"Convention metadata 'detection_bands' must be a list, got {type(det_bands)}"
            )
        return cls(
            spin2=spin2,
            ellipticity_type=ellipticity_type,
            reddening=reddening,
            bands=tuple(bands),
            detection_bands=tuple(det_bands),
            adapter_version=payload.get("adapter_version"),
            seed_manifest=payload.get("seed_manifest"),
            cosmology=payload.get("cosmology"),
        )


TRUTH_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("object_id", pa.int64()),
    ("object_type", pa.uint8()),
    ("ra", pa.float64()),
    ("dec", pa.float64()),
    ("z_true", pa.float32()),
    ("e1_int", pa.float32()),
    ("e2_int", pa.float32()),
    ("gamma1", pa.float32()),
    ("gamma2", pa.float32()),
    ("kappa", pa.float32()),
    ("weight", pa.float32()),
    ("sed_id", pa.int32()),
    ("morph_type", pa.uint8()),
    ("hlr", pa.float32()),
    ("sersic_n", pa.float32()),
    ("bulge_frac", pa.float32()),
    ("bulge_hlr", pa.float32()),
    ("tomo_bin", pa.int16()),
    ("inj_tier", pa.uint8()),
    ("inj_weight", pa.float32()),
    ("pair_id", pa.int64()),
    ("rot_angle", pa.float32()),
)

TRUTH_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("prelensed_ra", pa.float64()),
    ("prelensed_dec", pa.float64()),
    ("shear_slice", pa.int16()),
    ("parent_id", pa.int64()),
)

MEASURED_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("meas_id", pa.int64()),
    ("ra", pa.float64()),
    ("dec", pa.float64()),
    ("e1", pa.float32()),
    ("e2", pa.float32()),
    ("weight", pa.float32()),
    ("hlr_obs", pa.float32()),
    ("snr", pa.float32()),
    ("flags", pa.int32()),
)

MEASURED_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("ra_noshear", pa.float64()),
    ("dec_noshear", pa.float64()),
    ("mdet_step", pa.string()),
    ("mfrac", pa.float32()),
    ("e_err", pa.float32()),
    ("T", pa.float32()),
    ("r11", pa.float32()),
    ("r22", pa.float32()),
    ("psf_e1", pa.float32()),
    ("psf_e2", pa.float32()),
    ("psf_T", pa.float32()),
)

MATCHED_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("object_id", pa.int64()),
    ("meas_id", pa.int64()),
    ("detected", pa.bool_()),
    ("injected", pa.bool_()),
    ("injection_flag", pa.uint32()),
    ("match_sep", pa.float32()),
    ("is_good_match", pa.bool_()),
    ("is_nearest_neighbor", pa.bool_()),
    ("is_unique_truth_entry", pa.bool_()),
    ("group_id", pa.int64()),
    ("n_input_group", pa.int32()),
    ("n_detec_group", pa.int32()),
    ("blend_flag", pa.uint8()),
)

MATCHED_OPTIONAL_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("has_real_within_1p5", pa.bool_()),
    ("match_flag_1p5", pa.uint8()),
)

_FLOAT64_COORD_COLS = frozenset(
    {"ra", "dec", "prelensed_ra", "prelensed_dec", "ra_noshear", "dec_noshear"}
)

_ARROW_TO_NUMPY: dict[pa.DataType, np.dtype] = {
    pa.bool_(): np.dtype(np.bool_),
    pa.int16(): np.dtype(np.int16),
    pa.int32(): np.dtype(np.int32),
    pa.int64(): np.dtype(np.int64),
    pa.uint8(): np.dtype(np.uint8),
    pa.uint32(): np.dtype(np.uint32),
    pa.float32(): np.dtype(np.float32),
    pa.float64(): np.dtype(np.float64),
}


def truth_arrow_schema(
    metadata: CatalogMetadata,
    *,
    optional_columns: Sequence[str] = (),
) -> pa.Schema:
    """Build the canonical Arrow schema for a `TruthCatalog`."""
    opt_map = dict(TRUTH_OPTIONAL_FIELDS)
    unknown = [c for c in optional_columns if c not in opt_map]
    if unknown:
        raise ValueError(f"Unknown TruthCatalog optional columns: {unknown}")
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in TRUTH_BASE_FIELDS]
    for band in metadata.bands:
        fields.append(pa.field(f"flux_{band}", pa.float32(), nullable=False))
    for name in optional_columns:
        fields.append(pa.field(name, opt_map[name], nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: metadata.to_json("truth")})


def measured_arrow_schema(
    metadata: CatalogMetadata,
    *,
    optional_columns: Sequence[str] = (),
) -> pa.Schema:
    """Build the Arrow schema for a `MeasuredCatalog`."""
    opt_map = dict(MEASURED_OPTIONAL_FIELDS)
    unknown = [c for c in optional_columns if c not in opt_map]
    if unknown:
        raise ValueError(f"Unknown MeasuredCatalog optional columns: {unknown}")
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in MEASURED_BASE_FIELDS]
    for band in metadata.bands:
        fields.append(pa.field(f"flux_{band}", pa.float32(), nullable=False))
        fields.append(pa.field(f"flux_err_{band}", pa.float32(), nullable=False))
    for name in optional_columns:
        fields.append(pa.field(name, opt_map[name], nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: metadata.to_json("measured")})


def matched_arrow_schema(
    metadata: CatalogMetadata,
    *,
    optional_columns: Sequence[str] = (),
) -> pa.Schema:
    """Build the Arrow schema for a DC2-style outer-joined `MatchedTable`."""
    opt_map = dict(MATCHED_OPTIONAL_FIELDS)
    unknown = [c for c in optional_columns if c not in opt_map]
    if unknown:
        raise ValueError(f"Unknown MatchedTable optional columns: {unknown}")
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in MATCHED_BASE_FIELDS]
    for name in optional_columns:
        fields.append(pa.field(name, opt_map[name], nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: metadata.to_json("matched")})


def _validate_columns(
    table: pa.Table,
    required_fields: Mapping[str, pa.DataType],
    optional_fields: Mapping[str, pa.DataType],
    *,
    allow_extra: bool,
    partial: bool,
    paired_columns: Sequence[tuple[str, str]] = (),
) -> None:
    present = {f.name: f.type for f in table.schema}
    known = {**required_fields, **optional_fields}
    if not partial:
        missing = [name for name in required_fields if name not in present]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        for left, right in paired_columns:
            if (left in present) != (right in present):
                raise ValueError(f"Columns ({left!r}, {right!r}) must be present together.")
    if not allow_extra:
        extra = [name for name in present if name not in known]
        if extra:
            raise ValueError(f"Unexpected columns in strict schema: {extra}")
    for name, actual_type in present.items():
        if name in known and actual_type != known[name]:
            raise ValueError(
                f"Column {name!r} has Arrow type {actual_type}, expected {known[name]}."
            )


def _table_from_arrays(
    columns: Mapping[str, Sequence | np.ndarray],
    schema: pa.Schema,
    optional_fields: Mapping[str, pa.DataType],
    *,
    allow_extra: bool,
) -> pa.Table:
    required = {f.name: f.type for f in schema}
    known = {**required, **optional_fields}
    missing = [name for name in required if name not in columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not allow_extra:
        extra = [name for name in columns if name not in known]
        if extra:
            raise ValueError(f"Unexpected columns: {extra}")

    arrays: dict[str, pa.Array] = {}
    n_rows: int | None = None
    for name, values in columns.items():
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
            if name in _FLOAT64_COORD_COLS and arr.dtype != np.float64:
                raise ValueError(
                    f"Coordinate column {name!r} must be float64, got {arr.dtype}."
                )
            if pa.types.is_string(dtype):
                arrays[name] = pa.array([str(v) for v in values], type=dtype)
            else:
                arrays[name] = pa.array(
                    arr.astype(_ARROW_TO_NUMPY[dtype], copy=False), type=dtype
                )
        else:
            arrays[name] = pa.array(arr)

    ordered_names = (
        [f.name for f in schema]
        + [name for name in optional_fields if name in columns and name not in required]
        + [name for name in columns if name not in known]
    )
    fields = [
        pa.field(name, arrays[name].type, nullable=(name not in known))
        for name in ordered_names
    ]
    full_schema = pa.schema(fields, metadata=schema.metadata)
    return pa.Table.from_arrays([arrays[name] for name in ordered_names], schema=full_schema)


def _gnomonic_project_west_north(
    ra_deg: np.ndarray, dec_deg: np.ndarray, ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Project ICRS `(ra, dec)` into right-handed sky-tangent `(u_west, v_north)` radians."""
    ra = np.deg2rad(ra_deg)
    dec = np.deg2rad(dec_deg)
    ra0 = np.deg2rad(ra0_deg)
    dec0 = np.deg2rad(dec0_deg)

    dra = ra - ra0
    sin_dec, cos_dec = np.sin(dec), np.cos(dec)
    sin_dec0, cos_dec0 = np.sin(dec0), np.cos(dec0)
    cos_dra, sin_dra = np.cos(dra), np.sin(dra)

    cos_c = sin_dec0 * sin_dec + cos_dec0 * cos_dec * cos_dra
    if np.any(cos_c <= 0.0):
        raise ValueError("Cannot gnomonically project positions >= 90 deg from tangent_center.")
    # u increases West (-RA) and v increases North (+Dec), matching GalSim CelestialCoord.project.
    u_west = -(cos_dec * sin_dra) / cos_c
    v_north = (cos_dec0 * sin_dec - sin_dec0 * cos_dec * cos_dra) / cos_c
    return u_west, v_north


def _gnomonic_deproject_west_north(
    u_west: np.ndarray, v_north: np.ndarray, ra0_deg: float, dec0_deg: float
) -> tuple[np.ndarray, np.ndarray]:
    """Deproject sky-tangent `(u_west, v_north)` radians back to ICRS `(ra, dec)` degrees."""
    ra0 = np.deg2rad(ra0_deg)
    dec0 = np.deg2rad(dec0_deg)
    sin_dec0, cos_dec0 = np.sin(dec0), np.cos(dec0)

    rho = np.hypot(u_west, v_north)
    c = np.arctan(rho)
    sin_c, cos_c = np.sin(c), np.cos(c)

    sinc_rho = np.where(rho > 0.0, sin_c / np.where(rho > 0.0, rho, 1.0), 1.0)
    sin_dec = np.clip(cos_c * sin_dec0 + v_north * sinc_rho * cos_dec0, -1.0, 1.0)
    dec = np.arcsin(sin_dec)
    # Since u_west = -u_east, delta_ra uses -u_west.
    dra = np.arctan2(-u_west * sinc_rho, cos_dec0 * cos_c - v_north * sinc_rho * sin_dec0)
    ra = np.mod(np.rad2deg(ra0 + dra), 360.0)
    return ra.astype(np.float64), np.rad2deg(dec).astype(np.float64)


class _ColumnarCatalog:
    """Shared Arrow/NumPy columnar backing and `.to_jax()` projection."""

    table: pa.Table
    metadata: CatalogMetadata

    def __len__(self) -> int:
        return self.table.num_rows

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self.table.column_names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.table[name].to_numpy(zero_copy_only=False)

    def flux_matrix(self) -> np.ndarray:
        """Return per-band AB fluxes in nanomaggies as an `(N, B)` `float32` array."""
        if not self.metadata.bands:
            return np.empty((len(self), 0), dtype=np.float32)
        return np.column_stack([self[f"flux_{b}"] for b in self.metadata.bands]).astype(
            np.float32, copy=False
        )

    def to_jax(self, columns: Sequence[str] | None = None) -> dict[str, jax.Array]:
        """Project selected numeric columns to a dict of JAX arrays for differentiable tools."""
        import jax.numpy as jnp

        cols = self.column_names if columns is None else tuple(columns)
        return {name: jnp.asarray(self[name]) for name in cols}


@dataclass(frozen=True)
class TruthCatalog(_ColumnarCatalog):
    """Discrete astronomical sources (galaxies, stars, quasars) entering the observing layer.

    Photometry (`flux_<band>`) and circularized half-light radii (`hlr`, `bulge_hlr`)
    are pre-magnification quantities, matching pre-shear `e1_int` and `e2_int`;
    `images.rendering` applies both shear and magnification from `(gamma1, gamma2, kappa)`.
    """

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        schema = truth_arrow_schema(self.metadata)
        required = {f.name: f.type for f in schema}
        optional = dict(TRUTH_OPTIONAL_FIELDS)
        _validate_columns(
            self.table,
            required,
            optional,
            allow_extra=False,
            partial=False,
            paired_columns=(("prelensed_ra", "prelensed_dec"),),
        )
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json("truth")
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    @classmethod
    def from_arrays(
        cls,
        columns: Mapping[str, Sequence | np.ndarray],
        metadata: CatalogMetadata,
    ) -> TruthCatalog:
        """Construct a `TruthCatalog` from 1D NumPy arrays and convention metadata."""
        schema = truth_arrow_schema(metadata)
        table = _table_from_arrays(
            columns, schema, dict(TRUTH_OPTIONAL_FIELDS), allow_extra=False
        )
        return cls(table=table, metadata=metadata)

    def magnification(self) -> np.ndarray:
        """Return lensing magnification `mu = [(1 - kappa)^2 - |gamma|^2]^{-1}` per row."""
        k = self["kappa"].astype(np.float64)
        g1 = self["gamma1"].astype(np.float64)
        g2 = self["gamma2"].astype(np.float64)
        return (1.0 / ((1.0 - k) ** 2 - g1 * g1 - g2 * g2)).astype(np.float32)

    def _with_column(self, table: pa.Table, name: str, array: pa.Array) -> pa.Table:
        idx = table.schema.get_field_index(name)
        if idx >= 0:
            return table.set_column(idx, name, array)
        return table.append_column(pa.field(name, array.type, nullable=False), array)

    def with_added_shear(
        self,
        dg1: float,
        dg2: float,
        *,
        shear_positions: bool = False,
        tangent_center: tuple[float, float] | None = None,
        mask: np.ndarray | None = None,
    ) -> TruthCatalog:
        """Return a copy with `(dg1, dg2)` added to extragalactic `(gamma1, gamma2)`.

        Stars (`object_type == ObjectType.STAR`) are never sheared. When `mask` is
        provided, only extragalactic rows where `mask` is true are sheared (and
        position-sheared when `shear_positions=True`). When `shear_positions=True`,
        selected `(ra, dec)` are gnomonically sheared around
        `tangent_center=(ra0_deg, dec0_deg)` using the area-preserving GalSim shear
        matrix in `(West, North)` tangent coordinates (respecting `metadata.spin2`),
        and the pre-lensing coordinates are preserved in `prelensed_ra` and
        `prelensed_dec`.
        """
        selected = self["object_type"] != int(ObjectType.STAR)
        if mask is not None:
            selected = selected & np.asarray(mask, dtype=np.bool_)
        g1 = self["gamma1"].copy()
        g2 = self["gamma2"].copy()
        g1[selected] = g1[selected] + np.float32(dg1)
        g2[selected] = g2[selected] + np.float32(dg2)

        updated = self._with_column(self.table, "gamma1", pa.array(g1, type=pa.float32()))
        updated = self._with_column(updated, "gamma2", pa.array(g2, type=pa.float32()))

        if shear_positions:
            if tangent_center is None:
                raise ValueError(
                    "tangent_center=(ra0_deg, dec0_deg) is required when shear_positions=True."
                )
            ra0, dec0 = float(tangent_center[0]), float(tangent_center[1])
            g_sq = float(dg1) ** 2 + float(dg2) ** 2
            if g_sq >= 1.0:
                raise ValueError(f"Added shear magnitude must be < 1, got |dg|^2={g_sq}")

            ra_cur = self["ra"]
            dec_cur = self["dec"]
            pre_ra = self["prelensed_ra"] if "prelensed_ra" in self.column_names else ra_cur
            pre_dec = self["prelensed_dec"] if "prelensed_dec" in self.column_names else dec_cur

            ra_new = ra_cur.copy()
            dec_new = dec_cur.copy()
            if np.any(selected):
                u, v = _gnomonic_project_west_north(ra_cur[selected], dec_cur[selected], ra0, dec0)
                # Convert (dg1, dg2) into IAU / GalSim (West, North) tangent convention.
                g1_iau = float(dg1)
                g2_iau = float(dg2) if self.metadata.spin2 is Spin2Convention.IAU else -float(dg2)
                inv_norm = 1.0 / np.sqrt(1.0 - g_sq)
                u_s = inv_norm * ((1.0 + g1_iau) * u + g2_iau * v)
                v_s = inv_norm * (g2_iau * u + (1.0 - g1_iau) * v)
                ra_s, dec_s = _gnomonic_deproject_west_north(u_s, v_s, ra0, dec0)
                ra_new[selected] = ra_s
                dec_new[selected] = dec_s

            updated = self._with_column(updated, "ra", pa.array(ra_new, type=pa.float64()))
            updated = self._with_column(updated, "dec", pa.array(dec_new, type=pa.float64()))
            updated = self._with_column(
                updated, "prelensed_ra", pa.array(pre_ra, type=pa.float64())
            )
            updated = self._with_column(
                updated, "prelensed_dec", pa.array(pre_dec, type=pa.float64())
            )

        return TruthCatalog(table=updated, metadata=self.metadata)

    def with_magnification(
        self,
        dkappa: float,
        *,
        magnify_positions: bool = False,
        tangent_center: tuple[float, float] | None = None,
    ) -> TruthCatalog:
        """Return a paired magnification arm with `dkappa` added to extragalactic `kappa`.

        Stars (`object_type == ObjectType.STAR`) are left untouched. Fluxes and
        half-light radii remain pre-magnification so `images.rendering` applies
        `mu = [(1 - kappa)^2 - |gamma|^2]^{-1}` exactly once without double-counting.
        When `magnify_positions=True`, extragalactic positions dilate radially around
        `tangent_center` by `1 / (1 - dkappa)` and pre-lensing coordinates are saved in
        `prelensed_ra` and `prelensed_dec`.
        """
        if float(dkappa) >= 1.0:
            raise ValueError(f"dkappa must be < 1, got {dkappa}")
        extragal = self["object_type"] != int(ObjectType.STAR)
        kappa = self["kappa"].copy()
        kappa[extragal] = kappa[extragal] + np.float32(dkappa)
        updated = self._with_column(self.table, "kappa", pa.array(kappa, type=pa.float32()))

        if magnify_positions:
            if tangent_center is None:
                raise ValueError(
                    "tangent_center=(ra0_deg, dec0_deg) is required when magnify_positions=True."
                )
            ra0, dec0 = float(tangent_center[0]), float(tangent_center[1])
            ra_cur = self["ra"]
            dec_cur = self["dec"]
            pre_ra = self["prelensed_ra"] if "prelensed_ra" in self.column_names else ra_cur
            pre_dec = self["prelensed_dec"] if "prelensed_dec" in self.column_names else dec_cur

            ra_new = ra_cur.copy()
            dec_new = dec_cur.copy()
            if np.any(extragal):
                scale = 1.0 / (1.0 - float(dkappa))
                u, v = _gnomonic_project_west_north(ra_cur[extragal], dec_cur[extragal], ra0, dec0)
                ra_m, dec_m = _gnomonic_deproject_west_north(scale * u, scale * v, ra0, dec0)
                ra_new[extragal] = ra_m
                dec_new[extragal] = dec_m

            updated = self._with_column(updated, "ra", pa.array(ra_new, type=pa.float64()))
            updated = self._with_column(updated, "dec", pa.array(dec_new, type=pa.float64()))
            updated = self._with_column(
                updated, "prelensed_ra", pa.array(pre_ra, type=pa.float64())
            )
            updated = self._with_column(
                updated, "prelensed_dec", pa.array(pre_dec, type=pa.float64())
            )

        return TruthCatalog(table=updated, metadata=self.metadata)

    def write_parquet(self, path: str | Path) -> None:
        """Write to Parquet with required convention metadata embedded in the Arrow schema."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(
        cls,
        path: str | Path,
        *,
        columns: Sequence[str] | None = None,
    ) -> TruthCatalog:
        """Read from Parquet, refusing files whose convention metadata is missing or invalid."""
        table = pq.read_table(Path(path), columns=list(columns) if columns is not None else None)
        metadata = CatalogMetadata.from_arrow_metadata(
            table.schema.metadata, expected_type="truth"
        )
        required = {f.name: f.type for f in truth_arrow_schema(metadata)}
        optional = dict(TRUTH_OPTIONAL_FIELDS)
        if columns is None:
            return cls(table=table, metadata=metadata)
        _validate_columns(table, required, optional, allow_extra=False, partial=True)
        instance = object.__new__(cls)
        object.__setattr__(instance, "table", table)
        object.__setattr__(instance, "metadata", metadata)
        return instance


@dataclass(frozen=True)
class MeasuredCatalog(_ColumnarCatalog):
    """Measured source catalogue returned by an external pipeline adapter or transfer model.

    Carries cross-survey core columns, optional typed metadetect/shear columns, and
    arbitrary flat pipeline-specific extra columns (accessible via `.extra_columns`).
    """

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        schema = measured_arrow_schema(self.metadata)
        required = {f.name: f.type for f in schema}
        optional = dict(MEASURED_OPTIONAL_FIELDS)
        _validate_columns(
            self.table,
            required,
            optional,
            allow_extra=True,
            partial=False,
            paired_columns=(("ra_noshear", "dec_noshear"),),
        )
        if "mdet_step" in self.table.column_names:
            valid_steps = {step.value for step in MdetStep}
            seen = set(self.table["mdet_step"].unique().to_pylist())
            bad = seen - valid_steps
            if bad:
                raise ValueError(
                    f"Invalid mdet_step values {sorted(bad)}; expected subset of {sorted(valid_steps)}."
                )
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json("measured")
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    @property
    def extra_columns(self) -> tuple[str, ...]:
        """Return names of survey/pipeline columns beyond the core `MeasuredCatalog` schema."""
        core = {f.name for f in measured_arrow_schema(self.metadata)}
        return tuple(name for name in self.table.column_names if name not in core)

    def flux_err_matrix(self) -> np.ndarray:
        """Return per-band AB flux uncertainties as an `(N, B)` `float32` array."""
        if not self.metadata.bands:
            return np.empty((len(self), 0), dtype=np.float32)
        return np.column_stack([self[f"flux_err_{b}"] for b in self.metadata.bands]).astype(
            np.float32, copy=False
        )

    @classmethod
    def from_arrays(
        cls,
        columns: Mapping[str, Sequence | np.ndarray],
        metadata: CatalogMetadata,
    ) -> MeasuredCatalog:
        """Construct a `MeasuredCatalog` from 1D NumPy arrays and convention metadata."""
        schema = measured_arrow_schema(metadata)
        table = _table_from_arrays(
            columns, schema, dict(MEASURED_OPTIONAL_FIELDS), allow_extra=True
        )
        return cls(table=table, metadata=metadata)

    def write_parquet(self, path: str | Path) -> None:
        """Write to Parquet with required convention metadata embedded in the Arrow schema."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(
        cls,
        path: str | Path,
        *,
        columns: Sequence[str] | None = None,
    ) -> MeasuredCatalog:
        """Read from Parquet, refusing files whose convention metadata is missing or invalid."""
        table = pq.read_table(Path(path), columns=list(columns) if columns is not None else None)
        metadata = CatalogMetadata.from_arrow_metadata(
            table.schema.metadata, expected_type="measured"
        )
        required = {f.name: f.type for f in measured_arrow_schema(metadata)}
        optional = dict(MEASURED_OPTIONAL_FIELDS)
        if columns is None:
            return cls(table=table, metadata=metadata)
        _validate_columns(table, required, optional, allow_extra=True, partial=True)
        instance = object.__new__(cls)
        object.__setattr__(instance, "table", table)
        object.__setattr__(instance, "metadata", metadata)
        return instance


@dataclass(frozen=True)
class MatchedTable(_ColumnarCatalog):
    """DC2-style outer-joined truth-to-measured match table produced by `measure.match`.

    Retains every injected truth row (detected or undetected) alongside match flags,
    `InjectionFlag` bitmasks, FoF blend-group counts, optional Balrog baseline-real
    neighbor flags, and any joined truth/measured columns.
    """

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        schema = matched_arrow_schema(self.metadata)
        required = {f.name: f.type for f in schema}
        optional = dict(MATCHED_OPTIONAL_FIELDS)
        _validate_columns(
            self.table,
            required,
            optional,
            allow_extra=True,
            partial=False,
        )
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json("matched")
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    @property
    def extra_columns(self) -> tuple[str, ...]:
        """Return names of joined truth/measured columns beyond the core match schema."""
        core = {f.name for f in matched_arrow_schema(self.metadata)}
        return tuple(name for name in self.table.column_names if name not in core)

    @classmethod
    def from_arrays(
        cls,
        columns: Mapping[str, Sequence | np.ndarray],
        metadata: CatalogMetadata,
    ) -> MatchedTable:
        """Construct a `MatchedTable` from 1D NumPy arrays and convention metadata."""
        schema = matched_arrow_schema(metadata)
        table = _table_from_arrays(
            columns, schema, dict(MATCHED_OPTIONAL_FIELDS), allow_extra=True
        )
        return cls(table=table, metadata=metadata)

    def write_parquet(self, path: str | Path) -> None:
        """Write to Parquet with required convention metadata embedded in the Arrow schema."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(
        cls,
        path: str | Path,
        *,
        columns: Sequence[str] | None = None,
    ) -> MatchedTable:
        """Read from Parquet, refusing files whose convention metadata is missing or invalid."""
        table = pq.read_table(Path(path), columns=list(columns) if columns is not None else None)
        metadata = CatalogMetadata.from_arrow_metadata(
            table.schema.metadata, expected_type="matched"
        )
        required = {f.name: f.type for f in matched_arrow_schema(metadata)}
        optional = dict(MATCHED_OPTIONAL_FIELDS)
        if columns is None:
            return cls(table=table, metadata=metadata)
        _validate_columns(table, required, optional, allow_extra=True, partial=True)
        instance = object.__new__(cls)
        object.__setattr__(instance, "table", table)
        object.__setattr__(instance, "metadata", metadata)
        return instance
