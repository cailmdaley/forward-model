"""Truth and measured catalogue contracts with strict convention metadata.

Catalogues are Arrow/NumPy columnar tables on disk (Parquet) and in memory,
with a thin `.to_jax(columns)` projection for differentiable tools.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

CONVENTIONS_META_KEY = b"fwdmodel.conventions"
SCHEMA_VERSION = 1


class Spin2Convention(StrEnum):
    """Sign convention for spin-2 shear and ellipticity components."""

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
    """Discrete astronomical source class stored as uint8."""

    GALAXY = 0
    STAR = 1
    QUASAR = 2


class MorphType(IntEnum):
    """Parametric surface-brightness profile class stored as uint8."""

    POINT = 0
    SERSIC = 1
    BDF = 2


@dataclass(frozen=True)
class CatalogMetadata:
    """Convention metadata required on every truth and measured catalogue."""

    spin2: Spin2Convention
    ellipticity_type: EllipticityType
    reddening: Reddening
    bands: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.spin2, Spin2Convention):
            raise ValueError(f"spin2 must be a Spin2Convention, got {self.spin2!r}")
        if not isinstance(self.ellipticity_type, EllipticityType):
            raise ValueError(
                f"ellipticity_type must be an EllipticityType, got {self.ellipticity_type!r}"
            )
        if not isinstance(self.reddening, Reddening):
            raise ValueError(f"reddening must be a Reddening, got {self.reddening!r}")
        if not isinstance(self.bands, tuple) or not all(
            isinstance(b, str) and b for b in self.bands
        ):
            raise ValueError(f"bands must be a tuple of non-empty strings, got {self.bands!r}")
        if len(set(self.bands)) != len(self.bands):
            raise ValueError(f"bands must be unique, got {self.bands!r}")

    def to_json(self, catalog_type: str) -> bytes:
        payload = {
            "schema_version": SCHEMA_VERSION,
            "catalog_type": catalog_type,
            "spin2": self.spin2.value,
            "ellipticity_type": self.ellipticity_type.value,
            "reddening": self.reddening.value,
            "bands": list(self.bands),
        }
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
        return cls(
            spin2=spin2,
            ellipticity_type=ellipticity_type,
            reddening=reddening,
            bands=tuple(bands),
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
)

MEASURED_BASE_FIELDS: tuple[tuple[str, pa.DataType], ...] = (
    ("meas_id", pa.int64()),
    ("ra", pa.float64()),
    ("dec", pa.float64()),
    ("e1", pa.float32()),
    ("e2", pa.float32()),
    ("e_err", pa.float32()),
    ("T", pa.float32()),
    ("flags", pa.int32()),
    ("weight", pa.float32()),
    ("r11", pa.float32()),
    ("r22", pa.float32()),
    ("psf_e1", pa.float32()),
    ("psf_e2", pa.float32()),
    ("psf_T", pa.float32()),
)


def truth_arrow_schema(metadata: CatalogMetadata) -> pa.Schema:
    """Build the canonical Arrow schema for a `TruthCatalog`."""
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in TRUTH_BASE_FIELDS]
    for band in metadata.bands:
        fields.append(pa.field(f"flux_{band}", pa.float32(), nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: metadata.to_json("truth")})


def measured_arrow_schema(metadata: CatalogMetadata) -> pa.Schema:
    """Build the core Arrow schema for a `MeasuredCatalog`."""
    fields = [pa.field(name, dtype, nullable=False) for name, dtype in MEASURED_BASE_FIELDS]
    for band in metadata.bands:
        fields.append(pa.field(f"flux_{band}", pa.float32(), nullable=False))
        fields.append(pa.field(f"flux_err_{band}", pa.float32(), nullable=False))
    return pa.schema(fields, metadata={CONVENTIONS_META_KEY: metadata.to_json("measured")})


def _validate_columns(
    table: pa.Table,
    expected_fields: dict[str, pa.DataType],
    *,
    allow_extra: bool,
    partial: bool,
) -> None:
    present = {f.name: f.type for f in table.schema}
    if not partial:
        missing = [name for name in expected_fields if name not in present]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
    if not allow_extra:
        extra = [name for name in present if name not in expected_fields]
        if extra:
            raise ValueError(f"Unexpected columns in strict schema: {extra}")
    for name, actual_type in present.items():
        if name in expected_fields and actual_type != expected_fields[name]:
            raise ValueError(
                f"Column {name!r} has Arrow type {actual_type}, expected {expected_fields[name]}."
            )


_ARROW_TO_NUMPY: dict[pa.DataType, np.dtype] = {
    pa.int16(): np.dtype(np.int16),
    pa.int32(): np.dtype(np.int32),
    pa.int64(): np.dtype(np.int64),
    pa.uint8(): np.dtype(np.uint8),
    pa.float32(): np.dtype(np.float32),
    pa.float64(): np.dtype(np.float64),
}


def _table_from_arrays(
    columns: Mapping[str, np.ndarray],
    schema: pa.Schema,
    *,
    allow_extra: bool,
) -> pa.Table:
    expected = {f.name: f.type for f in schema}
    missing = [name for name in expected if name not in columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    if not allow_extra:
        extra = [name for name in columns if name not in expected]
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
        if name in expected:
            expected_np = _ARROW_TO_NUMPY[expected[name]]
            if name in ("ra", "dec") and arr.dtype != np.float64:
                raise ValueError(
                    f"Coordinate column {name!r} must be float64, got {arr.dtype}."
                )
            arrays[name] = pa.array(arr.astype(expected_np, copy=False), type=expected[name])
        else:
            arrays[name] = pa.array(arr)

    ordered_names = [f.name for f in schema] + [
        name for name in columns if name not in expected
    ]
    fields = [
        pa.field(name, arrays[name].type, nullable=(name not in expected))
        for name in ordered_names
    ]
    full_schema = pa.schema(fields, metadata=schema.metadata)
    return pa.Table.from_arrays([arrays[name] for name in ordered_names], schema=full_schema)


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
        """Return per-band AB fluxes in nanomaggies as a `(N, B)` float32 array."""
        if not self.metadata.bands:
            return np.empty((len(self), 0), dtype=np.float32)
        return np.column_stack([self[f"flux_{b}"] for b in self.metadata.bands]).astype(
            np.float32, copy=False
        )

    def to_jax(self, columns: Sequence[str] | None = None) -> dict[str, jax.Array]:
        """Project selected columns to a dict of JAX arrays for differentiable tools."""
        cols = self.column_names if columns is None else tuple(columns)
        return {name: jnp.asarray(self[name]) for name in cols}


@dataclass(frozen=True)
class TruthCatalog(_ColumnarCatalog):
    """Discrete astronomical sources (galaxies, stars, quasars) entering the observing layer."""

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        schema = truth_arrow_schema(self.metadata)
        expected = {f.name: f.type for f in schema}
        _validate_columns(self.table, expected, allow_extra=False, partial=False)
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json("truth")
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    @classmethod
    def from_arrays(
        cls,
        columns: Mapping[str, np.ndarray],
        metadata: CatalogMetadata,
    ) -> TruthCatalog:
        """Construct a `TruthCatalog` from 1D NumPy arrays and convention metadata."""
        schema = truth_arrow_schema(metadata)
        table = _table_from_arrays(columns, schema, allow_extra=False)
        return cls(table=table, metadata=metadata)

    def with_added_shear(self, dg1: float, dg2: float) -> TruthCatalog:
        """Return a copy with `(dg1, dg2)` added to `(gamma1, gamma2)` for paired shear arms."""
        g1 = self["gamma1"] + np.float32(dg1)
        g2 = self["gamma2"] + np.float32(dg2)
        idx1 = self.table.schema.get_field_index("gamma1")
        idx2 = self.table.schema.get_field_index("gamma2")
        updated = self.table.set_column(idx1, "gamma1", pa.array(g1, type=pa.float32()))
        updated = updated.set_column(idx2, "gamma2", pa.array(g2, type=pa.float32()))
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
        expected = {f.name: f.type for f in truth_arrow_schema(metadata)}
        if columns is None:
            return cls(table=table, metadata=metadata)
        _validate_columns(table, expected, allow_extra=False, partial=True)
        instance = object.__new__(cls)
        object.__setattr__(instance, "table", table)
        object.__setattr__(instance, "metadata", metadata)
        return instance


@dataclass(frozen=True)
class MeasuredCatalog(_ColumnarCatalog):
    """Measured source catalogue returned by an external pipeline adapter or transfer model.

    Carries the core cross-survey columns plus optional pipeline-specific extra columns.
    """

    table: pa.Table
    metadata: CatalogMetadata

    def __post_init__(self) -> None:
        schema = measured_arrow_schema(self.metadata)
        expected = {f.name: f.type for f in schema}
        _validate_columns(self.table, expected, allow_extra=True, partial=False)
        existing_meta = dict(self.table.schema.metadata or {})
        existing_meta[CONVENTIONS_META_KEY] = self.metadata.to_json("measured")
        object.__setattr__(self, "table", self.table.replace_schema_metadata(existing_meta))

    @property
    def extra_columns(self) -> tuple[str, ...]:
        """Return names of pipeline-specific columns beyond the core schema."""
        core = {f.name for f in measured_arrow_schema(self.metadata)}
        return tuple(name for name in self.table.column_names if name not in core)

    @classmethod
    def from_arrays(
        cls,
        columns: Mapping[str, np.ndarray],
        metadata: CatalogMetadata,
    ) -> MeasuredCatalog:
        """Construct a `MeasuredCatalog` from 1D NumPy arrays and convention metadata."""
        schema = measured_arrow_schema(metadata)
        table = _table_from_arrays(columns, schema, allow_extra=True)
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
        expected = {f.name: f.type for f in measured_arrow_schema(metadata)}
        if columns is None:
            return cls(table=table, metadata=metadata)
        _validate_columns(table, expected, allow_extra=True, partial=True)
        instance = object.__new__(cls)
        object.__setattr__(instance, "table", table)
        object.__setattr__(instance, "metadata", metadata)
        return instance
