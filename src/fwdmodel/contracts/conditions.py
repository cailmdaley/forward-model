"""Observing-conditions contracts for single-exposure pixel work and sky queries.

Separates physical truth PSF (`psf_true`) from fitted/assumed PSF (`psf_model`),
and models pixel-level observing state strictly per `(exp_id, ccd_id, band)` exposure.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, runtime_checkable

import jax
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .truth import Spin2Convention, _ARROW_TO_NUMPY


class RenderMode(StrEnum):
    """Sub-pixel PSF rendering convention."""

    POSITION = "position"
    CENTRED = "centred"


@dataclass(frozen=True)
class PsfStamp:
    """Evaluated 2D PSF postage stamp at a sky position and exposure."""

    image: np.ndarray
    pixel_scale: float
    offset: tuple[float, float] = (0.0, 0.0)


@runtime_checkable
class PsfField(Protocol):
    """Callable PSF model evaluated per `(exp_id, ccd_id, band)` and sky position."""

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
        render_mode: RenderMode = RenderMode.POSITION,
    ) -> PsfStamp: ...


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
    ("zeropoint", pa.float32()),
    ("exptime", pa.float32()),
    ("sky_bg", pa.float32()),
    ("noise_var", pa.float32()),
    ("saturation_adu", pa.float32()),
    ("airmass", pa.float32()),
    ("zenith_pa", pa.float32()),
    ("mjd", pa.float64()),
    ("mask_flags", pa.int32()),
    ("image_path", pa.string()),
    ("weight_path", pa.string()),
    ("mask_path", pa.string()),
)


def exposure_arrow_schema() -> pa.Schema:
    """Return the canonical Arrow schema for an `ExposureTable`."""
    return pa.schema([pa.field(name, dtype, nullable=False) for name, dtype in EXPOSURE_FIELDS])


@dataclass(frozen=True)
class ExposureTable:
    """Single-exposure per-CCD metadata table keyed by `(exp_id, ccd_id, band)`."""

    table: pa.Table

    def __post_init__(self) -> None:
        expected = dict(EXPOSURE_FIELDS)
        present = {f.name: f.type for f in self.table.schema}
        missing = [name for name in expected if name not in present]
        if missing:
            raise ValueError(f"ExposureTable missing required columns: {missing}")
        for name, expected_type in expected.items():
            if present[name] != expected_type:
                raise ValueError(
                    f"ExposureTable column {name!r} has type {present[name]}, "
                    f"expected {expected_type}."
                )

    def __len__(self) -> int:
        return self.table.num_rows

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(self.table.column_names)

    def __getitem__(self, name: str) -> np.ndarray:
        return self.table[name].to_numpy(zero_copy_only=False)

    @classmethod
    def from_columns(cls, columns: Mapping[str, Sequence | np.ndarray]) -> ExposureTable:
        """Construct an `ExposureTable` from column sequences or NumPy arrays."""
        schema = exposure_arrow_schema()
        expected = {f.name: f.type for f in schema}
        missing = [name for name in expected if name not in columns]
        if missing:
            raise ValueError(f"ExposureTable missing required columns: {missing}")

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
                dtype = expected[name]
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

        ordered = [f.name for f in schema] + [n for n in columns if n not in expected]
        fields = [
            pa.field(name, arrays[name].type, nullable=(name not in expected))
            for name in ordered
        ]
        return cls(table=pa.Table.from_arrays([arrays[n] for n in ordered], schema=pa.schema(fields)))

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
        return ExposureTable(table=self.table.filter(pa.array(hit)))

    def write_parquet(self, path: str | Path) -> None:
        """Write the exposure table to Parquet."""
        pq.write_table(self.table, Path(path))

    @classmethod
    def read_parquet(cls, path: str | Path) -> ExposureTable:
        """Read and validate an `ExposureTable` from Parquet."""
        return cls(table=pq.read_table(Path(path)))


@runtime_checkable
class SurveyConditions(Protocol):
    """Observing state shared by catalogue-level and single-exposure pixel tools."""

    spin2: Spin2Convention
    exposures: ExposureTable | None
    psf_true: PsfField | None
    psf_model: PsfField | None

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
