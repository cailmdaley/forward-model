"""Round-trip and invariant tests for Day-0 data contracts."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from fwdmodel import sht
from fwdmodel.contracts import (
    CONVENTIONS_META_KEY,
    CatalogMetadata,
    EllipticityType,
    ExposureTable,
    MeasuredCatalog,
    MorphType,
    ObjectType,
    PixelWindow,
    PsfField,
    PsfStamp,
    Reddening,
    RenderMode,
    SkyFields,
    Spin2Convention,
    SurveyConditions,
    TruthCatalog,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "one_tile"


def _make_measured_catalog(truth: TruthCatalog) -> MeasuredCatalog:
    n = len(truth)
    rng = np.random.default_rng(7)
    flux_r = truth["flux_cfis_r"]
    flux_err = np.maximum(0.05 * flux_r, 0.2).astype(np.float32)
    return MeasuredCatalog.from_arrays(
        {
            "meas_id": np.arange(10_000, 10_000 + n, dtype=np.int64),
            "ra": truth["ra"],
            "dec": truth["dec"],
            "e1": (truth["e1_int"] + truth["gamma1"]).astype(np.float32),
            "e2": (truth["e2_int"] + truth["gamma2"]).astype(np.float32),
            "e_err": np.full(n, 0.04, dtype=np.float32),
            "T": np.full(n, 0.35, dtype=np.float32),
            "flags": np.zeros(n, dtype=np.int32),
            "weight": truth["weight"],
            "r11": np.full(n, 0.82, dtype=np.float32),
            "r22": np.full(n, 0.81, dtype=np.float32),
            "psf_e1": rng.normal(0.0, 0.01, size=n).astype(np.float32),
            "psf_e2": rng.normal(0.0, 0.01, size=n).astype(np.float32),
            "psf_T": np.full(n, 0.22, dtype=np.float32),
            "flux_cfis_r": flux_r,
            "flux_err_cfis_r": flux_err,
            "sp_tile_id": np.full(n, 253246, dtype=np.int32),
        },
        metadata=truth.metadata,
    )


def test_one_tile_truth_fixture_roundtrip(tmp_path: Path) -> None:
    fixture_path = FIXTURE_DIR / "truth_catalog.parquet"
    cat = TruthCatalog.read_parquet(fixture_path)

    assert len(cat) == 500
    assert cat.metadata == CatalogMetadata(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        reddening=Reddening.EXTINCTED,
        bands=("cfis_r",),
    )
    assert cat["ra"].dtype == np.float64
    assert cat["dec"].dtype == np.float64
    assert set(cat["object_type"].tolist()) == {
        int(ObjectType.GALAXY),
        int(ObjectType.STAR),
        int(ObjectType.QUASAR),
    }
    assert set(cat["morph_type"].tolist()) == {
        int(MorphType.POINT),
        int(MorphType.SERSIC),
        int(MorphType.BDF),
    }
    assert cat.flux_matrix().shape == (500, 1)

    out_path = tmp_path / "truth_roundtrip.parquet"
    cat.write_parquet(out_path)
    reloaded = TruthCatalog.read_parquet(out_path)
    assert reloaded.metadata == cat.metadata
    assert reloaded.column_names == cat.column_names
    for col in cat.column_names:
        np.testing.assert_array_equal(reloaded[col], cat[col])


def test_truth_catalog_column_projection_and_to_jax(tmp_path: Path) -> None:
    fixture_path = FIXTURE_DIR / "truth_catalog.parquet"
    subset = TruthCatalog.read_parquet(
        fixture_path, columns=["object_id", "ra", "dec", "gamma1", "gamma2"]
    )
    assert subset.column_names == ("object_id", "ra", "dec", "gamma1", "gamma2")
    assert subset.metadata.spin2 is Spin2Convention.IAU

    # TruthCatalog is Arrow/NumPy columnar first, not a registered JAX pytree.
    leaves, _ = jax.tree_util.tree_flatten(subset)
    assert leaves == [subset]

    jax_cols = subset.to_jax(["gamma1", "gamma2"])
    assert set(jax_cols.keys()) == {"gamma1", "gamma2"}
    assert isinstance(jax_cols["gamma1"], jax.Array)
    assert jax_cols["gamma1"].shape == (500,)
    np.testing.assert_allclose(np.asarray(jax_cols["gamma1"]), subset["gamma1"])


def test_truth_catalog_with_added_shear() -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    arm_1p = cat.with_added_shear(+0.025, 0.0)
    arm_1m = cat.with_added_shear(-0.025, 0.0)
    np.testing.assert_allclose(arm_1p["gamma1"] - arm_1m["gamma1"], 0.05, atol=1e-6)
    np.testing.assert_array_equal(arm_1p["gamma2"], cat["gamma2"])
    np.testing.assert_array_equal(arm_1p["object_id"], cat["object_id"])


def test_truth_catalog_refuses_missing_or_bad_metadata(tmp_path: Path) -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")

    # Strip convention metadata and write raw Parquet.
    bare_table = cat.table.replace_schema_metadata({})
    bare_path = tmp_path / "bare.parquet"
    pq.write_table(bare_table, bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        TruthCatalog.read_parquet(bare_path)

    # Corrupt spin2 enum value.
    bad_meta = {
        CONVENTIONS_META_KEY: (
            b'{"schema_version": 1, "catalog_type": "truth", "spin2": "BAD", '
            b'"ellipticity_type": "shear", "reddening": "extincted", "bands": ["cfis_r"]}'
        )
    }
    bad_path = tmp_path / "bad_enum.parquet"
    pq.write_table(cat.table.replace_schema_metadata(bad_meta), bad_path)
    with pytest.raises(ValueError, match="Invalid convention enum value"):
        TruthCatalog.read_parquet(bad_path)

    # Reading a truth file as MeasuredCatalog must fail.
    with pytest.raises(ValueError, match="Expected catalog_type='measured'"):
        MeasuredCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")


def test_truth_catalog_refuses_float32_coordinates() -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    cols = {name: cat[name] for name in cat.column_names}
    cols["ra"] = cols["ra"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        TruthCatalog.from_arrays(cols, metadata=cat.metadata)


def test_measured_catalog_roundtrip_and_missing_metadata(tmp_path: Path) -> None:
    truth = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    meas = _make_measured_catalog(truth)
    assert meas.extra_columns == ("sp_tile_id",)

    out_path = tmp_path / "measured.parquet"
    meas.write_parquet(out_path)
    reloaded = MeasuredCatalog.read_parquet(out_path)
    assert reloaded.metadata == meas.metadata
    assert reloaded.extra_columns == ("sp_tile_id",)
    assert reloaded.table.equals(meas.table)

    jax_e = reloaded.to_jax(["e1", "e2", "r11"])
    assert jax_e["r11"].shape == (500,)

    bare_path = tmp_path / "measured_bare.parquet"
    pq.write_table(meas.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        MeasuredCatalog.read_parquet(bare_path)


def test_one_tile_exposure_fixture_roundtrip_and_query(tmp_path: Path) -> None:
    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    assert len(exp) == 3
    assert exp["ra_min"].dtype == np.float64
    assert np.all(exp["saturation_adu"] == 32600.0)

    out_path = tmp_path / "exposures_roundtrip.parquet"
    exp.write_parquet(out_path)
    reloaded = ExposureTable.read_parquet(out_path)
    assert reloaded.table.equals(exp.table)

    # Interior tile point overlaps all 3 exposures in cfis_r, 0 in hsc_z.
    hits = reloaded.query(253.25, 24.85, band="cfis_r")
    assert len(hits) == 3
    assert len(reloaded.query(253.25, 24.85, band="hsc_z")) == 0
    assert len(reloaded.query(10.0, -30.0, band="cfis_r")) == 0


def test_exposure_table_ra_wraparound_query() -> None:
    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    cols = {name: exp[name][:1] for name in exp.column_names}
    cols["ra_min"] = np.array([359.8], dtype=np.float64)
    cols["ra_max"] = np.array([0.2], dtype=np.float64)
    wrapped = ExposureTable.from_columns(cols)
    assert len(wrapped.query(359.95, 24.8, band="cfis_r")) == 1
    assert len(wrapped.query(0.05, 24.8, band="cfis_r")) == 1
    assert len(wrapped.query(180.0, 24.8, band="cfis_r")) == 0


def test_psf_field_and_survey_conditions_protocols() -> None:
    @dataclass(frozen=True)
    class ConstantPsf:
        fwhm_px: float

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
        ) -> PsfStamp:
            return PsfStamp(
                image=np.ones((5, 5), dtype=np.float32) / 25.0,
                pixel_scale=0.187,
                offset=(0.1, -0.2) if render_mode is RenderMode.POSITION else (0.0, 0.0),
            )

    @dataclass(frozen=True)
    class MockConditions:
        spin2: Spin2Convention
        exposures: ExposureTable | None
        psf_true: PsfField | None
        psf_model: PsfField | None

        def query_sky(
            self,
            ra: np.ndarray | jax.Array,
            dec: np.ndarray | jax.Array,
            fields: Sequence[str],
        ) -> dict[str, np.ndarray | jax.Array]:
            n = np.asarray(ra).shape[0]
            return {f: np.ones(n, dtype=np.float32) for f in fields}

        def query_exposures(
            self,
            ra: np.ndarray,
            dec: np.ndarray,
            *,
            band: str | None = None,
        ) -> ExposureTable:
            assert self.exposures is not None
            return self.exposures.query(ra, dec, band=band)

    psf_true = ConstantPsf(fwhm_px=3.2)
    psf_model = ConstantPsf(fwhm_px=3.5)
    assert isinstance(psf_true, PsfField)
    assert isinstance(psf_model, PsfField)

    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    cond = MockConditions(
        spin2=Spin2Convention.IAU,
        exposures=exp,
        psf_true=psf_true,
        psf_model=psf_model,
    )
    assert isinstance(cond, SurveyConditions)
    assert cond.psf_true is not cond.psf_model

    stamp_pos = cond.psf_true.eval(
        253.25, 24.85, exp_id=2410001, ccd_id=12, band="cfis_r", render_mode=RenderMode.POSITION
    )
    stamp_cen = cond.psf_model.eval(
        253.25, 24.85, exp_id=2410001, ccd_id=12, band="cfis_r", render_mode=RenderMode.CENTRED
    )
    assert stamp_pos.offset == (0.1, -0.2)
    assert stamp_cen.offset == (0.0, 0.0)

    sky_vals = cond.query_sky(np.array([253.25]), np.array([24.85]), ["ebv_dust", "seeing"])
    assert set(sky_vals.keys()) == {"ebv_dust", "seeing"}
    assert len(cond.query_exposures(np.array([253.25]), np.array([24.85]), band="cfis_r")) == 3


def test_sky_fields_pytree_and_pixel_window() -> None:
    lmax = 8
    nalm = sht.nalm(lmax)
    fields = SkyFields(
        z_eff=jnp.array([0.2, 0.5, 0.8]),
        lmax=lmax,
        delta_alm=jnp.ones((3, nalm), dtype=jnp.complex64),
        kappa_alm=jnp.ones((3, nalm), dtype=jnp.complex64) * 0.1,
        gamma_alm=jnp.zeros((3, 2, nalm), dtype=jnp.complex64),
        kappa_cmb_alm=jnp.ones((nalm,), dtype=jnp.complex64) * 0.05,
        spin2=Spin2Convention.HEALPIX,
        pixel_window=None,
    )

    @jax.jit
    def loss(sf: SkyFields) -> jax.Array:
        return jnp.sum(jnp.abs(sf.kappa_alm) ** 2) + jnp.sum(jnp.abs(sf.kappa_cmb_alm) ** 2)

    grad_sf = jax.grad(loss)(fields)
    assert isinstance(grad_sf, SkyFields)
    assert grad_sf.lmax == lmax
    assert grad_sf.spin2 is Spin2Convention.HEALPIX
    assert grad_sf.pixel_window is None
    assert grad_sf.kappa_alm.shape == (3, nalm)

    pw = PixelWindow(nside=64, spin=2)
    assert pw.nside == 64 and pw.spin == 2
    with pytest.raises(ValueError, match="power of two"):
        PixelWindow(nside=50, spin=0)
    with pytest.raises(ValueError, match="spin must be 0 or 2"):
        PixelWindow(nside=64, spin=1)
    with pytest.raises(ValueError, match="trailing dimension"):
        SkyFields(
            z_eff=jnp.array([0.5]),
            lmax=lmax,
            kappa_cmb_alm=jnp.zeros((nalm + 1,), dtype=jnp.complex64),
        )
