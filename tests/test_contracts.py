"""Round-trip, invariant, and differentiability tests for `narcissus.contracts`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq
import pytest

from narcissus import cmb, sht

jax.config.update("jax_enable_x64", True)
from narcissus.contracts import (
    CONVENTIONS_META_KEY,
    BackgroundMode,
    BaselineMatchFlag,
    BlendFlag,
    CatalogMetadata,
    CmbLensingConditions,
    DetectionMode,
    EllipticityType,
    ExposureMetadata,
    ExposureTable,
    GridType,
    InjectionFlag,
    InjectionMask,
    InstrumentConfig,
    LocalBlendFeatures,
    LocalBlendMode,
    MatchedTable,
    MdetStep,
    MeasuredCatalog,
    MorphType,
    NoiseCancellation,
    NoiseMetadata,
    NoiseOrder,
    ObjectType,
    ParametricTransferBaseline,
    PixelWindow,
    PsfField,
    PsfStamp,
    Reddening,
    RenderMode,
    ShearResponseParams,
    SkyConditions,
    SkyFields,
    Spin2Convention,
    StampOrigin,
    SurveyConditions,
    TransferFunction,
    TransferOutput,
    TruthCatalog,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "one_tile"
BAND_R = "cfis_megacam_r"


def _make_measured_catalog(
    truth: TruthCatalog, *, with_metadetect: bool = False
) -> MeasuredCatalog:
    n = len(truth)
    rng = np.random.default_rng(7)
    flux_r = truth[f"flux_{BAND_R}"]
    flux_err = np.maximum(0.05 * flux_r, 0.2).astype(np.float32)
    cols: dict[str, Any] = {
        "meas_id": np.arange(10_000, 10_000 + n, dtype=np.int64),
        "ra": truth["ra"],
        "dec": truth["dec"],
        "e1": (truth["e1_int"] + truth["gamma1"]).astype(np.float32),
        "e2": (truth["e2_int"] + truth["gamma2"]).astype(np.float32),
        "weight": truth["weight"],
        "hlr_obs": np.where(np.isfinite(truth["hlr"]), truth["hlr"] * 1.1, 0.35).astype(np.float32),
        "snr": (flux_r / flux_err).astype(np.float32),
        "flags": np.zeros(n, dtype=np.int32),
        f"flux_{BAND_R}": flux_r,
        f"flux_err_{BAND_R}": flux_err,
        "r11": np.full(n, 0.82, dtype=np.float32),
        "r22": np.full(n, 0.81, dtype=np.float32),
        "psf_e1": rng.normal(0.0, 0.01, size=n).astype(np.float32),
        "psf_e2": rng.normal(0.0, 0.01, size=n).astype(np.float32),
        "psf_T": np.full(n, 0.22, dtype=np.float32),
        "sp_tile_id": np.full(n, 253246, dtype=np.int32),
    }
    if with_metadetect:
        cols["ra_noshear"] = truth["ra"]
        cols["dec_noshear"] = truth["dec"]
        cols["mdet_step"] = [MdetStep.NOSHEAR.value] * n
        cols["mfrac"] = np.full(n, 0.02, dtype=np.float32)
    meta = CatalogMetadata(
        spin2=truth.metadata.spin2,
        ellipticity_type=truth.metadata.ellipticity_type,
        reddening=truth.metadata.reddening,
        bands=truth.metadata.bands,
        detection_bands=(BAND_R,),
        adapter_version="shapepipe-v2.0",
        seed_manifest=truth.metadata.seed_manifest,
    )
    return MeasuredCatalog.from_arrays(cols, metadata=meta)


def test_one_tile_truth_fixture_roundtrip(tmp_path: Path) -> None:
    fixture_path = FIXTURE_DIR / "truth_catalog.parquet"
    cat = TruthCatalog.read_parquet(fixture_path)

    assert len(cat) == 500
    assert cat.metadata.spin2 is Spin2Convention.IAU
    assert cat.metadata.ellipticity_type is EllipticityType.SHEAR
    assert cat.metadata.reddening is Reddening.EXTINCTED
    assert cat.metadata.bands == (BAND_R,)
    assert cat.metadata.seed_manifest is not None
    assert cat.metadata.seed_manifest["population"] == 42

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
    assert np.any(cat["inj_tier"] == 0)
    assert np.any(cat["inj_tier"] > 0)
    assert np.any(cat["inj_weight"] == 1.0)
    assert np.any(cat["inj_weight"] < 1.0)
    assert np.any(cat["pair_id"] >= 0)
    assert np.any(np.isclose(cat["rot_angle"], 0.5 * np.pi))
    assert cat.flux_matrix().shape == (500, 1)

    out_path = tmp_path / "truth_roundtrip.parquet"
    cat.write_parquet(out_path)
    reloaded = TruthCatalog.read_parquet(out_path)
    assert reloaded.metadata == cat.metadata
    assert reloaded.column_names == cat.column_names
    for col in cat.column_names:
        np.testing.assert_array_equal(reloaded[col], cat[col])


def test_truth_catalog_column_projection_and_to_jax() -> None:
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


def test_truth_catalog_with_added_shear_and_position_shearing(tmp_path: Path) -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    extragal = cat["object_type"] != int(ObjectType.STAR)
    stars = ~extragal
    center = (253.25, 24.85)

    # Without position shearing: only extragalactic gamma changes, stars stay fixed.
    arm_1p = cat.with_added_shear(+0.025, 0.0)
    arm_1m = cat.with_added_shear(-0.025, 0.0)
    np.testing.assert_allclose(arm_1p["gamma1"][extragal] - arm_1m["gamma1"][extragal], 0.05, atol=1e-6)
    np.testing.assert_array_equal(arm_1p["gamma1"][stars], cat["gamma1"][stars])
    np.testing.assert_array_equal(arm_1p["ra"], cat["ra"])
    assert "prelensed_ra" not in arm_1p.column_names

    # Missing tangent_center must fail when shear_positions=True.
    with pytest.raises(ValueError, match="tangent_center"):
        cat.with_added_shear(+0.025, 0.0, shear_positions=True)

    # With position shearing: extragalactic positions move, stars remain fixed, prelensed saved.
    pos_1p = cat.with_added_shear(+0.025, 0.0, shear_positions=True, tangent_center=center)
    assert "prelensed_ra" in pos_1p.column_names
    assert "prelensed_dec" in pos_1p.column_names
    assert pos_1p["prelensed_ra"].dtype == np.float64
    np.testing.assert_array_equal(pos_1p["prelensed_ra"], cat["ra"])
    np.testing.assert_array_equal(pos_1p["prelensed_dec"], cat["dec"])
    np.testing.assert_array_equal(pos_1p["ra"][stars], cat["ra"][stars])
    np.testing.assert_array_equal(pos_1p["dec"][stars], cat["dec"][stars])

    # +g1 stretches East-West (larger |ra - ra0|) and compresses North-South (smaller |dec - dec0|).
    dra_before = np.abs(cat["ra"][extragal] - center[0])
    dra_after = np.abs(pos_1p["ra"][extragal] - center[0])
    ddec_before = np.abs(cat["dec"][extragal] - center[1])
    ddec_after = np.abs(pos_1p["dec"][extragal] - center[1])
    assert np.median(dra_after / np.maximum(dra_before, 1e-6)) > 1.02
    assert np.median(ddec_after / np.maximum(ddec_before, 1e-6)) < 0.98

    # Check g2 sign flip between IAU (NW-SE stretch) and HEALPix (NE-SW stretch).
    # Place a single test galaxy due North of center (u_west=0, v_north>0):
    # under IAU g2 > 0, u_west' > 0 => West => RA decreases; under HEALPix g2 > 0, RA increases.
    cols = {name: cat[name][:1].copy() for name in cat.column_names}
    cols["object_type"][0] = int(ObjectType.GALAXY)
    cols["ra"][0] = 253.25
    cols["dec"][0] = 24.95  # +0.1 deg North of center
    cat_iau = TruthCatalog.from_arrays(cols, metadata=cat.metadata)
    cat_hp = TruthCatalog.from_arrays(
        cols,
        metadata=CatalogMetadata(
            spin2=Spin2Convention.HEALPIX,
            ellipticity_type=cat.metadata.ellipticity_type,
            reddening=cat.metadata.reddening,
            bands=cat.metadata.bands,
        ),
    )
    sheared_iau = cat_iau.with_added_shear(0.0, +0.05, shear_positions=True, tangent_center=center)
    sheared_hp = cat_hp.with_added_shear(0.0, +0.05, shear_positions=True, tangent_center=center)
    assert sheared_iau["ra"][0] < 253.25  # displaced West (NW-SE stretch)
    assert sheared_hp["ra"][0] > 253.25   # displaced East (NE-SW stretch)
    np.testing.assert_allclose(
        sheared_iau["ra"][0] - 253.25, -(sheared_hp["ra"][0] - 253.25), rtol=1e-6
    )

    # Parquet roundtrip preserves optional prelensed coordinates.
    out_path = tmp_path / "sheared.parquet"
    pos_1p.write_parquet(out_path)
    reloaded = TruthCatalog.read_parquet(out_path)
    np.testing.assert_array_equal(reloaded["prelensed_ra"], cat["ra"])
    np.testing.assert_array_equal(reloaded["prelensed_dec"], cat["dec"])


def test_position_shearing_matches_galsim_exact() -> None:
    galsim = pytest.importorskip("galsim")
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    center = (253.25, 24.85)
    dg1, dg2 = 0.025, -0.018
    sheared = cat.with_added_shear(dg1, dg2, shear_positions=True, tangent_center=center)

    c0 = galsim.CelestialCoord(center[0] * galsim.degrees, center[1] * galsim.degrees)
    mat = galsim.Shear(g1=dg1, g2=dg2).getMatrix()
    extragal_idx = np.flatnonzero(cat["object_type"] != int(ObjectType.STAR))[:25]
    for idx in extragal_idx:
        c = galsim.CelestialCoord(float(cat["ra"][idx]) * galsim.degrees, float(cat["dec"][idx]) * galsim.degrees)
        u, v = c0.project(c, projection="gnomonic")
        u_s, v_s = mat @ np.array([u.rad, v.rad])
        c_s = c0.deproject(u_s * galsim.radians, v_s * galsim.radians, projection="gnomonic")
        np.testing.assert_allclose(sheared["ra"][idx], c_s.ra.deg % 360.0, atol=1e-11)
        np.testing.assert_allclose(sheared["dec"][idx], c_s.dec.deg, atol=1e-11)


def test_truth_catalog_with_magnification() -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    extragal = cat["object_type"] != int(ObjectType.STAR)
    stars = ~extragal
    center = (253.25, 24.85)

    mag_p = cat.with_magnification(+0.01)
    np.testing.assert_allclose(mag_p["kappa"][extragal] - cat["kappa"][extragal], 0.01, atol=1e-6)
    np.testing.assert_array_equal(mag_p["kappa"][stars], cat["kappa"][stars])
    # Pre-magnification fluxes and HLR stay untouched so pixel.render applies mu once.
    np.testing.assert_array_equal(mag_p[f"flux_{BAND_R}"], cat[f"flux_{BAND_R}"])
    np.testing.assert_array_equal(mag_p["hlr"], cat["hlr"])

    # Derived magnification ratio ~ 1 + 2 * dkappa = 1.02 for small kappa/gamma.
    mu_ratio = mag_p.magnification()[extragal] / cat.magnification()[extragal]
    assert np.all((mu_ratio > 1.015) & (mu_ratio < 1.026))
    np.testing.assert_array_equal(mag_p.magnification()[stars], cat.magnification()[stars])

    # Optional radial position dilation leaves stars fixed and records prelensed coords.
    mag_pos = cat.with_magnification(+0.01, magnify_positions=True, tangent_center=center)
    np.testing.assert_array_equal(mag_pos["prelensed_ra"], cat["ra"])
    np.testing.assert_array_equal(mag_pos["ra"][stars], cat["ra"][stars])
    dist_before = np.hypot(cat["ra"][extragal] - center[0], cat["dec"][extragal] - center[1])
    dist_after = np.hypot(mag_pos["ra"][extragal] - center[0], mag_pos["dec"][extragal] - center[1])
    np.testing.assert_allclose(dist_after / dist_before, 1.0 / 0.99, rtol=2e-3)


def test_truth_catalog_refuses_missing_or_bad_metadata(tmp_path: Path) -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")

    bare_path = tmp_path / "bare.parquet"
    pq.write_table(cat.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        TruthCatalog.read_parquet(bare_path)

    bad_meta = {
        CONVENTIONS_META_KEY: (
            b'{"schema_version": 1, "catalog_type": "truth", "spin2": "BAD", '
            b'"ellipticity_type": "shear", "reddening": "extincted", "bands": ["cfis_megacam_r"]}'
        )
    }
    bad_path = tmp_path / "bad_enum.parquet"
    pq.write_table(cat.table.replace_schema_metadata(bad_meta), bad_path)
    with pytest.raises(ValueError, match="Invalid convention enum value"):
        TruthCatalog.read_parquet(bad_path)

    with pytest.raises(ValueError, match="Expected catalog_type='measured'"):
        MeasuredCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")


def test_truth_catalog_refuses_float32_coordinates_and_unpaired_prelensed() -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    cols = {name: cat[name] for name in cat.column_names}
    cols["ra"] = cols["ra"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        TruthCatalog.from_arrays(cols, metadata=cat.metadata)

    cols_unpaired = {name: cat[name] for name in cat.column_names}
    cols_unpaired["prelensed_ra"] = cat["ra"]
    with pytest.raises(ValueError, match="must be present together"):
        TruthCatalog.from_arrays(cols_unpaired, metadata=cat.metadata)


def test_measured_catalog_roundtrip_metadetect_and_missing_metadata(tmp_path: Path) -> None:
    truth = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    meas = _make_measured_catalog(truth, with_metadetect=True)
    assert "sp_tile_id" in meas.extra_columns
    assert "r11" in meas.extra_columns
    assert meas.flux_err_matrix().shape == (500, 1)
    assert meas.metadata.detection_bands == (BAND_R,)
    assert meas.metadata.adapter_version == "shapepipe-v2.0"

    out_path = tmp_path / "measured.parquet"
    meas.write_parquet(out_path)
    reloaded = MeasuredCatalog.read_parquet(out_path)
    assert reloaded.metadata == meas.metadata
    assert reloaded.table.equals(meas.table)

    jax_e = reloaded.to_jax(["e1", "e2", "hlr_obs", "snr", "r11"])
    assert jax_e["hlr_obs"].shape == (500,)

    # Invalid mdet_step value is refused.
    bad_cols = {name: meas[name] for name in meas.column_names}
    bad_cols["mdet_step"] = ["bad_step"] * len(meas)
    with pytest.raises(ValueError, match="Invalid mdet_step"):
        MeasuredCatalog.from_arrays(bad_cols, metadata=meas.metadata)

    # float32 ra_noshear is refused.
    bad_ra = {name: meas[name] for name in meas.column_names}
    bad_ra["ra_noshear"] = bad_ra["ra_noshear"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        MeasuredCatalog.from_arrays(bad_ra, metadata=meas.metadata)

    bare_path = tmp_path / "measured_bare.parquet"
    pq.write_table(meas.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        MeasuredCatalog.read_parquet(bare_path)


def test_matched_table_outer_join_flags_and_roundtrip(tmp_path: Path) -> None:
    truth = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    n = 10
    detected = np.array([True, True, False, True, False, True, False, True, True, False])
    injected = np.array([True, True, True, True, False, True, False, True, True, True])
    inj_flag = np.array(
        [
            InjectionFlag.NONE,
            InjectionFlag.NONE,
            InjectionFlag.NONE,
            InjectionFlag.SATURATED,
            InjectionFlag.FFT_SIZE_ERROR,
            InjectionFlag.NONE,
            InjectionFlag.WCS_FOLD_ERROR | InjectionFlag.EDGE_BUFFER,
            InjectionFlag.NONE,
            InjectionFlag.NONE,
            InjectionFlag.ZERO_FLUX,
        ],
        dtype=np.uint32,
    )
    matched = MatchedTable.from_arrays(
        {
            "object_id": truth["object_id"][:n],
            "meas_id": np.where(detected, np.arange(100, 100 + n, dtype=np.int64), -1),
            "detected": detected,
            "injected": injected,
            "injection_flag": inj_flag,
            "match_sep": np.where(detected, 0.08, np.nan).astype(np.float32),
            "is_good_match": detected,
            "is_nearest_neighbor": detected,
            "is_unique_truth_entry": np.ones(n, dtype=np.bool_),
            "group_id": np.array([-1, 0, 0, -1, -1, 1, -1, 1, -1, -1], dtype=np.int64),
            "n_input_group": np.array([1, 2, 2, 1, 1, 2, 1, 2, 1, 1], dtype=np.int32),
            "n_detec_group": np.array([1, 1, 1, 1, 0, 2, 0, 2, 1, 0], dtype=np.int32),
            "blend_flag": np.array(
                [
                    BlendFlag.ISOLATED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.MERGED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.MERGED,
                    BlendFlag.ISOLATED,
                    BlendFlag.ISOLATED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.BLENDED_DETECTION,
                    BlendFlag.ISOLATED,
                    BlendFlag.BLENDED_INPUT | BlendFlag.BLENDED_DETECTION,
                    BlendFlag.ISOLATED,
                    BlendFlag.ISOLATED,
                ],
                dtype=np.uint8,
            ),
            "has_real_within_1p5": np.array([False, True, True, False, False, False, False, True, False, False]),
            "match_flag_1p5": np.array(
                [
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                    BaselineMatchFlag.INJECTED_DOMINATES,
                    BaselineMatchFlag.REAL_DOMINATES,
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                    BaselineMatchFlag.REAL_NAN_APERTURE,
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                    BaselineMatchFlag.NO_REAL_NEIGHBOR,
                ],
                dtype=np.uint8,
            ),
            "inj_weight": truth["inj_weight"][:n],
        },
        metadata=truth.metadata,
    )
    assert len(matched) == n
    assert "inj_weight" in matched.extra_columns
    assert int(matched["injection_flag"][4]) == int(InjectionFlag.FFT_SIZE_ERROR)
    assert int(matched["match_flag_1p5"][7]) == int(BaselineMatchFlag.REAL_NAN_APERTURE)

    out_path = tmp_path / "matched.parquet"
    matched.write_parquet(out_path)
    reloaded = MatchedTable.read_parquet(out_path)
    assert reloaded.metadata == matched.metadata
    assert reloaded.column_names == matched.column_names
    for col in matched.column_names:
        np.testing.assert_array_equal(reloaded[col], matched[col])

    bare_path = tmp_path / "matched_bare.parquet"
    pq.write_table(matched.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        MatchedTable.read_parquet(bare_path)


def test_one_tile_exposure_fixture_roundtrip_query_and_metadata(tmp_path: Path) -> None:
    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    assert len(exp) == 3
    assert exp.metadata.spin2 is Spin2Convention.IAU
    assert exp.metadata.survey == "unions_cfis"
    assert exp.metadata.seed_manifest is not None
    assert exp["ra_min"].dtype == np.float64
    assert np.all(exp["saturation_adu"] == 32600.0)
    assert np.all(exp["trim_offset_x"] == -32.0)
    assert np.all(exp["gain"] > 1.5)
    assert np.all(exp["blank_sky_var_ratio"] == 1.0)
    assert "amp_gains" in exp.column_names

    out_path = tmp_path / "exposures_roundtrip.parquet"
    exp.write_parquet(out_path)
    reloaded = ExposureTable.read_parquet(out_path)
    assert reloaded.metadata == exp.metadata
    assert reloaded.table.equals(exp.table)

    hits = reloaded.query(253.25, 24.85, band=BAND_R)
    assert len(hits) == 3
    assert hits.metadata == exp.metadata
    assert len(reloaded.query(253.25, 24.85, band="hsc_z")) == 0
    assert len(reloaded.query(10.0, -30.0, band=BAND_R)) == 0

    # Refuses exposure Parquet file whose convention metadata is stripped.
    bare_path = tmp_path / "exposures_bare.parquet"
    pq.write_table(exp.table.replace_schema_metadata({}), bare_path)
    with pytest.raises(ValueError, match="Missing required Parquet convention metadata"):
        ExposureTable.read_parquet(bare_path)


def test_exposure_table_ra_wraparound_query() -> None:
    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    cols = {
        name: exp.table[name].to_pylist()[:1] if name == "amp_gains" else exp[name][:1]
        for name in exp.column_names
    }
    cols["ra_min"] = np.array([359.8], dtype=np.float64)
    cols["ra_max"] = np.array([0.2], dtype=np.float64)
    wrapped = ExposureTable.from_columns(cols, metadata=exp.metadata)
    assert len(wrapped.query(359.95, 24.8, band=BAND_R)) == 1
    assert len(wrapped.query(0.05, 24.8, band=BAND_R)) == 1
    assert len(wrapped.query(180.0, 24.8, band=BAND_R)) == 0


def test_psf_noise_masks_and_survey_conditions_protocols() -> None:
    # Noise ordering & injection mask invariants.
    real_noise = NoiseMetadata(
        background_mode=BackgroundMode.REAL,
        noise_order=NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND,
        noise_cancellation=NoiseCancellation.COMMON,
        update_variance_plane=True,
    )
    assert real_noise.update_variance_plane is True
    with pytest.raises(ValueError, match="RENDER_POISSON_THEN_ADD_BACKGROUND"):
        NoiseMetadata(
            background_mode=BackgroundMode.REAL,
            noise_order=NoiseOrder.RENDER_THEN_ADD_SYNTHETIC_NOISE,
        )
    with pytest.raises(ValueError, match="synthetic-background"):
        NoiseMetadata(
            background_mode=BackgroundMode.REAL,
            noise_order=NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND,
            noise_cancellation=NoiseCancellation.INVERT,
        )
    synth_noise = NoiseMetadata(
        background_mode=BackgroundMode.SYNTHETIC,
        noise_order=NoiseOrder.RENDER_THEN_ADD_SYNTHETIC_NOISE,
        noise_cancellation=NoiseCancellation.INVERT,
        blank_sky_var_ratio=1.08,
        noise_corr=np.eye(3, dtype=np.float32),
    )
    assert synth_noise.noise_cancellation is NoiseCancellation.INVERT
    assert int(InjectionMask.INJECTED | InjectionMask.INJECTED_CORE) == 3

    # PsfStamp enforces includes_pixel draw_method and TRUE_CENTER stamp origin.
    emp_stamp = PsfStamp(image=np.ones((5, 5), dtype=np.float32) / 25.0, pixel_scale=0.187)
    assert emp_stamp.includes_pixel is True
    assert emp_stamp.stamp_origin is StampOrigin.TRUE_CENTER
    assert emp_stamp.interpolant == "lanczos15"
    assert emp_stamp.draw_method == "no_pixel"

    phys_stamp = PsfStamp(
        image=np.ones((5, 5), dtype=np.float32) / 25.0,
        pixel_scale=0.187,
        includes_pixel=False,
    )
    assert phys_stamp.draw_method == "auto"

    with pytest.raises(ValueError, match="TRUE_CENTER"):
        PsfStamp(
            image=np.ones((5, 5), dtype=np.float32),
            pixel_scale=0.187,
            stamp_origin="pixel_center",  # type: ignore[arg-type]
        )

    @dataclass(frozen=True)
    class ConstantPsf:
        includes_pixel: bool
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
            return PsfStamp(
                image=np.ones((5, 5), dtype=np.float32) / 25.0,
                pixel_scale=0.187,
                includes_pixel=self.includes_pixel,
                stamp_origin=self.stamp_origin,
                interpolant=self.interpolant,
                offset=(0.1, -0.2) if render_mode is RenderMode.POSITION else (0.0, 0.0),
            )

    @dataclass(frozen=True)
    class MockSky:
        spin2: Spin2Convention
        footprint_mask: np.ndarray

        def query(
            self,
            ra: np.ndarray | jax.Array,
            dec: np.ndarray | jax.Array,
            fields: Sequence[str],
        ) -> dict[str, np.ndarray | jax.Array]:
            n = np.asarray(ra).shape[0]
            return {f: np.ones(n, dtype=np.float32) for f in fields}

    @dataclass(frozen=True)
    class MockConditions:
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
        ) -> dict[str, np.ndarray | jax.Array]:
            assert self.sky is not None
            return self.sky.query(ra, dec, fields)

        def query_exposures(
            self,
            ra: np.ndarray,
            dec: np.ndarray,
            *,
            band: str | None = None,
        ) -> ExposureTable:
            assert self.exposures is not None
            return self.exposures.query(ra, dec, band=band)

    psf_true = ConstantPsf(includes_pixel=False)
    psf_model = ConstantPsf(
        includes_pixel=True,
        color_bounds={"gi": (0.0, 3.5)},
        apodize_params=(1.5, 4.0),
        calib_flux_radius=2.0,
    )
    assert isinstance(psf_true, PsfField)
    assert isinstance(psf_model, PsfField)

    nside = 8
    npix = sht.nside2npix(nside)
    cmb_cond = CmbLensingConditions(
        footprint_mask=np.ones(npix, dtype=np.float64),
        noise_mask=np.ones(npix, dtype=np.float64) * 0.5,
        response_ell=np.ones(3 * nside, dtype=np.float64),
        filter_ell=np.ones(3 * nside, dtype=np.float64),
        noise_cl=np.full(3 * nside, 1e-8, dtype=np.float64),
        nside=nside,
        lmax=3 * nside - 1,
    )
    # CmbLensingConditions plugs straight into narcissus.cmb.observe_cmb.
    obs_map = cmb.observe_cmb(
        jnp.zeros(npix, dtype=jnp.float64),
        key=jax.random.PRNGKey(0),
        **cmb_cond.observe_kwargs(),
    )
    assert obs_map.shape == (npix,)

    exp = ExposureTable.read_parquet(FIXTURE_DIR / "exposure_table.parquet")
    inst = InstrumentConfig(
        name="megacam",
        pixel_scale=0.187,
        bands=(BAND_R,),
        detection_bands=(BAND_R,),
        edge_buffer_px=250,
        saturation_adu=32600.0,
        gain_default=1.6,
    )
    sky = MockSky(spin2=Spin2Convention.IAU, footprint_mask=np.ones(12, dtype=np.float32))
    assert isinstance(sky, SkyConditions)

    cond = MockConditions(
        spin2=Spin2Convention.IAU,
        instrument=inst,
        sky=sky,
        exposures=exp,
        psf_true=psf_true,
        psf_model=psf_model,
        cmb_lensing=cmb_cond,
    )
    assert isinstance(cond, SurveyConditions)
    assert cond.psf_true is not cond.psf_model

    stamp_pos = cond.psf_true.eval(
        253.25, 24.85, exp_id=2410001, ccd_id=12, band=BAND_R, render_mode=RenderMode.POSITION
    )
    stamp_cen = cond.psf_model.eval(
        253.25,
        24.85,
        exp_id=2410001,
        ccd_id=12,
        band=BAND_R,
        color={"gi": 1.2},
        render_mode=RenderMode.CENTRED,
    )
    assert stamp_pos.draw_method == "auto"
    assert stamp_cen.draw_method == "no_pixel"
    assert stamp_pos.offset == (0.1, -0.2)
    assert stamp_cen.offset == (0.0, 0.0)
    assert len(cond.query_exposures(np.array([253.25]), np.array([24.85]), band=BAND_R)) == 3


def test_sky_fields_pytree_grid_and_pixel_window() -> None:
    lmax = 8
    nalm = sht.nalm(lmax)
    fields = SkyFields(
        z_eff=jnp.array([0.2, 0.5, 0.8]),
        lmax=lmax,
        w_lens=jnp.array([0.25, 0.30, 0.35]),
        delta_alm=jnp.ones((3, nalm), dtype=jnp.complex64),
        kappa_alm=jnp.ones((3, nalm), dtype=jnp.complex64) * 0.1,
        gamma_alm=jnp.zeros((3, 2, nalm), dtype=jnp.complex64),
        kappa_cmb_alm=jnp.ones((nalm,), dtype=jnp.complex64) * 0.05,
        spin2=Spin2Convention.HEALPIX,
        grid=GridType.GL,
        pixel_window=None,
    )

    @jax.jit
    def loss(sf: SkyFields) -> jax.Array:
        return (
            jnp.sum(jnp.abs(sf.kappa_alm) ** 2)
            + jnp.sum(jnp.abs(sf.kappa_cmb_alm) ** 2)
            + jnp.sum(sf.w_lens**2)
        )

    grad_sf = jax.grad(loss)(fields)
    assert isinstance(grad_sf, SkyFields)
    assert grad_sf.lmax == lmax
    assert grad_sf.grid is GridType.GL
    assert grad_sf.spin2 is Spin2Convention.HEALPIX
    assert grad_sf.pixel_window is None
    assert grad_sf.kappa_alm.shape == (3, nalm)
    assert grad_sf.w_lens.shape == (3,)

    # tree_map with non-array leaves (like shapes) must not crash __post_init__.
    shapes = jax.tree_util.tree_map(lambda x: x.shape, fields)
    assert shapes.z_eff == (3,)

    # GL grid forbids attaching a HEALPix PixelWindow.
    with pytest.raises(ValueError, match="Gauss-Legendre"):
        SkyFields(
            z_eff=jnp.array([0.5]),
            lmax=lmax,
            grid=GridType.GL,
            pixel_window=PixelWindow(nside=64, spin=0),
        )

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


def test_transfer_function_protocol_baseline_grad_and_json_roundtrip(tmp_path: Path) -> None:
    cat = TruthCatalog.read_parquet(FIXTURE_DIR / "truth_catalog.parquet")
    tf = ParametricTransferBaseline(
        spin2=Spin2Convention.IAU,
        ellipticity_type=EllipticityType.SHEAR,
        bands=(BAND_R,),
        detection_bands=(BAND_R,),
        local_blend_mode=LocalBlendMode.KDTREE_5ARCSEC,
        shear_response=ShearResponseParams(
            m=jnp.asarray(-0.015, dtype=jnp.float32),
            c1=jnp.asarray(0.001, dtype=jnp.float32),
            c2=jnp.asarray(-0.0005, dtype=jnp.float32),
            alpha_psf=jnp.asarray(0.03, dtype=jnp.float32),
            shape_noise_sigma=jnp.asarray(0.26, dtype=jnp.float32),
            spin2=Spin2Convention.IAU,
            c_sample=jnp.asarray(1.4, dtype=jnp.float32),
        ),
        pdet_blend_slope=0.5,
    )
    assert isinstance(tf, TransferFunction)

    truth_jax = cat.to_jax([f"flux_{BAND_R}", "hlr", "gamma1", "gamma2", "kappa", "weight"])
    n = len(cat)
    sky_cond = {
        "seeing_fwhm": jnp.full((n,), 0.70, dtype=jnp.float32),
        "psf_e1": jnp.full((n,), 0.01, dtype=jnp.float32),
        "psf_e2": jnp.full((n,), -0.01, dtype=jnp.float32),
    }
    blend = LocalBlendFeatures(
        neighbor_sb=jnp.full((n,), 0.2, dtype=jnp.float32),
        d1_arcsec=jnp.full((n,), 2.5, dtype=jnp.float32),
        flux_ratio_1=jnp.full((n,), 0.1, dtype=jnp.float32),
        d2_arcsec=jnp.full((n,), 4.2, dtype=jnp.float32),
        flux_ratio_2=jnp.full((n,), 0.05, dtype=jnp.float32),
    )

    # Differentiable EXPECTED_WEIGHT path matches central finite differences.
    def expected_shear_signal(gamma1: jax.Array, neighbor_sb: jax.Array) -> jax.Array:
        t = {**truth_jax, "gamma1": gamma1}
        b = LocalBlendFeatures(
            neighbor_sb=neighbor_sb,
            d1_arcsec=blend.d1_arcsec,
            flux_ratio_1=blend.flux_ratio_1,
            d2_arcsec=blend.d2_arcsec,
            flux_ratio_2=blend.flux_ratio_2,
        )
        out = tf.apply(t, sky_cond, local_blend=b, detection_mode=DetectionMode.EXPECTED_WEIGHT)
        assert isinstance(out, TransferOutput)
        assert out.detected is None
        return jnp.sum(out.weight * out.e1)

    g_gamma1, g_sb = jax.grad(expected_shear_signal, argnums=(0, 1))(
        truth_jax["gamma1"], blend.neighbor_sb
    )
    assert jnp.all(jnp.isfinite(g_gamma1))
    assert jnp.all(jnp.isfinite(g_sb))
    eps = 1e-3
    fd_0 = (
        expected_shear_signal(truth_jax["gamma1"].at[0].add(eps), blend.neighbor_sb)
        - expected_shear_signal(truth_jax["gamma1"].at[0].add(-eps), blend.neighbor_sb)
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(g_gamma1[0]), float(fd_0), rtol=1e-3, atol=1e-5)

    # BERNOULLI mode requires explicit key and returns boolean detections.
    with pytest.raises(ValueError, match="key"):
        tf.apply(truth_jax, sky_cond, detection_mode=DetectionMode.BERNOULLI)
    out_bern = tf.apply(
        truth_jax,
        sky_cond,
        key=jax.random.PRNGKey(123),
        local_blend=blend,
        detection_mode=DetectionMode.BERNOULLI,
    )
    assert out_bern.detected is not None
    assert out_bern.detected.dtype == jnp.bool_
    assert out_bern.flux.shape == (n, 1)

    # Pickle-free JSON save/load roundtrip and refusal of missing convention metadata.
    tf_path = tmp_path / "transfer.json"
    tf.save(tf_path)
    reloaded = ParametricTransferBaseline.load(tf_path)
    assert reloaded.spin2 is tf.spin2
    assert reloaded.bands == tf.bands
    assert reloaded.local_blend_mode is tf.local_blend_mode
    np.testing.assert_allclose(reloaded.shear_response.m, tf.shear_response.m)
    np.testing.assert_allclose(reloaded.shear_response.c_sample, tf.shear_response.c_sample)

    bad_tf = tmp_path / "bad_transfer.json"
    bad_tf.write_text('{"model_kind": "parametric_baseline"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Missing required transfer-function metadata"):
        ParametricTransferBaseline.load(bad_tf)
