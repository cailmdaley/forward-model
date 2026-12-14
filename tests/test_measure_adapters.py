"""Unit tests for `metadetect`, `Tractor`, and `genshear` measurement adapters."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from narcissus.contracts import EllipticityType, MeasuredCatalog, Spin2Convention
from narcissus.measure import (
    GenshearConfig,
    MetadetectConfig,
    TractorConfig,
    build_metadetect_config,
    genshear_estimate_to_measured_catalog,
    metadetect_results_to_measured_catalog,
    psf_matched_detect,
    tractor_sources_to_measured_catalog,
)


def test_metadetect_config_and_catalog_conversion(tmp_path: Path):
    cfg = MetadetectConfig(band="cfis_megacam_r", zeropoint=30.0, box_size=64)
    raw_cfg = build_metadetect_config(cfg)
    assert raw_cfg["metacal"]["step"] == 0.01
    assert raw_cfg["meds"]["max_box_size"] == 64

    dtype = np.dtype(
        [
            ("sx_col", "f8"),
            ("sx_row", "f8"),
            ("sx_col_noshear", "f8"),
            ("sx_row_noshear", "f8"),
            ("wmom_g", "f8", (2,)),
            ("wmom_T", "f8"),
            ("wmom_band_flux", "f8", (1,)),
            ("wmom_band_flux_err", "f8", (1,)),
            ("wmom_s2n", "f8"),
            ("wmom_flags", "i4"),
            ("mfrac", "f4"),
            ("psfrec_g", "f8", (2,)),
            ("psfrec_T", "f8"),
        ]
    )
    results = {}
    for step in ("noshear", "1p", "1m", "2p", "2m"):
        arr = np.zeros(2, dtype=dtype)
        arr["sx_col"] = [10.0, 20.0]
        arr["sx_row"] = [15.0, 25.0]
        arr["sx_col_noshear"] = [10.0, 20.0]
        arr["sx_row_noshear"] = [15.0, 25.0]
        arr["wmom_g"] = [[0.1, -0.05], [-0.02, 0.03]]
        arr["wmom_T"] = [0.5, 0.8]
        arr["wmom_band_flux"] = [[1000.0], [2000.0]]  # ZP=30 -> 1.0, 2.0 nmgy
        arr["wmom_band_flux_err"] = [[50.0], [100.0]]
        arr["wmom_s2n"] = [20.0, 20.0]
        arr["mfrac"] = [0.0, 0.05]
        arr["psfrec_g"] = [[0.01, -0.01], [0.01, -0.01]]
        arr["psfrec_T"] = [0.3, 0.3]
        results[step] = arr

    cat = metadetect_results_to_measured_catalog(
        results, band="cfis_megacam_r", zeropoint=30.0, ra0_deg=150.0, dec0_deg=30.0
    )
    assert isinstance(cat, MeasuredCatalog)
    assert len(cat) == 10
    assert cat["ra"].dtype == np.float64
    assert cat["ra_noshear"].dtype == np.float64
    assert set(cat["mdet_step"]) == {"noshear", "1p", "1m", "2p", "2m"}
    np.testing.assert_allclose(cat["flux_cfis_megacam_r"][:2], [1.0, 2.0], rtol=1e-5)

    pq_path = tmp_path / "mdet.parquet"
    cat.write_parquet(pq_path)
    reloaded = MeasuredCatalog.read_parquet(pq_path)
    assert len(reloaded) == 10

    empty_cat = metadetect_results_to_measured_catalog({}, band="cfis_megacam_r")
    assert len(empty_cat) == 0


def test_tractor_sources_to_measured_catalog(tmp_path: Path):
    cfg = TractorConfig(bands=("g", "r"))
    sources = [
        {
            "ra": 150.1,
            "dec": 2.05,
            "fluxes": {"g": 5.0, "r": 12.0},
            "flux_ivars": {"g": 4.0, "r": 16.0},
            "e1": 0.2,
            "e2": -0.1,
            "shape_r": 0.8,
            "sersic_n": 1.0,
            "model_type": "EXP",
            "flags": 0,
        },
        {
            "ra": 150.2,
            "dec": 2.06,
            "flux_g": 2.0,
            "flux_err_g": 0.5,
            "flux_r": 3.0,
            "flux_err_r": 0.5,
            "e1": 0.0,
            "e2": 0.0,
            "model_type": "PSF",
        },
    ]
    cat = tractor_sources_to_measured_catalog(sources, bands=cfg.bands)
    assert isinstance(cat, MeasuredCatalog)
    assert len(cat) == 2
    assert cat.metadata.ellipticity_type is EllipticityType.SHEAR
    assert cat.metadata.spin2 is Spin2Convention.IAU
    assert cat["ra"].dtype == np.float64
    np.testing.assert_allclose(cat["flux_r"], [12.0, 3.0], rtol=1e-6)
    np.testing.assert_allclose(cat["flux_err_r"], [0.25, 0.5], rtol=1e-6)
    # Circularized hlr_obs < semi-major shape_r for elliptical galaxy.
    assert 0.0 < cat["hlr_obs"][0] < 0.8
    assert cat["hlr_obs"][1] == 0.0

    pq_path = tmp_path / "tractor.parquet"
    cat.write_parquet(pq_path)
    assert len(MeasuredCatalog.read_parquet(pq_path)) == 2


def test_genshear_conversion_and_psf_matched_detect():
    cfg = GenshearConfig(band="cfis_megacam_r")
    est = SimpleNamespace(
        e=np.array([[0.12, -0.04], [-0.08, 0.09]]),
        Rw=np.array([[[0.85, 0.01], [-0.02, 0.83]], [[0.79, 0.0], [0.0, 0.80]]]),
        w=np.array([0.95, 0.88]),
        flags=np.array([0, 0]),
        extra={"lnsnr": np.log(np.array([25.0, 40.0]))},
    )
    cat = genshear_estimate_to_measured_catalog(
        est,
        ra_deg=np.array([150.0, 150.1], dtype=np.float64),
        dec_deg=np.array([30.0, 30.1], dtype=np.float64),
        band=cfg.band,
    )
    assert len(cat) == 2
    np.testing.assert_allclose(cat["r11"], [0.85, 0.79], rtol=1e-5)
    np.testing.assert_allclose(cat["r22"], [0.83, 0.80], rtol=1e-5)
    np.testing.assert_allclose(cat["snr"], [25.0, 40.0], rtol=1e-5)
    assert "r12" in cat.extra_columns and "r21" in cat.extra_columns

    # PSF-matched detection on a synthetic 2-source image.
    yy, xx = np.mgrid[:15, :15]
    psf = np.exp(-0.5 * ((xx - 7.0) ** 2 + (yy - 7.0) ** 2) / (1.8**2))
    psf /= psf.sum()

    img = np.zeros((64, 64), dtype=np.float64)
    img[13:28, 18:33] += 100.0 * psf  # peak at (x=25, y=20)
    img[38:53, 38:53] += 60.0 * psf   # peak at (x=45, y=45)
    det = psf_matched_detect(img, psf, noise_var=1.0, threshold_sigma=5.0, min_sep_px=4)
    assert len(det["x"]) == 2
    assert (det["x"][0], det["y"][0]) == (25.0, 20.0)
    assert (det["x"][1], det["y"][1]) == (45.0, 45.0)
    np.testing.assert_allclose(det["flux"], [100.0, 60.0], rtol=1e-3)


def test_run_genshear_calls_genshear_api(monkeypatch):
    """Regression test: `run_genshear` must import `Config` and `measure` from `genshear.api`."""
    import sys
    from types import ModuleType
    from narcissus.measure import run_genshear

    called: dict[str, object] = {}

    class _FakeConfig:
        def __init__(self, **kwargs):
            called["config_kwargs"] = kwargs

    def _fake_measure(batch, cfg):
        called["batch"] = batch
        return SimpleNamespace(
            e=np.array([[0.05, -0.02]]),
            Rw=np.array([[[0.8, 0.0], [0.0, 0.8]]]),
            w=np.array([1.0]),
            flags=np.array([0]),
            extra={"lnsnr": np.log(np.array([30.0]))},
        )

    fake_pkg = ModuleType("genshear")
    fake_api = ModuleType("genshear.api")
    fake_api.Config = _FakeConfig
    fake_api.measure = _fake_measure
    monkeypatch.setitem(sys.modules, "genshear", fake_pkg)
    monkeypatch.setitem(sys.modules, "genshear.api", fake_api)

    cat = run_genshear(
        batch="dummy_batch",
        ra_deg=np.array([150.0], dtype=np.float64),
        dec_deg=np.array([30.0], dtype=np.float64),
        config=GenshearConfig(estimator="moments", band="cfis_megacam_r"),
    )
    assert called["batch"] == "dummy_batch"
    assert called["config_kwargs"]["estimator"] == "moments"
    assert len(cat) == 1
    np.testing.assert_allclose(cat["r11"], [0.8], rtol=1e-5)


def test_tractor_config_lazy_exports_and_string_enums():
    """Regression test: `fit_tractor_stamp` is exported and string enums convert cleanly."""
    from narcissus.measure import fit_tractor_stamp

    assert callable(fit_tractor_stamp)
    cat = tractor_sources_to_measured_catalog(
        [{"ra": 200.0, "dec": 50.0, "fluxes": {"r": 4.0}, "flux_ivars": {"r": 16.0}}],
        bands=("r",),
        spin2="IAU",
        reddening="extincted",
    )
    assert cat.metadata.spin2 is Spin2Convention.IAU
    assert len(cat) == 1
    np.testing.assert_allclose(cat["flux_err_r"], [0.25], rtol=1e-6)
