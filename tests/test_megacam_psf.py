"""Tests and physical validation gates for MegaCam r-band PsfField and UnionsSkyConditions."""

from __future__ import annotations

from pathlib import Path

from astropy.io import fits
import galsim
import numpy as np
import pytest

from narcissus.contracts import (
    BackgroundMode,
    CatalogMetadata,
    EllipticityType,
    ExposureMetadata,
    ExposureTable,
    InstrumentConfig,
    MorphType,
    ObjectType,
    PsfField,
    Reddening,
    RenderMode,
    SkyConditions,
    Spin2Convention,
    TruthCatalog,
)
from narcissus.pixel import inject_arms
from narcissus.surveys import (
    MegaCamPsfConfig,
    MegaCamPsfField,
    PsfExField,
    PsfExModel,
    UnionsTileConditions,
    chromatic_dcr_shear,
    chromatic_size_frac,
    draw_chip_polynomial_noise,
    draw_outlier_exposure_residual,
    same_chip_rho1_variance,
)
from narcissus.surveys.megacam_psf import (
    OUTLIER_TAIL_FRAC,
    RHO1_A,
    RHO1_B,
    estimate_stamp_T_arcsec2,
    eval_chip_polynomial,
)
from narcissus.surveys.unions_conditions import BAND_R


def _make_tan_header(nx: int = 256, ny: int = 256, ra0: float = 150.0, dec0: float = 33.0) -> str:
    scale_deg = 0.187 / 3600.0
    cards = [
        ("NAXIS", 2),
        ("NAXIS1", nx),
        ("NAXIS2", ny),
        ("EQUINOX", 2000.0),
        ("RADESYS", "ICRS"),
        ("CTYPE1", "RA---TAN"),
        ("CUNIT1", "deg"),
        ("CRVAL1", ra0),
        ("CRPIX1", (nx + 1) / 2.0),
        ("CD1_1", -scale_deg),
        ("CD1_2", 0.0),
        ("CTYPE2", "DEC--TAN"),
        ("CUNIT2", "deg"),
        ("CRVAL2", dec0),
        ("CRPIX2", (ny + 1) / 2.0),
        ("CD2_1", 0.0),
        ("CD2_2", scale_deg),
        ("PHOTZP", 30.0),
        ("GAIN", 1.6),
    ]
    return fits.Header(cards).tostring(sep="\n", endcard=False, padding=False)


def _make_subsampled_psfex(
    *,
    fwhm_arcsec: float = 0.65,
    scale_arcsec: float = 0.187,
    psf_samp: float = 0.7,
    n_basis_px: int = 51,
    accepted: int = 35,
) -> PsfExModel:
    analytic = galsim.Moffat(beta=3.5, fwhm=fwhm_arcsec, flux=1.0).shear(g1=0.02, g2=-0.01)
    eff = galsim.Convolve([analytic, galsim.Pixel(scale_arcsec)])
    stamp = eff.drawImage(
        nx=n_basis_px,
        ny=n_basis_px,
        scale=scale_arcsec * psf_samp,
        method="no_pixel",
        dtype=np.float64,
    ).array
    stamp /= stamp.sum()
    return PsfExModel(
        basis=stamp[None, :, :],
        poldeg1=0,
        polzero1=0.0,
        polscal1=1.0,
        polzero2=0.0,
        polscal2=1.0,
        psf_samp=psf_samp,
        accepted=accepted,
        chi2=1.0,
    )


def _make_exposure_table(
    *,
    exp_id: int = 1001,
    ccd_id: int = 0,
    nx: int = 256,
    ny: int = 256,
    airmass: float = 1.35,
    zenith_pa: float = 20.0,
) -> ExposureTable:
    hdr = _make_tan_header(nx=nx, ny=ny)
    return ExposureTable.from_columns(
        {
            "exp_id": np.array([exp_id], dtype=np.int64),
            "ccd_id": np.array([ccd_id], dtype=np.int32),
            "band": [BAND_R],
            "ra_min": np.array([149.9], dtype=np.float64),
            "ra_max": np.array([150.1], dtype=np.float64),
            "dec_min": np.array([32.9], dtype=np.float64),
            "dec_max": np.array([33.1], dtype=np.float64),
            "wcs_header": [hdr],
            "naxis1": np.array([nx], dtype=np.int32),
            "naxis2": np.array([ny], dtype=np.int32),
            "pixel_scale": np.array([0.187], dtype=np.float32),
            "trim_offset_x": np.array([0.0], dtype=np.float32),
            "trim_offset_y": np.array([0.0], dtype=np.float32),
            "zeropoint": np.array([30.0], dtype=np.float32),
            "exptime": np.array([150.0], dtype=np.float32),
            "sky_bg": np.array([100.0], dtype=np.float32),
            "noise_var": np.array([25.0], dtype=np.float32),
            "gain": np.array([1.6], dtype=np.float32),
            "blank_sky_var_ratio": np.array([1.0], dtype=np.float32),
            "saturation_adu": np.array([32600.0], dtype=np.float32),
            "airmass": np.array([airmass], dtype=np.float32),
            "zenith_pa": np.array([zenith_pa], dtype=np.float32),
            "mjd": np.array([60000.0], dtype=np.float64),
            "mask_flags": np.array([0], dtype=np.int32),
            "image_path": [""],
            "weight_path": [""],
            "mask_path": [""],
            "noise_corr_path": [""],
        },
        metadata=ExposureMetadata(survey="unions_cfis"),
    )


def test_position_vs_centred_0p7_stamp() -> None:
    exposures = _make_exposure_table()
    model = _make_subsampled_psfex(psf_samp=0.7, fwhm_arcsec=0.65)
    base = PsfExField(exposures=exposures, models={(1001, 0): model})
    psf = MegaCamPsfField(
        base,
        exposures=exposures,
        config=MegaCamPsfConfig(chromatic=False, dcr=False, chip_noise=False, outlier_tails=False),
    )
    assert isinstance(psf, PsfField)

    # Evaluate at a sub-pixel shifted position (~0.35 px off integer center).
    ra = 150.0 - 0.35 * (0.187 / 3600.0) / np.cos(np.deg2rad(33.0))
    dec = 33.0 + 0.28 * (0.187 / 3600.0)
    st_pos = psf.eval(ra, dec, exp_id=1001, ccd_id=0, render_mode=RenderMode.POSITION)
    st_cen = psf.eval(ra, dec, exp_id=1001, ccd_id=0, render_mode=RenderMode.CENTRED)

    assert np.isclose(st_pos.image.sum(), 1.0, atol=1e-10)
    assert np.isclose(st_cen.image.sum(), 1.0, atol=1e-10)
    assert st_cen.offset == (0.0, 0.0)
    assert abs(st_pos.offset[0]) > 0.1 and abs(st_pos.offset[1]) > 0.1
    assert not np.allclose(st_pos.image, st_cen.image)

    # Centroid of position-rendered stamp matches offset within 0.02 px.
    ny, nx = st_pos.image.shape
    yy, xx = np.mgrid[:ny, :nx]
    cx = float(np.sum(st_pos.image * (xx - nx // 2)))
    cy = float(np.sum(st_pos.image * (yy - ny // 2)))
    assert np.isclose(cx, st_pos.offset[0], atol=0.02)
    assert np.isclose(cy, st_pos.offset[1], atol=0.02)


def test_chromatic_size_and_dcr_physics() -> None:
    assert np.isclose(chromatic_size_frac(z_true=0.20), +0.0035, atol=1e-6)
    assert np.isclose(chromatic_size_frac(z_true=0.65), -0.0055, atol=1e-6)
    assert np.isclose(chromatic_size_frac(g_minus_i=1.74), 0.0, atol=1e-9)
    assert np.isclose(chromatic_size_frac(g_minus_i=2.74), -0.0086, atol=1e-6)

    exposures = _make_exposure_table(airmass=1.4, zenith_pa=0.0)
    model = _make_subsampled_psfex(psf_samp=1.0, fwhm_arcsec=0.70)
    base = PsfExField(exposures=exposures, models={(1001, 0): model})
    psf = MegaCamPsfField(
        base,
        exposures=exposures,
        config=MegaCamPsfConfig(chromatic=True, dcr=True, chip_noise=False, outlier_tails=False),
    )

    st_lowz = psf.eval(150.0, 33.0, exp_id=1001, ccd_id=0, color={"z_true": 0.2})
    st_midz = psf.eval(150.0, 33.0, exp_id=1001, ccd_id=0, color={"z_true": 0.65})
    t_low = estimate_stamp_T_arcsec2(st_lowz.image, st_lowz.pixel_scale)
    t_mid = estimate_stamp_T_arcsec2(st_midz.image, st_midz.pixel_scale)
    # Fractional swing from z=0.2 (+0.35%) to z=0.65 (-0.55%) is ~ -0.90%.
    rel_diff = (t_mid - t_low) / t_low
    assert np.isclose(rel_diff, -0.0090, atol=0.0010)

    # Check DCR shear direction (zenith_pa=0 -> North-South stretch along y -> g1 < 0 in detector frame, g2 ~ 0).
    de1_blue, de2_blue = chromatic_dcr_shear(
        airmass=1.4, zenith_pa_deg=0.0, psf_T_arcsec2=0.18, g_minus_i=0.74
    )
    assert de1_blue < 0.0 and abs(de2_blue) < 1e-12


def test_same_chip_rho1_scaling() -> None:
    rng = np.random.default_rng(123)
    for n_stars in (15, 35, 70):
        expected = same_chip_rho1_variance(n_stars)
        assert np.isclose(expected, RHO1_A + RHO1_B / n_stars)
        # Monte Carlo check across 600 chips evaluated at random chip coordinates.
        sq_vals = []
        for cid in range(600):
            c1, c2 = draw_chip_polynomial_noise(exp_id=5000 + cid, ccd_id=cid % 40, n_stars=n_stars, seed=77)
            x0 = float(rng.uniform(0.0, 2047.0))
            y0 = float(rng.uniform(0.0, 4611.0))
            e1, e2 = eval_chip_polynomial(x0, y0, c1, c2)
            sq_vals.append(e1 * e1 + e2 * e2)
        emp_var = float(np.mean(sq_vals))
        assert np.isclose(emp_var, expected, rtol=0.15)


def test_outlier_exposure_tail_distribution() -> None:
    q2_list = []
    tail_flags = []
    for eid in range(5000):
        de1, de2, _dT, is_out = draw_outlier_exposure_residual(eid, seed=99)
        q2_list.append(de1 * de1 + de2 * de2)
        tail_flags.append(is_out)
    q2 = np.array(q2_list)
    tail = np.array(tail_flags, dtype=bool)
    assert np.isclose(tail.mean(), OUTLIER_TAIL_FRAC, atol=0.01)
    # Tail (~4.6% of exposures) carries ~65-70% of total exposure-level rho_1.
    tail_rho1_share = float(q2[tail].sum() / q2.sum())
    assert 0.55 < tail_rho1_share < 0.80


def test_inject_arms_passes_chromatic_z_true() -> None:
    exposures = _make_exposure_table(nx=128, ny=128, airmass=1.0)
    model = _make_subsampled_psfex(psf_samp=0.7, fwhm_arcsec=0.70)
    base = PsfExField(exposures=exposures, models={(1001, 0): model})
    psf = MegaCamPsfField(
        base,
        exposures=exposures,
        config=MegaCamPsfConfig(
            render_mode=RenderMode.POSITION,
            chromatic=True,
            dcr=False,
            chip_noise=False,
            outlier_tails=False,
        ),
    )
    cond = UnionsTileConditions(
        tile_id="test",
        instrument=InstrumentConfig(name="cfis_megacam", pixel_scale=0.187, bands=(BAND_R,)),
        exposures=exposures,
        psf_true=psf,
        psf_model=psf,
        tile_header=str(exposures["wcs_header"][0]),
        tile_naxis1=128,
        tile_naxis2=128,
        tile_center=(150.0, 33.0),
        exposure_ids=(1001,),
    )
    # Two point sources (different z_true) separated by 30 px: check centroids & sizes.
    ddec = 15.0 * (0.187 / 3600.0)
    truth = TruthCatalog.from_arrays(
        {
            "object_id": np.array([1, 2], dtype=np.int64),
            "object_type": np.array([ObjectType.GALAXY, ObjectType.GALAXY], dtype=np.uint8),
            "ra": np.array([150.0, 150.0], dtype=np.float64),
            "dec": np.array([33.0 - ddec, 33.0 + ddec], dtype=np.float64),
            "z_true": np.array([0.20, 0.65], dtype=np.float32),
            "e1_int": np.zeros(2, dtype=np.float32),
            "e2_int": np.zeros(2, dtype=np.float32),
            "gamma1": np.zeros(2, dtype=np.float32),
            "gamma2": np.zeros(2, dtype=np.float32),
            "kappa": np.zeros(2, dtype=np.float32),
            "weight": np.ones(2, dtype=np.float32),
            "sed_id": np.zeros(2, dtype=np.int32),
            "morph_type": np.array([MorphType.POINT, MorphType.POINT], dtype=np.uint8),
            "hlr": np.zeros(2, dtype=np.float32),
            "sersic_n": np.ones(2, dtype=np.float32),
            "bulge_frac": np.zeros(2, dtype=np.float32),
            "bulge_hlr": np.zeros(2, dtype=np.float32),
            "tomo_bin": np.zeros(2, dtype=np.int16),
            "inj_tier": np.zeros(2, dtype=np.uint8),
            "inj_weight": np.ones(2, dtype=np.float32),
            "pair_id": np.array([1, 2], dtype=np.int64),
            "rot_angle": np.zeros(2, dtype=np.float32),
            f"flux_{BAND_R}": np.array([10.0, 10.0], dtype=np.float32),
        },
        metadata=CatalogMetadata(
            spin2=Spin2Convention.IAU,
            ellipticity_type=EllipticityType.SHEAR,
            reddening=Reddening.EXTINCTED,
            bands=(BAND_R,),
            detection_bands=(BAND_R,),
        ),
    )
    res = inject_arms({"noshear": truth}, cond, bg=BackgroundMode.SYNTHETIC, add_noise=False)
    img = res["noshear"].get_ccd(1001, 0, BAND_R).science
    # Measure HSM adaptive size of the two injected point sources: z=0.65 must be ~0.9% smaller than z=0.20.
    t_low = estimate_stamp_T_arcsec2(img[34:64, 49:79], 0.187)
    t_mid = estimate_stamp_T_arcsec2(img[64:94, 49:79], 0.187)
    rel = (t_mid - t_low) / t_low
    assert np.isclose(rel, -0.0090, atol=0.0015)
