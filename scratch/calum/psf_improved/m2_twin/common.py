"""M2 on the river's g2c25 twin: paths, catalogue pre-cut, PSFEx evaluation (copied from
psf_lead/neon_genshear/common.py, which mirrors ShapePipe psfex_interp.native_psf_stamps)."""
from __future__ import annotations

import io
import os
import sys
import tarfile
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import FITSFixedWarning

warnings.simplefilter("ignore", FITSFixedWarning)

HERE = Path(os.path.dirname(os.path.abspath(__file__)))
# genshear pinned at ab77986 (git archive of /scratch/cmurray/mdet/wt), ahead of the venv's editable install
GENSHEAR_REPO = str(HERE / "genshear_ab77986")
if GENSHEAR_REPO not in sys.path:
    sys.path.insert(0, GENSHEAR_REPO)

TWIN = Path("/scratch/cmurray/psf_improved/twin/g2c25")
SIMS_DIR = TWIN / "sims"
SHARED = SIMS_DIR / "skills_river1_shared"
SCRATCH_OUT = Path("/scratch/cmurray/psf_improved/m2_twin")
PROJ_OUT = HERE / "out"

SIMS = ["1z2z", "1p2z", "1m2z", "1z2p", "1z2m"]
ARMS = ["released", "stamp"]
G_IN = 0.025
TILES = [f"{x}.{y}" for x in range(251, 256) for y in range(244, 249)]
N_CCD = 40
STAMP_SIZE = 75
PSF_NATIVE_SIZE = 51
STAR_THRESH = 22
CHI2_THRESH = 2.0

SIZE_CUTS = (0.707, 0.5, 0.4, 0.3)
SNR_LO, SNR_HI, SIZE_HI = 10.0, 500.0, 9.0


def simname(sim: str) -> str:
    return f"{sim}_skills_river1"


def final_cat(arm: str, sim: str) -> Path:
    return TWIN / arm / simname(sim) / "sp_products" / f"final_cat_{simname(sim)}.hdf5"


def psf_tar(arm: str, sim: str, expnum: str) -> Path:
    return TWIN / arm / simname(sim) / "sp_products" / "exp" / expnum[:2] / expnum / "psf" / f"{expnum}.tar"


def exp_image(sim: str, expnum: str, kind: str = "image") -> Path:
    if kind == "image":
        return SIMS_DIR / simname(sim) / "images" / "SP_exp" / f"simu_image-{expnum}.fits"
    return SHARED / "SP_exp" / f"simu_{kind}-{expnum}.fits"      # weight, flag: shared by all sims


def list_exposures() -> list[str]:
    return sorted(p.name.split("-")[1].split(".")[0] for p in (SHARED / "SP_exp").glob("simu_flag-*.fits"))


def tile_centre(tile: str) -> tuple[float, float]:
    tx, ty = int(tile.split(".")[0]), int(tile.split(".")[1])
    dec0 = ty / 2.0 - 90.0
    return tx / 2.0 / np.cos(np.radians(dec0)), dec0


def overlap_keep(tile: str, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """sp_validation galaxy.classification_galaxy_overlap_ra_dec with tiles = the 25 g2c25 tiles:
    Dec within the tile, RA on this tile's side of the midpoint to each neighbour IN the field."""
    tx, ty = int(tile.split(".")[0]), int(tile.split(".")[1])
    ra0, dec0 = tile_centre(tile)
    lo, hi = -1.0, 370.0
    if f"{tx - 1}.{ty}" in TILES:
        lo = 0.5 * (ra0 + tile_centre(f"{tx - 1}.{ty}")[0])
    if f"{tx + 1}.{ty}" in TILES:
        hi = 0.5 * (ra0 + tile_centre(f"{tx + 1}.{ty}")[0])
    return (ra >= lo) & (ra < hi) & (dec >= dec0 - 0.25) & (dec < dec0 + 0.25)


def pre_mask(tile: str, d: np.ndarray) -> np.ndarray:
    """mask_v2.0_im_sim cuts that do not involve ngmix: FLAGS (bit 16 ignored) <= 2, overlap, N_EPOCH >= 2,
    15 <= MAG_AUTO <= 30."""
    fl = (d["FLAGS"].astype(np.int64) & ~16) <= 2
    return (overlap_keep(tile, d["XWIN_WORLD"], d["YWIN_WORLD"]) & fl & (d["N_EPOCH"] >= 2)
            & (d["MAG_AUTO"] >= 15.0) & (d["MAG_AUTO"] <= 30.0))


def ngmix_ok(d: np.ndarray) -> np.ndarray:
    """The remaining mask_v2.0_im_sim cuts (ngmix ran and did not fail): the metacal object set."""
    return ((d["NGMIX_MCAL_TYPES_FAIL"] == 0) & (d["NGMIX_N_EPOCH"] >= 1)
            & (d["NGMIX_G1_PSF_ORIG_NOSHEAR"] != -10) & (d["NGMIX_G2_PSF_ORIG_NOSHEAR"] != -10))


def read_psfex(tf: tarfile.TarFile, expnum: str, ccd: int):
    name = f"star_split_ratio_80-{expnum}-{ccd}.psf"
    try:
        member = tf.getmember(name)
    except KeyError:
        return None, None
    with fits.open(io.BytesIO(tf.extractfile(member).read())) as h:
        hd = h[1].header
        basis = np.asarray(h[1].data[0][0], np.float64)
        info = {k: float(hd.get(k, np.nan)) for k in
                ("ACCEPTED", "LOADED", "CHI2", "POLZERO1", "POLSCAL1", "POLZERO2", "POLSCAL2", "POLDEG1", "PSF_SAMP")}
    return basis, info


def psf_ok(basis, info) -> bool:
    return (basis is not None and np.isfinite(info["ACCEPTED"]) and info["ACCEPTED"] >= STAR_THRESH
            and np.isfinite(info["CHI2"]) and info["CHI2"] <= CHI2_THRESH)


def eval_psfex_model(basis, info, x1, y1):
    """PSFEx polynomial at 1-based positions -> (N, n_model, n_model)."""
    if not np.isfinite(info["POLDEG1"]):
        return np.repeat(basis[:1], len(x1), axis=0)
    deg = int(round(info["POLDEG1"]))
    xs = (np.asarray(x1, np.float64) - info["POLZERO1"]) / info["POLSCAL1"]
    ys = (np.asarray(y1, np.float64) - info["POLZERO2"]) / info["POLSCAL2"]
    terms = [xs ** i for i in range(deg + 1)]
    for j in range(1, deg + 1):
        terms += [xs ** i * ys ** j for i in range(deg - j + 1)]
    c = np.stack(terms, axis=1)
    return np.einsum("nk,kij->nij", c, basis[: c.shape[1]])


def _lanczos3(x):
    return np.where(np.abs(x) < 3.0, np.sinc(x) * np.sinc(x / 3.0), 0.0)


def _resample_matrix(n_model, n_native, sampling, offset):
    native = np.arange(n_native) - n_native // 2 - offset
    model_pos = n_model // 2 + native / sampling
    w = _lanczos3(model_pos[:, None] - np.arange(n_model)[None, :])
    return w / w.sum(axis=1, keepdims=True)


def native_psf_stamps(psfs_model, sampling, offsets=None):
    """ShapePipe psfex_interp.native_psf_stamps: (N, n_native, n_native) float32, unit sum.
    offsets (N, 2) = (dx, dy) native px, or None for stamps centred on the central pixel."""
    n_model = psfs_model.shape[-1]
    n_native = int(n_model * sampling) | 1
    if sampling == 1.0 and offsets is None:
        stamps = psfs_model.copy()
    else:
        if offsets is None:
            offsets = np.zeros((len(psfs_model), 2))
        stamps = np.empty((len(psfs_model), n_native, n_native))
        for i, (p, (dx, dy)) in enumerate(zip(psfs_model, offsets)):
            stamps[i] = _resample_matrix(n_model, n_native, sampling, float(dy)) @ p \
                @ _resample_matrix(n_model, n_native, sampling, float(dx)).T
    s = stamps.sum(axis=(-2, -1), keepdims=True)
    return np.where(s > 0, stamps / np.where(s > 0, s, 1.0), 0.0).astype(np.float32)


def fit_size(p: np.ndarray, n: int = PSF_NATIVE_SIZE) -> np.ndarray:
    """Crop or zero-pad (N, k, k) about the central pixel to (N, n, n)."""
    k = p.shape[-1]
    if k == n:
        return p
    if k > n:
        a = (k - n) // 2
        return p[:, a:a + n, a:a + n]
    out = np.zeros(p.shape[:-2] + (n, n), p.dtype)
    a = (n - k) // 2
    out[:, a:a + k, a:a + k] = p
    return out


def load_rms() -> dict:
    """True per-(exposure, CCD) noise rms of the twin (ccds.parquet, raw ADU), cached as npz beside the code."""
    cache = HERE / "ccd_rms.npz"
    z = np.load(cache)
    return {(int(e), int(c)): float(r) for e, c, r in zip(z["exp"], z["ccd"], z["rms"])}
