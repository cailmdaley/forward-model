"""HEALPix sky-level observing conditions (`SkyConditions`) for UNIONS 3x2pt mocks.

Implements the `SkyConditions` protocol from `narcissus.contracts.conditions`
over HEALPix maps, including a direct loader for the UNIONS ShapePipe v2.0.0
survey-property and PSF-star residual maps (`maps_v2.0.0.npz`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import healpy as hp
import numpy as np

from narcissus.contracts.conditions import Spin2Convention


@dataclass(frozen=True)
class HealpixSkyConditions:
    """HEALPix sky-map container implementing `narcissus.contracts.SkyConditions`.

    Stores full-sky RING-ordered HEALPix maps (`npix = 12 * nside^2`) in `maps`,
    with `footprint_mask` as a boolean or float32 HEALPix array.
    """

    nside: int
    spin2: Spin2Convention
    footprint_mask: np.ndarray
    maps: Mapping[str, np.ndarray]

    def __post_init__(self) -> None:
        npix = hp.nside2npix(int(self.nside))
        if self.footprint_mask.shape != (npix,):
            raise ValueError(
                f"footprint_mask shape {self.footprint_mask.shape} != expected ({npix},)"
            )
        for k, v in self.maps.items():
            if v.shape != (npix,):
                raise ValueError(f"Map {k!r} shape {v.shape} != expected ({npix},)")

    @property
    def npix(self) -> int:
        return hp.nside2npix(int(self.nside))

    @property
    def footprint_pixels(self) -> np.ndarray:
        return np.flatnonzero(self.footprint_mask > 0)

    @property
    def area_deg2(self) -> float:
        return float(np.sum(self.footprint_mask > 0)) * float(
            hp.nside2pixarea(int(self.nside), degrees=True)
        )

    @property
    def available_fields(self) -> tuple[str, ...]:
        return ("footprint_mask", *sorted(self.maps.keys()))

    def query(
        self,
        ra: np.ndarray | Any,
        dec: np.ndarray | Any,
        fields: Sequence[str],
    ) -> dict[str, np.ndarray]:
        """Evaluate requested sky-condition fields at `(ra, dec)` in degrees."""
        ra_np = np.asarray(ra, dtype=np.float64)
        dec_np = np.asarray(dec, dtype=np.float64)
        pix = hp.ang2pix(int(self.nside), ra_np, dec_np, lonlat=True)
        out: dict[str, np.ndarray] = {}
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
    def from_unions_maps_npz(
        cls,
        path: str | Path,
        *,
        spin2: Spin2Convention = Spin2Convention.IAU,
    ) -> HealpixSkyConditions:
        """Load UNIONS ShapePipe HEALPix maps from `build_maps.py` `.npz` output.

        Maps canonical `SkyConditions` names (`footprint_mask`, `weight_sum`,
        `sum_w2`, `sigma_shape_pix`, `ebv_dust`, `star_density`, `seeing_fwhm`,
        `psf_e1`, `psf_e2`, `star_dg1`, `star_dg2`, `psf_q1`, `psf_q2`,
        `star_m41_psf`, `star_m42_psf`, `dust_csfd`, `dust_lss`, `gal_b`, etc.).
        """
        data = dict(np.load(Path(path)))
        nside = int(data["nside"])
        npix = hp.nside2npix(nside)
        fp = np.asarray(data["pix"], dtype=np.int64)

        footprint = np.zeros(npix, dtype=np.float32)
        footprint[fp] = 1.0

        w = np.asarray(data["w"], dtype=np.float64)
        w_safe = np.where(w > 0.0, w, 1.0)

        def _scatter(vals: np.ndarray, fill: float = 0.0) -> np.ndarray:
            arr = np.full(npix, fill, dtype=np.float32)
            v = np.asarray(vals, dtype=np.float64)
            ok = np.isfinite(v) & (v > -1e30) & (np.abs(v) < 1e29)
            arr[fp[ok]] = v[ok].astype(np.float32)
            return arr

        maps: dict[str, np.ndarray] = {}
        maps["n_gal"] = _scatter(data["N"])
        maps["weight_sum"] = _scatter(w)
        maps["sum_w2"] = _scatter(data["w2"])

        # Per-pixel shape-noise std on the weighted mean ellipticity
        sig1 = np.sqrt(np.maximum(data["w2e1e1"], 0.0)) / w_safe
        sig2 = np.sqrt(np.maximum(data["w2e2e2"], 0.0)) / w_safe
        maps["sigma_shape_pix"] = _scatter(0.5 * (sig1 + sig2))
        maps["sigma_e1_pix"] = _scatter(sig1)
        maps["sigma_e2_pix"] = _scatter(sig2)

        # Catalogue-weighted PSF and observing properties
        for src, dst in (
            ("w_psf_g1", "psf_e1"),
            ("w_psf_g2", "psf_e2"),
            ("w_Tratio", "cat_Tratio"),
            ("w_s2n", "cat_s2n"),
            ("w_nep", "cat_nep"),
        ):
            if src in data:
                maps[dst] = _scatter(data[src] / w_safe)

        # Star PSF, residuals, and dust maps (stored as S_* in build_maps.py)
        s_map_renames = {
            "S_star_T_psf": "star_T_psf",
            "S_star_g1_psf": "star_g1_psf",
            "S_star_g2_psf": "star_g2_psf",
            "S_star_m41_psf": "star_m41_psf",
            "S_star_m42_psf": "star_m42_psf",
            "S_star_dg1": "star_dg1",
            "S_star_dg2": "star_dg2",
            "S_star_dT": "star_dT",
            "S_star_count": "star_density",
            "S_dust_sfd98": "ebv_dust",
            "S_dust_csfd": "dust_csfd",
            "S_dust_gnilc": "dust_gnilc",
            "S_dust_lss": "dust_lss",
            "S_gal_b": "gal_b",
        }
        for src, dst in s_map_renames.items():
            if src in data:
                maps[dst] = _scatter(data[src])

        # Derived seeing FWHM [arcsec] from HSM_T_PSF (T = 2 sigma^2 in arcsec^2 -> FWHM = 2.355 sqrt(T/2))
        if "star_T_psf" in maps:
            t_pos = np.maximum(maps["star_T_psf"], 0.0)
            seeing = np.where(t_pos > 0.0, 2.35482 * np.sqrt(0.5 * t_pos), 0.70)
            maps["seeing_fwhm"] = seeing.astype(np.float32)

        # Derived PSF size-error spin-2 template: q_PSF = e_* * (dT / T) ~ (e_PSF + dg) * dT
        if "star_g1_psf" in maps and "star_dg1" in maps and "star_dT" in maps:
            e1_star = maps["star_g1_psf"] + maps["star_dg1"]
            e2_star = maps["star_g2_psf"] + maps["star_dg2"]
            maps["psf_q1"] = (e1_star * maps["star_dT"]).astype(np.float32)
            maps["psf_q2"] = (e2_star * maps["star_dT"]).astype(np.float32)

        return cls(nside=nside, spin2=spin2, footprint_mask=footprint, maps=maps)

    @classmethod
    def from_unions_parquet(
        cls,
        path: str | Path,
        *,
        nside: int = 1024,
        columns: Sequence[str] | None = None,
        spin2: Spin2Convention = Spin2Convention.IAU,
        allow_shear: bool = False,
    ) -> HealpixSkyConditions:
        """Load River 1's sparse HEALPix Parquet survey-property table (`pix` + fields).

        Refuses galaxy-shear columns (`we1`, `we2`, `e1`, `e2`, `g1`, `g2`, `gamma1`,
        `gamma2`) unless `allow_shear=True` is explicitly set, enforcing strict blinding.
        """
        import pyarrow.parquet as pq

        _SHEAR_DENYLIST = frozenset({"we1", "we2", "e1", "e2", "g1", "g2", "gamma1", "gamma2"})
        cols = None if columns is None else list(dict.fromkeys(["pix", *columns]))
        table = pq.read_table(Path(path), columns=cols)
        if not allow_shear:
            bad = sorted(set(table.column_names) & _SHEAR_DENYLIST)
            if bad:
                raise ValueError(
                    f"Refusing to load galaxy-shear columns {bad} into SkyConditions "
                    "(pass allow_shear=True to override)."
                )
        npix = hp.nside2npix(int(nside))
        fp = table["pix"].to_numpy(zero_copy_only=False).astype(np.int64)

        footprint = np.zeros(npix, dtype=np.float32)
        footprint[fp] = 1.0

        maps: dict[str, np.ndarray] = {}
        for name in table.column_names:
            if name == "pix":
                continue
            vals = table[name].to_numpy(zero_copy_only=False).astype(np.float32)
            arr = np.zeros(npix, dtype=np.float32)
            ok = np.isfinite(vals)
            arr[fp[ok]] = vals[ok]
            maps[name] = arr

        return cls(nside=nside, spin2=spin2, footprint_mask=footprint, maps=maps)
