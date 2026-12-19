# UNIONS DR6 + CANFAR HATS `zensus/20261122` subset staged on Narval

Staged under `$SCRATCH/unions-nz/` (`/scratch/cdaley/unions-nz/`), keeping a compact **~4.5 GB** footprint after removing temporary per-tile extracts (Narval scratch quota: 20 TB).

Staging script: [`stage_unions_nz.py`](stage_unions_nz.py).

## Footprint

- **Contiguous Northern Galactic Cap rectangle:** $\mathrm{RA} \in [202.0^\circ, 226.0^\circ]$, $\mathrm{Dec} \in [42.0^\circ, 54.5^\circ]$ (**199.37 deg²**).
- **Zero missing UNIONS DR6 tiles:** 856 / 856 `UNIONS_DR6` `ugriz` GAaP+BPZ tiles covering the entire box.
- **Rich multi-survey spectroscopic overlap:** encloses the Extended Groth Strip (EGS: $\mathrm{RA} \in [213^\circ, 217^\circ]$, $\mathrm{Dec} \in [51.5^\circ, 54.0^\circ]$, with DEEP2 and DEEP3) inside wide-field DESI DR1 and SDSS DR17 (BOSS/eBOSS) coverage.

## Upstream CANFAR catalogues

All downloads ran sequentially through `https://ws-uv.canfar.net/arc/files/projects/...` authenticated with `~/.ssl/cadcproxy.pem`.

| Catalogue | Version / release | CANFAR VOSpace URI pattern | Partitions / tiles | Raw bytes | Raw rows | Staged rows |
|---|---|---|---:|---:|---:|---:|
| UNIONS DR6 GAaP photometry + BPZ | `UNIONS_DR6` (`_ugriz_photoz_ext.cat`) | `vos://cadc.nrc.ca~arc/projects/unions/catalogues/unions/GAaP_photometry/UNIONS_DR6/UNIONS.<ix>.<iy>/UNIONS.<ix>.<iy>_ugriz_photoz_ext.cat` | 856 tiles | 21,547,474,560 | 32,548,779 | 28,468,805 (deduplicated, $r$-detected) |
| HATS spectroscopic compendium `zensus` | `20261122` (record `20261122T163919Z`, git `21633fc`, manifest sha256 `48945483a52e3ec5350b27c211c21098f18daf3e59f5088a8ded8cf194da024c`) | `vos://cadc.nrc.ca~arc/projects/hats/zensus/20261122/zensus_20261122/dataset/Norder=5/Dir=<dir>/Npix=<pix>/catalog.parquet` | 93 Norder=5 pixels | 559,745,745 | 16,723,521 | 1,740,463 ($z_{\rm spec} > 0.002$ in box; 270,315 clean galaxies) |

Note: `zensus/20261129` was explicitly avoided; `20261122` is the validated release used here.

## Staged Parquet products (`$SCRATCH/unions-nz/staged/`)

Per-tile and per-partition upstream URIs, raw byte sizes, row counts, and raw SHA-256 checksums are recorded in `staged/unions_manifest.json` (856 tiles) and `staged/zensus_manifest.json` (93 partitions covering the box).

| File | Bytes | Rows | SHA-256 | Contents |
|---|---:|---:|---|---|
| `staged/unions_dr6_patch.parquet` | 3,823,803,002 | 28,468,805 | `4830d86381ad16a2f793c7af3cca01aaba7e4fdf2b29942790b1b5f3ae56c0f4` | Deduplicated UNIONS DR6 tile-territory objects with `ALPHA_J2000`, `DELTA_J2000`, `MAG_GAAP_{u,g,r,i,z,z2}`, `MAGERR_GAAP_*`, `FLUX_GAAP_*`, `FLUXERR_GAAP_*`, `FLAG_GAAP_*`, `Z_B`, `Z_B_MIN`, `Z_B_MAX`, `ODDS`, `CHI_SQUARED_BPZ`, `MAG_AUTO`, `FLUX_RADIUS`, `MU_MAX`, `Flag`, `tile_ix`, `tile_iy` |
| `staged/zensus_20261122_specz_patch.parquet` | 46,376,286 | 1,740,463 | `65237d41d7d16f82073227309c4453c45784838c34c1e85050f5007e3b803e90` | All `zensus/20261122` rows in the box with finite `zspec > 0.002` (`ra`, `dec`, `zspec`, `zspec_err`, `wspec`, `ref`, `spec_refs`, `zphot`, `prob_gal`, `prob_str`, `prob_agn`, `conflict_zspec`, `spec_count`, `healpix`) |

Clean spectroscopic galaxy counts in `zensus_20261122_specz_patch.parquet` (`wspec >= 0.95`, `~conflict_zspec`, `prob_gal >= 0.5`):

- Total clean galaxies: **270,315**
- DESI DR1 (`desi_dr1`): **191,462**
- SDSS DR17 (`sdss_specobj_dr17-legacy`): **55,305**
- EGS DEEP2 + DEEP3 (`deep2_final`, `deep3_final`): **13,446**

## Reproduce

```bash
module load python/3.12.4 arrow
python validation/staging/unions_nz/stage_unions_nz.py --stage all
```
