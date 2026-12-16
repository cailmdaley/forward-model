# `sampling`: paired truth catalogues for injection

## What it does

`narcissus.images.sampling` draws the fake sources that [`images`](images.md) injects into a real UNIONS tile, Balrog-style, and builds the paired copies of that catalogue that a shear-response measurement needs.

`sample_tile_balrog` places objects on a hexagonal lattice with 20 arcsec spacing (so injected objects rarely blend with each other, only with real sources), randomly rotated and shifted, and kept 250 pixels inside the tile edge.
About 10% of the sites get a point-source star drawn from a TRILEGAL Milky Way model at the tile's Galactic latitude; the rest get a galaxy from the SKiLLS mock (redshift, $r$-band magnitude, Sérsic index, axis ratio, circularised half-light radius $\sqrt{ab}$).
Galaxies are drawn in five tiers: one third unweighted, as an anchor that matches the parent population, and four sixths importance-sampled towards the magnitudes and redshifts that matter for clustering and weak-lensing sources (cuts at $r$ = 21.5, 22.5, 24.0, and 24.8 with $z > 0.7$).
Each galaxy carries `inj_tier` and `inj_weight` (its inverse draw probability), so a fit can reweight back to the parent population.

`make_paired_arms` turns that one catalogue into five [`TruthCatalog`](contracts.md)s with the same objects, IDs and random seeds:

| Arm | What changes |
|---|---|
| `noshear` | nothing |
| `1p`, `1m` | shear $\pm\Delta g_1$ (default 0.025) added to galaxies, and their positions sheared about the tile centre |
| `mag_p` | convergence $\Delta\kappa$ (default 0.01) added to galaxies; fluxes and sizes stay pre-lensing |
| `dark` | every flux set to zero: the injection pipeline runs, nothing is drawn |

Passing `z_slice=(z_lo, z_hi)` to `make_paired_arms` restricts the shear and position displacement in `1p` and `1m` to galaxies in `[z_lo, z_hi)` and records `shear_slice` (`0` inside, `-1` outside and for stars).
For a full multi-slice blending calibration, `make_zslice_arms` builds `noshear`, constant-shear arms (`1p`, `1m`, `2p`, `2m`), and one slice arm per component and true-redshift slice (`1p_z0`, …) in DES Y3 `minus`-background (`+g` inside slice $\alpha$, `-g` outside), paired `zero`-background, or one-sided `noshear` mode, stamping each galaxy's slice index into `shear_slice`.

Positions are sheared about `tangent_center`, one point for the catalogue or one per row.
With a centre per row, a blend keeps its place on the sky while its companions are sheared about the primary ([`contracts`](contracts.md)).

Stars never move and are never sheared.
Because the arms share their random numbers (common random numbers), the differences between them carry the response with most of the noise cancelled.

## Use it

```python
from narcissus.images.sampling import sample_tile_balrog, make_paired_arms, write_tile_balrog_artifacts
from narcissus.survey.surveys.unions_tiles import (load_tile_geometry, load_skills_galaxies,
                                            load_trilegal_stars)

tile = load_tile_geometry("253.246", root=image_sims_root)
galaxies = load_skills_galaxies(f"{image_sims_root}/skills")
stars = load_trilegal_stars(f"{image_sims_root}/skills", tangent_center=tile.tangent_center)

base = sample_tile_balrog(tile, galaxies, stars, seed=42)            # TruthCatalog, the noshear arm
arms = make_paired_arms(base, tangent_center=tile.tangent_center)    # dict: noshear, 1p, 1m, mag_p, dark
qa = write_tile_balrog_artifacts("truth/", tile, arms, galaxies=galaxies, stars=stars)
```

`write_tile_balrog_artifacts` writes `tile_truth_<arm>.parquet` for every arm and a `qa_summary.json`.
`sample_tile_balrog` also takes `grid_spacing_arcsec`, `edge_buffer_px`, `star_fraction` and `tiers` (a tuple of `ImportanceTierSpec`; the default is `DEFAULT_BALROG_TIERS`).

## Checked against

The numbers on real data were measured on UNIONS tile 253.246 on the Nibi cluster and are reported by the implementing worker; the unit tests are `tests/test_slice1_sampler.py`.

| What | Reference | Agreement |
|---|---|---|
| Tile TAN WCS: sky to pixel to sky | astropy `WCS` | within $10^{-12}$ deg; round trip within $10^{-9}$ px |
| Position shearing of the `1p` arm | GalSim `CelestialCoord` gnomonic projection and `Shear.getMatrix()` | within $10^{-11}$ deg |
| Stars in `1p` and `1m` | `noshear` | zero shift, zero shear |
| `mag_p` magnification | $[(1-\kappa)^2 - \lvert\gamma\rvert^2]^{-1}$ | 1.020304 for $\Delta\kappa = 0.01$; fluxes and sizes unchanged |
| Same seed, two runs | itself | bit-identical |
| Tile 253.246 | its coadd weight map | a 3×3 interior tile; 8 of 8 exposures and PSF models staged; 99.991% non-zero weight inside the 250 px buffer |
| Catalogue for tile 253.246 | — | 8,988 objects: 8,089 galaxies and 899 stars |

The 8,988-object `noshear` catalogue is the one [`images`](images.md) injected and [`measure`](measure.md) cross-matched with the real detections (686 objects, 7.63%, have a real source within 1.5 arcsec, against 7.36% expected for random positions).
No figure yet.

## Limits

- UNIONS only: the parent populations are SKiLLS and TRILEGAL as staged for the UNIONS image simulations, in `cfis_megacam_r`.
- The importance tiers are a first choice, not tuned; nothing yet fits the transfer function with the `inj_weight` column.
- Not differentiable: it draws discrete sources with NumPy.
- No clustering: positions sit on the lattice, not on the matter field. Shear is a constant per arm, not a lensing field.
- Default data paths point at the Alliance clusters where the UNIONS image simulations are staged; pass `root=` (or `skills_dir=`) elsewhere.
