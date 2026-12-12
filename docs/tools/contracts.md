# Data Contracts

`narcissus.contracts` defines the data contracts that connect the spherical lightcone engine, catalogue-level mocks, single-exposure pixel injection, external measurement adapters (`SExtractor`, `ShapePipe`, `metadetect`, `Tractor`, `AnaCal`), and transfer-function emulators.

Four structural choices govern this module:

1. **Arrow/Parquet first with `.to_jax(columns)`:** `TruthCatalog`, `MeasuredCatalog`, `MatchedTable`, and `ExposureTable` are Apache Arrow tables in memory and Parquet files on disk, not JAX pytrees. Differentiable catalogue tools project only the numeric columns they differentiate via `.to_jax(columns)`.
2. **Typed enums and strict Parquet convention metadata:** Every contract Parquet file embeds a JSON metadata block under `narcissus.conventions`. All Parquet readers refuse files whose convention metadata is missing, malformed, carries the wrong `catalog_type`, or uses an unrecognized enum value.
3. **Single-exposure pixel state and explicit PSF/noise discipline:** Pixel-level observing conditions are keyed strictly per `(exp_id, ccd_id, band)` exposure; `psf_true` and `psf_model` are separate `PsfField` objects declaring `includes_pixel` and `stamp_origin="true_center"`; and `NoiseMetadata` enforces real-background noise ordering.
4. **Joint transfer-function interface with a pure-JAX parametric baseline:** `TransferFunction` defines a single pure-JAX interface shared by the full non-Gaussian joint emulator (calibrated local-blending $P_{\rm det}$ + conditional normalizing flow + explicit spin-2 shear layer) and the Slice-1 `ParametricTransferBaseline`, serialized without pickle.

---

## Conventions and Structural Invariants

| Metadata field / Enum | Type | Allowed values & meaning |
|---|---|---|
| `spin2` | `Spin2Convention` | `"IAU"` ($\epsilon_2 = -\gamma_{2,\mathrm{HEALPix}}$; GalSim sky tangent `(West, North)`, ShapePipe, `metadetect`, TreeCorr) or `"HEALPix"` (native `ducc0.sht`, `healpy`, GLASS, Euclid `dr1_cmbx`). |
| `ellipticity_type` | `EllipticityType` | `"shear"` (reduced-shear third flattening $|\epsilon| = (1-q)/(1+q)$, $\langle \epsilon \rangle = g$) or `"distortion"` (HSM $\chi$, $|\chi| = (1-q^2)/(1+q^2)$). |
| `reddening` | `Reddening` | `"intrinsic"` (unextincted) or `"extincted"` (Milky Way dust applied per object at exact `(ra, dec)`). |
| `bands` | `tuple[str, ...]` | Explicit survey bandpass IDs (for example `("cfis_megacam_r",)` or `("cfis_megacam_r", "hsc_g", "hsc_z")`). |
| `detection_bands` | `tuple[str, ...]` | Optional subset of `bands` used for source detection (`MeasuredCatalog` / `TransferFunction`). |
| `seed_manifest` | `dict[str, int] \| None` | Named RNG stage seeds for CRN paired arms and bit-identical injection-off nulls. |

Structural invariants enforced across all contracts:

- **Coordinates in `float64`:** `ra`, `dec`, `prelensed_ra`, `prelensed_dec`, `ra_noshear`, `dec_noshear`, and exposure bounding boxes `(ra_min, ra_max, dec_min, dec_max)` are ICRS degrees stored strictly as `float64`.
- **Sky tangent frame for position shearing:** Gnomonic position shearing uses the right-handed on-sky tangent plane `(West, North)` (`u = -East`, `v = +North`, matching GalSim `CelestialCoord.project` and standard FITS WCS). Under this frame, `Spin2Convention.IAU` $+g_1$ stretches East–West and $+g_2$ stretches NW–SE, matching `ducc0` with $E_{\ell m} = -\sqrt{T_\ell}\kappa_{\ell m}$ and $\epsilon_2 = -\gamma_{2,\mathrm{HEALPix}}$.
- **Linear AB fluxes in nanomaggies:** Photometry is stored in flat per-band `float32` columns `flux_<band>` (and `flux_err_<band>` on `MeasuredCatalog`) with $m_{\mathrm{AB}} = 22.5 - 2.5\log_{10} F_{\mathrm{nmgy}}$.
- **Pre-lensing intrinsic source properties:** `e1_int`, `e2_int`, `flux_<band>`, `hlr` (circularized $\sqrt{ab}$ in arcsec), and `bulge_hlr` are pre-lensing quantities; `pixel.render` applies shear and magnification once from `(gamma1, gamma2, kappa)`.

---

## `TruthCatalog` (`narcissus.contracts.truth`)

| Column | Arrow dtype | Required | Units / Domain | Role |
|---|---|---|---|---|
| `object_id` | `int64` | Yes | unique ID | Truth matching, paired arms, per-object RNG seed. |
| `object_type` | `uint8` (`ObjectType`) | Yes | `0=galaxy, 1=star, 2=quasar` | Drives point-source vs extended rendering and excludes stars from shear/magnification. |
| `ra`, `dec` | `float64` | Yes | deg (ICRS) | Sky position (post-position-shear when `shear_positions=True`). |
| `z_true` | `float32` | Yes | redshift (`0` for stars) | Lightcone mocks, redshift-sliced calibration, photo-$z$ transfer. |
| `flux_<band>` | `float32` | Yes (per band) | AB nanomaggies | Pre-magnification flux per explicit bandpass ID in `metadata.bands`. |
| `e1_int`, `e2_int` | `float32` | Yes | `EllipticityType` & `Spin2Convention` | Pre-shear intrinsic ellipticity (`0` for stars). |
| `gamma1`, `gamma2` | `float32` | Yes | dimensionless, `Spin2Convention` | Applied lensing shear at `(ra, dec, z_true)`. |
| `kappa` | `float32` | Yes | dimensionless | Applied convergence (reduced shear and magnification $\mu$). |
| `weight` | `float32` | Yes | dimensionless | Catalogue weight (`1.0` for sampled mocks; real weight for painted twins). |
| `sed_id` | `int32` | Yes | index (`-1` = none) | External SED template index for chromatic PSFs. |
| `morph_type` | `uint8` (`MorphType`) | Yes | `0..5` | `0=point, 1=sersic, 2=bdf, 3=core_env, 4=radial_twist, 5=stamp`. |
| `hlr` | `float32` | Yes | arcsec (circularized $\sqrt{ab}$) | Primary/disc circularized half-light radius (`NaN` for point). |
| `sersic_n` | `float32` | Yes | dimensionless | Sérsic index (`1.0` disc, `4.0` de Vaucouleurs; `NaN` for point). |
| `bulge_frac` | `float32` | Yes | `[0, 1]` | Bulge-to-total flux fraction (`0` or `NaN` if single-component). |
| `bulge_hlr` | `float32` | Yes | arcsec (circularized $\sqrt{ab}$) | Bulge half-light radius for `bdf` (`NaN` if single-component). |
| `tomo_bin` | `int16` | Yes | bin index (`-1` = unassigned) | Tomographic bin index for bin-grouped painting. |
| `inj_tier` | `uint8` | Yes | tier ID (`0` = unweighted anchor) | Balrog tiered importance-sampling tier. |
| `inj_weight` | `float32` | Yes | inverse draw prob (`1.0` unweighted) | Balrog importance weight for `transfer.fit` reweighting (distinct from `weight`). |
| `pair_id` | `int64` | Yes | pair ID (`-1` = unpaired) | Ring-clone pair identifier for $m_{\rm meas}/m_{\rm wt}/m_{\rm sel}$ decomposition. |
| `rot_angle` | `float32` | Yes | radians (`0.0` unrotated) | Scene/shape rotation angle for paired ring clones. |
| `prelensed_ra`, `prelensed_dec` | `float64` | Optional (pair) | deg (ICRS) | Pre-lensing sky coordinates recorded when positions are sheared or magnified. |
| `shear_slice` | `int16` | Optional | slice index (`-1` = all) | Redshift-sliced shear calibration slice ID. |
| `parent_id` | `int64` | Optional | deep-field ID (`-1` = none) | Balrog / SKiLLS deep-field source provenance ID. |

Paired calibration helpers on `TruthCatalog`:

- `with_added_shear(dg1, dg2, *, shear_positions=False, tangent_center=None)`: adds `(dg1, dg2)` to extragalactic `(gamma1, gamma2)` while leaving stars untouched. When `shear_positions=True`, gnomonically shears extragalactic `(ra, dec)` around `tangent_center=(ra0, dec0)` with the area-preserving shear matrix in `(West, North)` tangent coordinates (respecting `metadata.spin2`) and saves original coordinates in `prelensed_ra`, `prelensed_dec`.
- `with_magnification(dkappa, *, magnify_positions=False, tangent_center=None)`: adds `dkappa` to extragalactic `kappa` (leaving stars, `flux_<band>`, and `hlr` unmutated so `pixel.render` applies $\mu(\kappa, \gamma)$ once without double-counting). Optional `magnify_positions=True` dilates extragalactic positions radially by $1/(1 - \delta\kappa)$ and records `prelensed_ra`, `prelensed_dec`.
- `magnification()`: computes $\mu = [(1 - \kappa)^2 - |\gamma|^2]^{-1}$ per row.

---

## `MeasuredCatalog` and `MatchedTable` (`narcissus.contracts.truth`)

### `MeasuredCatalog`

| Column | Arrow dtype | Required | Units / Domain | Role |
|---|---|---|---|---|
| `meas_id` | `int64` | Yes | unique detection ID | Stable key for truth matching and joins. |
| `ra`, `dec` | `float64` | Yes | deg (ICRS) | Measured centroid. |
| `flux_<band>` | `float32` | Yes (per band) | AB nanomaggies | Measured flux per band in `metadata.bands`. |
| `flux_err_<band>` | `float32` | Yes (per band) | AB nanomaggies | Measured flux uncertainty per band. |
| `e1`, `e2` | `float32` | Yes | `EllipticityType` & `Spin2Convention` | Measured ellipticity (`NaN` for detection-only adapters such as `measure.sextractor`). |
| `weight` | `float32` | Yes | dimensionless | Lensing or inverse-variance weight. |
| `hlr_obs` | `float32` | Yes | arcsec (circularized $\sqrt{ab}$) | Measured circularized half-light radius. |
| `snr` | `float32` | Yes | dimensionless | Detection signal-to-noise ratio. |
| `flags` | `int32` | Yes | bitmask (`0` = clean) | Pipeline measurement and selection flags. |
| `ra_noshear`, `dec_noshear` | `float64` | Optional (pair) | deg (ICRS) | Unsheared metadetect coordinates for unique-cell/tile/mask cuts. |
| `mdet_step` | `string` (`MdetStep`) | Optional | `noshear`/`1p`/`1m`/`2p`/`2m` | Metadetect shear step label. |
| `mfrac` | `float32` | Optional | `[0, 1]` | 2" FWHM Gaussian-weighted masked fraction. |
| `e_err`, `T`, `r11`, `r22`, `psf_e1`, `psf_e2`, `psf_T` | `float32` | Optional | standard shear-pipeline units | Typed optional shape-pipeline columns; additional flat survey columns are permitted and listed by `.extra_columns`. |

### `MatchedTable`

DC2-style outer-joined table retaining every truth row (detected or undetected):

| Column | Arrow dtype | Required | Units / Domain | Role |
|---|---|---|---|---|
| `object_id` | `int64` | Yes | truth ID (`-1` if unmatched detection) | Foreign key to `TruthCatalog`. |
| `meas_id` | `int64` | Yes | detection ID (`-1` if undetected) | Foreign key to `MeasuredCatalog`. |
| `detected` | `bool` | Yes | boolean | Whether the truth object was detected and matched. |
| `injected` | `bool` | Yes | boolean | Whether the truth object was rendered into at least one exposure. |
| `injection_flag` | `uint32` (`InjectionFlag`) | Yes | bitmask (`0` = clean) | Non-crashing skip/clip bits (`FFT_SIZE_ERROR`, `WCS_FOLD_ERROR`, `OUT_OF_BOUNDS`, `EDGE_BUFFER`, `SATURATED`, `MASKED`, `ZERO_FLUX`, `RENDER_ERROR`). |
| `match_sep` | `float32` | Yes | arcsec (`NaN` if undetected) | Angular separation between truth and matched detection. |
| `is_good_match` | `bool` | Yes | boolean | Passes separation and magnitude match criteria. |
| `is_nearest_neighbor` | `bool` | Yes | boolean | Nearest measured neighbor to truth source. |
| `is_unique_truth_entry` | `bool` | Yes | boolean | 1-to-1 unique truth assignment flag. |
| `group_id` | `int64` | Yes | FoF group ID (`-1` = isolated) | Friends-of-friends blend-group identifier. |
| `n_input_group` | `int32` | Yes | count | Number of input truth objects in the FoF group. |
| `n_detec_group` | `int32` | Yes | count | Number of detections in the FoF group. |
| `blend_flag` | `uint8` (`BlendFlag`) | Yes | bitmask (`0` = isolated) | `BLENDED_INPUT`, `BLENDED_DETECTION`, `SHREDDED`, `MERGED`. |
| `has_real_within_1p5` | `bool` | Optional | boolean | Balrog flag: un-injected baseline real source within 1.5". |
| `match_flag_1p5` | `uint8` (`BaselineMatchFlag`) | Optional | `0..3` | Balrog 1.5" antecedent flag (`NO_REAL_NEIGHBOR`, `INJECTED_DOMINATES`, `REAL_DOMINATES`, `REAL_NAN_APERTURE`). |

Additional joined truth/measured columns are allowed as flat top-level columns (accessible via `.extra_columns`).

---

## `ExposureTable`, `PsfField`, `NoiseMetadata`, and `SurveyConditions` (`narcissus.contracts.conditions`)

### `ExposureTable`

Keyed by `(exp_id, ccd_id, band)` and carrying `ExposureMetadata(spin2, seed_manifest, survey)` under `narcissus.conventions`:

| Column | Arrow dtype | Required | Units / Domain | Role |
|---|---|---|---|---|
| `exp_id` | `int64` | Yes | exposure ID | Unique exposure identifier. |
| `ccd_id` | `int32` | Yes | CCD index | Detector identifier within the focal plane. |
| `band` | `string` | Yes | explicit bandpass ID | Band matching `CatalogMetadata.bands`. |
| `ra_min`, `ra_max`, `dec_min`, `dec_max` | `float64` | Yes | deg (ICRS) | Sky bounding box (`ra_min > ra_max` wraps across $0^\circ / 360^\circ$). |
| `wcs_header` | `string` | Yes | FITS header text | Production TPV/SIP/pixmappy WCS header. |
| `naxis1`, `naxis2` | `int32` | Yes | pixels | Detector dimensions. |
| `pixel_scale` | `float32` | Yes | arcsec / pixel | Nominal pixel scale. |
| `trim_offset_x`, `trim_offset_y` | `float32` | Yes | pixels | Overscan-trim `CRPIX`/`POLZERO` offset (for example `-32.0, 0.0` on trimmed MegaCam CCDs). |
| `zeropoint` | `float32` | Yes | AB mag | AB magnitude corresponding to 1 ADU (including FGCM gray offsets). |
| `exptime` | `float32` | Yes | seconds | Exposure time. |
| `sky_bg` | `float32` | Yes | ADU / pixel | Background level. |
| `noise_var` | `float32` | Yes | $\mathrm{ADU}^2$ / pixel | Single-exposure background noise variance. |
| `gain` | `float32` | Yes | $e^-$ / ADU | Effective CCD gain for Poisson shot noise and variance-plane updates. |
| `blank_sky_var_ratio` | `float32` | Yes | dimensionless (`1.0` default) | Blank-sky to nominal variance ratio for synthetic-background rescaling and `AnaCal`. |
| `saturation_adu` | `float32` | Yes | ADU | Detector clipping ceiling (`32600.0` on MegaCam `int16`). |
| `airmass` | `float32` | Yes | dimensionless | Airmass for differential chromatic refraction (DCR). |
| `zenith_pa` | `float32` | Yes | deg (East of North) | Parallactic / zenith angle for DCR direction. |
| `mjd` | `float64` | Yes | days | Modified Julian Date of the exposure. |
| `mask_flags` | `int32` | Yes | bitmask (`0` = clean) | Exposure/CCD-level veto flags. |
| `image_path`, `weight_path`, `mask_path` | `string` | Yes | path (`""` if synthetic) | Calibrated single-epoch science, weight, and mask image paths. |
| `noise_corr_path` | `string` | Yes | path (`""` if white noise) | Optional path to 2D lag noise-correlation / `NoiseSpectrum` file. |
| `amp_gains` | `list<float32>` | Optional | $e^-$ / ADU per amp | Per-amplifier gain array when amps differ across a CCD. |
| `gain_is_empirical` | `bool` | Optional | boolean | Whether gain was estimated empirically from flux vs variance. |

### `PsfField`, `PsfStamp`, `NoiseMetadata`, and `SurveyConditions`

- **`PsfField` and `PsfStamp`:** Both `psf_true` and `psf_model` implement `PsfField`, exposing static attributes `includes_pixel: bool`, `stamp_origin: StampOrigin` (strictly `StampOrigin.TRUE_CENTER`, `((n-1)/2, (n-1)/2)`), `interpolant: str` (default `"lanczos15"`), `color_bounds`, `apodize_params`, and `calib_flux_radius`, plus `eval(ra, dec, *, exp_id, ccd_id, band, sed_id=None, flux=None, color=None, render_mode=RenderMode.POSITION)`. `PsfStamp.draw_method` returns `"no_pixel"` when `includes_pixel=True` and `"auto"` otherwise.
- **`NoiseMetadata` and `InjectionMask`:** `NoiseMetadata` pairs `BackgroundMode` (`"real"` / `"synthetic"`), `NoiseOrder` (`"render_poisson_then_add_background"` / `"render_then_add_synthetic_noise"`), `NoiseCancellation` (`"none"` / `"common"` / `"invert"`), `update_variance_plane`, `blank_sky_var_ratio`, and optional 2D `noise_corr`. For `BackgroundMode.REAL`, it enforces `NoiseOrder.RENDER_POISSON_THEN_ADD_BACKGROUND` and refuses `NoiseCancellation.INVERT`. `InjectionMask` defines pixel-plane mask bits (`INJECTED`, `INJECTED_CORE`, `SATURATED`, `EDGE_BUFFER`).
- **`InstrumentConfig`, `SkyConditions`, `CmbLensingConditions`, and `SurveyConditions`:** `SurveyConditions` aggregates `spin2`, optional `instrument`, `sky`, `exposures`, `psf_true`, `psf_model`, `cmb_lensing`, plus `query_sky` and `query_exposures`. `CmbLensingConditions.observe_kwargs()` maps directly onto `narcissus.cmb.observe_cmb`.

---

## `SkyFields` (`narcissus.contracts.fields`)

Registered JAX pytree holding continuous cosmological fields upstream of `TruthCatalog`:

| Field | Kind | Shape / Type | Role |
|---|---|---|---|
| `z_eff` | JAX leaf | `(S,)` float | Effective redshift of each radial shell. |
| `w_lens` | JAX leaf (optional) | `(S,)` float | Shell radial lensing window weights. |
| `delta_alm` | JAX leaf (optional) | `(S, nalm)` complex | Matter or tracer overdensity spherical harmonic coefficients. |
| `kappa_alm` | JAX leaf (optional) | `(S, nalm)` complex | Projected convergence per shell or tomographic bin. |
| `gamma_alm` | JAX leaf (optional) | `(S, 2, nalm)` complex | Spin-2 `[E, B]` shear in `spin2` convention. |
| `kappa_cmb_alm` | JAX leaf (optional) | `(nalm,)` complex | CMB lensing convergence at $z_* \approx 1090$. |
| `truth_cls` | JAX leaf (optional) | array | Forward-transformed truth angular power spectra. |
| `lmax` | static aux | `int` | Maximum multipole of all `alm` arrays. |
| `spin2` | static aux | `Spin2Convention` | Spin-2 convention of `gamma_alm` (default `"HEALPix"`). |
| `grid` | static aux | `GridType` | `"harmonic"` (default), `"GL"`, or `"HEALPix"`. |
| `pixel_window` | static aux | `PixelWindow \| None` | `None` for unwindowed harmonic or `GL` fields (attaching a `PixelWindow` to `GL` raises `ValueError`). |

---

## `TransferFunction` and `ParametricTransferBaseline` (`narcissus.contracts.transfer`)

`TransferFunction` defines the common pure-JAX protocol for both the full non-Gaussian joint emulator (calibrated local-blending $P_{\rm det}$ + conditional normalizing flow + explicit spin-2 shear response layer) and the Slice-1 `ParametricTransferBaseline`:

- **`DetectionMode`:** `"expected_weight"` (differentiable path weighting objects by $P_{\rm det}$) or `"bernoulli"` (stochastic binary draws with an explicit JAX PRNG `key`; hard `0.5` thresholding is excluded by construction).
- **`LocalBlendMode` & `LocalBlendFeatures`:** `"none"`, `"kdtree_5arcsec"`, or `"hybrid_1band"`, with a pytree carrying `neighbor_sb`, `(d1_arcsec, flux_ratio_1)`, `(d2_arcsec, flux_ratio_2)`, and optional `is_forced_band`.
- **`ShearResponseParams`:** auditable pytree carrying `(m, c1, c2, alpha_psf, shape_noise_sigma, c_sample, n_gamma)` plus static `spin2`.
- **`ParametricTransferBaseline`:** logistic calibrated `P_det` (including local neighbor surface-brightness dependence), heteroscedastic Gaussian photometry, quadrature PSF-broadened `hlr_obs`, and the `ShearResponseParams` spin-2 layer. Serializes to plain JSON (no pickle) and refuses files with missing or invalid convention metadata.

---

## Synthetic One-Tile Fixture

`tests/fixtures/one_tile/generate.py` produces deterministic synthetic UNIONS `cfis_megacam_r` fixtures:

- `truth_catalog.parquet`: 500 objects (450 Sérsic/BDF galaxies with 5-tier Balrog importance weights + 1/3 unweighted anchor and 20 orthogonal $90^\circ$ ring-clone pairs, 45 point-source stars, and 5 quasars) around tile `253.246`.
- `exposure_table.parquet`: 3 overlapping trimmed MegaCam-like `cfis_megacam_r` CCDs (`0.187''/px`, `trim_offset_x = -32.0`, `saturation_adu = 32600.0`, per-amp `amp_gains`, and CRN `seed_manifest`).

---

## Omitted Fields and Deferred Scope

Items present in the full architecture specification that neither Slice 1 nor the five worked compositions require are intentionally kept out of the core contracts:

- **`TruthCatalog` Slice-2+ morphology extensions (`bulge_sed_id`, `core_frac`, `color_grad_beta`, `stamp_id`, `SedLibrary`, `MorphologyBank`):** Needed only for Euclid VIS / Tractor color-gradient bias studies and COSMOS/CANDELS postage-stamp rendering (Slice 2+). `MorphType` already reserves values `0..5` so adding those columns later is backward-compatible.
- **Nested 2D `flux[N, B]` list column and nested `MeasuredCatalog.extras` Arrow struct:** Replaced by flat per-band `flux_<band>` / `flux_err_<band>` columns (with `.flux_matrix()` / `.flux_err_matrix()` views) and flat extra top-level columns (`.extra_columns`) so Parquet zero-copy column projection and `.to_jax(columns)` work without unpacking nested Arrow structs or zero-width lists when `bands=()`.
- **Weather telemetry (`dimm_seeing`, `mass_seeing`, `wind_speed`, `wind_dir`) and explicit optical field-distortion tensor columns on `ExposureTable`:** Weather telemetry is specific to atmospheric regression studies and optical field distortion is already carried by production TPV/SIP/pixmappy `wcs_header`; because `ExposureTable` allows extra columns, survey loaders can attach them without bloating the required schema.
- **External `galsim.GSObject` and undefined `Sed` type annotations in `PsfField`:** Core `contracts` stays free of `[pixel]` (`galsim`) dependencies; `PsfField.eval` accepts integer `sed_id` (matching `TruthCatalog.sed_id`) and returns `PsfStamp | Any`.
- **Survey-specific tile and SBI convenience attributes (`cond.tile_wcs`, `cond.tile_center`, `cond.real_coadd`, `cond.cmb_lensing.obs_alm_low_ell`, paired NERSC noise-bank handles):** These belong on concrete survey loaders (`surveys.unions`, `surveys.euclid`) or SBI driver code rather than the minimal cross-survey `SurveyConditions` and `CmbLensingConditions` contracts.
- **Neural conditional normalizing flow (`flowjax`/`equinox` + `[emulators]` extra) and KD-tree neighbor extraction:** Implemented in `narcissus.transfer` once multi-tile training catalogues exist; `TransferFunction`, `LocalBlendFeatures`, `ShearResponseParams`, and `ParametricTransferBaseline` freeze the pure-JAX interface now.
