# DES Y6 source redshifts

Run on public Dark Energy Survey Year 6 (DES Y6) catalogues, [`narcissus.redshift`](../tools/redshift.md) reproduces the published SOMPZ-stage mean redshifts in bins 1–3 within 0.8σ (`0.4057, 0.5464, 0.8338` against `0.415, 0.548, 0.842`, Yin et al. 2025 Table 2) and sits 1.26σ low in bin 4 (`1.1437` against `1.179`).
Transfer weights dominate the answer: dropping shear weight and response shifts bin 1 by `+0.113` (`+9.4σ`), dropping the inverse Balrog injection-count weight shifts all four bins by `−0.019` to `−0.043` (`−1.5σ` to `−2.8σ`), and dropping COSMOS2020 to rely on spectra alone drops bin 4 by `−0.073` (`−2.6σ`), whereas deep-SOM seed, Y6 deep `griz` photometry, empty-cell filling, and COSMOS2020 point redshifts versus full $p(z)$ each move the means by `≤ 0.004` (`≤ 0.15σ`).

## Setup and public inputs

Every catalogue is public (URLs, sizes and SHA-256 checksums are recorded in `scratch/desy6/README.md`, 21.5 GB staged on Narval under `$SCRATCH/desy6/`):

- **Wide sample.** `metadetect_2024-11-07.hdf5` (`noshear/tomo_bin_{0..3}`), `139,662,173` galaxies matching DES Table 1 exactly, with `pgauss` `griz` fluxes/errors, `w`, `gauss_s2n`, `gauss_T_ratio` and DES's `cell_wide`. A `20 × 20` smooth shear-response grid $R(\mathrm{S/N}, T_{\rm ratio}) = (R_{11} + R_{22})/2$ is measured directly from `1p/1m/2p/2m`, giving per-bin weighted $\langle R \rangle = 0.856, 0.869, 0.819, 0.692$. A `50 × 50` lookup of $w(\mathrm{S/N}, T_{\rm ratio})$ has median relative within-cell scatter `0.0000`.
- **Deep sample.** DES Y3 `Y3_DEEP_FIELDS_PHOTOM` in COSMOS, SN-C3, SN-E2 and SN-X3 (`ugrizJHKs`, `BDF_FLUX_DERED_CALIB`), `1,683,387` clean objects (`FLAGS`, `FLAGS_NIR`, `MASK_FLAGS`, `MASK_FLAGS_NIR` all zero), of which `490,537` have $\ge 1$ selected Balrog detection (DES Table 1: `489,886`, `+0.13%`).
- **Balrog transfer sample.** `fiducial_injected_noshear.hdf5` (`143,851,463` injections for $N_{\rm inj}$) and `fiducial_matched_measured_noshear.hdf5` (`63,841,802` raw). Applying Yin+25 Eq. (1), `flags_bad_zp == False`, the public joint LSS–shear mask (`jointmask_DESY6_2024-06-04.hsp`, `4031.04 deg²`), and clean deep flags leaves `41,065,732` detections (DES Table 1: `41,013,618`, `+0.13%`).
- **Redshift calibration sample.** Priority order: public spectra (`18,457` matched within 1″ from C3R2 DR1–3, zCOSMOS DR3, VVDS CDFS/F02 Deep & UltraDeep, VIPERS W1/W4), then COSMOS2020 FARMER LePhare full $p(z)$ within 0.75″ (`103,630` matched) and CLASSIC LePhare full $p(z)$ within 1.0″ (`17,360` fallback; CLASSIC reproduces DES's `COSMOS2020` flag `121,107 / 121,107` exactly). Total: `127,576` objects (`18,457` spectra + `109,119` COSMOS2020, of which `19,698` carry DES's `PAUS+COSMOS` flag and fall back to COSMOS2020 because PAUS+COSMOS sits behind a CosmoHub login).
- **SOMs and runtime.** Trained and assigned with `narcissus.redshift.{train_som, assign_som}` (`metric="asinh"`, `wrap=False`, `min_error=0.02`, `ln_scale_sigma=0.4`, `ln_scale_step=0.03`) on one Narval A100 GPU (jobs `12204768`, `12205096`):
  - `64 × 64` deep SOM (`8` bands, `490,537` objects, `60` epochs): trained in `397.7 s`, assigned in `6.3 s` (`4096 / 4096` occupied cells).
  - `32 × 32` wide SOM (`4` bands, `2,000,000` training draws, `40` epochs): trained in `226.4 s`; `41.1M` Balrog detections assigned in `78.3 s` (`0.52M obj/s`); all `139.7M` wide galaxies assigned in `257.7 s` (`0.54M obj/s`).
  - Calibration, 18 ablations, `3sDir`, `ZPU`, `RU` and `WL-modes` ran on 16 Narval CPU cores (job `12211874`, `1413 s` total). `twosom_calibrate` agrees with the explicit `transfer_matrix` + `deep_cell_nz` + `twosom_nz` path to `1.33e-15` max absolute difference.

## Mean redshift and full $n(z)$

The answer key for the SOMPZ-only stage is Yin et al. (2025, arXiv:2510.23566) Table 2 (`desy6_source_redshift.h5` ships only the `80,760` post-clustering, post-blending, post-mode-projection realisations).
All comparisons use DES's `dz = 0.01` grid on `z ∈ [0, 3)` with `z ≥ 2.995` piled into the last bin.

| Bin | `narcissus` (DES wide bins) | `narcissus` (own wide bins) | DES Table 2 SOMPZ | $\sigma_{\rm T2}$ | $(\text{ours} - \text{T2})/\sigma_{\rm T2}$ (DES bins) | DES Table 2 SN-only | Public final (`h5`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `0.4057` | `0.3723` | `0.415` | `0.012` | `−0.78σ` | `0.420` | `0.4143 ± 0.0121` |
| 2 | `0.5464` | `0.5410` | `0.548` | `0.011` | `−0.14σ` | `0.553` | `0.5385 ± 0.0088` |
| 3 | `0.8338` | `0.8331` | `0.842` | `0.012` | `−0.69σ` | `0.843` | `0.8462 ± 0.0089` |
| 4 | `1.1437` | `1.1358` | `1.179` | `0.028` | `−1.26σ` | `1.182` | `1.1571 ± 0.0246` |

- **DES wide bins** uses our `64 × 64` deep SOM and our `32 × 32` wide SOM with $p(\hat{c}|b)$ built from DES's published per-galaxy bin labels (`tomo_bin_{0..3}`), isolating the deep-side and transfer chain. Less than `0.08%` of $p(c|b)$ falls in unpopulated deep cells (`0.074%, 0.076%, 0.025%, 0.023%`).
- **Own wide bins** is fully end to end: each wide cell is assigned to the `[0.0, 0.40, 0.68, 0.96, 3.0]` bin holding the largest mass of $p(z|\hat{c})$. It agrees with DES's published wide labels on `82.5%` of weighted sources; reassigned bin-edge cells pull bin 1 down by `−0.033` (`−3.55σ` vs Table 2), while bins 2–4 stay within `0.6–1.5σ`.
- **Shape against the public final $n(z)$.** Total variation distance at $\Delta z = 0.05$ is `7.7%, 5.3%, 6.1%, 7.9%`. Our single-realisation $n(z)$ carries narrow COSMOS large-scale-structure spikes (`z ≈ 0.22, 0.35, 0.73, 0.88, 1.26`) that DES's ensemble averages over, and lacks the `WZ + blending` steps (which moved DES's bin-4 mean from `1.179` down to `1.157`, toward ours). Below $z = 1.5$ our means sit `0.013, 0.007, 0.018, 0.030` below the public final $n(z)$, partly offset by a heavier $z = 2.99$ pileup tail (`0.34%, 0.62%, 0.29%, 0.47%` vs `0.34%, 0.23%, 0.15%, 0.17%`), which clustering redshifts trim in DES's final product.

![Full n(z) comparison per tomographic bin against DES Y6](../figures/desy6_nz_comparison.png)

*Rebuilt `narcissus` SOMPZ $n(z)$ (teal: DES wide bins; dashed orange: end-to-end own wide bins) against the DES Y6 public post-WZ, post-blending mean and 68%/95% envelope (black and grey bands). Dotted verticals mark the mean redshifts against DES Table 2 SOMPZ.*

## Which ingredient moves the answer most

Each row changes one ingredient from the fiducial `narcissus` (DES wide bins) run and reports $\Delta\langle z \rangle = \langle z \rangle_{\rm variant} - \langle z \rangle_{\rm fid}$.

| Variant | $\Delta$ Bin 1 | $\Delta$ Bin 2 | $\Delta$ Bin 3 | $\Delta$ Bin 4 | Max $|\Delta/\sigma_{\rm T2}|$ |
|---|---:|---:|---:|---:|---:|
| Drop $w$ and $R$ (Balrog + wide) | `+0.1132` | `+0.0469` | `+0.0236` | `+0.0493` | `9.43σ` |
| Spectra only (no COSMOS2020) | `−0.0246` | `−0.0000` | `−0.0097` | `−0.0728` | `2.60σ` |
| Drop $1/N_{\rm inj}$ weight | `−0.0337` | `−0.0195` | `−0.0191` | `−0.0429` | `2.81σ` |
| Own wide-cell bin assignment | `−0.0333` | `−0.0054` | `−0.0006` | `−0.0079` | `2.78σ` |
| Drop response $R$ (Balrog + wide) | `+0.0307` | `+0.0133` | `+0.0067` | `+0.0257` | `2.56σ` |
| No bin-conditioning $p(z|c)$ | `+0.0078` | `+0.0016` | `−0.0028` | `−0.0134` | `0.65σ` |
| DES recovered wide SOM (`cell_wide`) | `−0.0134` | `−0.0007` | `−0.0022` | `+0.0068` | `1.11σ` |
| Drop shear weight $w$ (Balrog only) | `+0.0100` | `+0.0054` | `+0.0045` | `+0.0108` | `0.83σ` |
| Drop response $R$ (Balrog only) | `+0.0097` | `+0.0033` | `+0.0026` | `+0.0100` | `0.81σ` |
| Y6 deep `griz` + Y3 `uJHKs` | `−0.0014` | `−0.0004` | `+0.0003` | `−0.0041` | `0.15σ` |
| No spectra (COSMOS2020 only) | `+0.0002` | `−0.0020` | `−0.0002` | `+0.0023` | `0.18σ` |
| COSMOS field redshifts only | `−0.0013` | `−0.0020` | `+0.0002` | `+0.0017` | `0.18σ` |
| Deep SOM seed 1 | `−0.0004` | `−0.0003` | `−0.0004` | `−0.0009` | `0.04σ` |
| COSMOS2020 point $z$ (no full $p(z)$) | `+0.0001` | `+0.0002` | `+0.0002` | `+0.0005` | `0.02σ` |
| Fill empty deep cells (nearest neighbour) | `+0.0002` | `+0.0001` | `+0.0000` | `−0.0001` | `0.01σ` |
| $N_{\rm inj}$ in joint mask (or mask + good zp) | `−0.0000` | `−0.0000` | `+0.0000` | `+0.0000` | `< 0.002σ` |
| Unweighted $R$ grid | `+0.0000` | `−0.0000` | `−0.0000` | `−0.0000` | `< 0.001σ` |

Transfer and shear weights dominate by an order of magnitude.
Without `w` and `R`, faint higher-redshift galaxies receive too much weight (`+0.113` in bin 1); without `1/N_inj`, DES Y6's preferentially over-injected bright/high-Q redshift objects pull every bin low by `0.019` to `0.043`.
Once the deep SOM step and Balrog transfer are in place, swapping full COSMOS2020 $p(z)$ for point redshifts, dropping spectra, restricting redshifts to COSMOS alone, changing the deep SOM seed, replacing Y3 `griz` with Y6 `fitvd` `griz`, or restricting $N_{\rm inj}$ to the joint mask all stay below `0.004` (`≤ 0.18σ`).
The systematic `−0.008` to `−0.035` deficit relative to DES Table 2 survives every public-data variation tested here, matching the earlier Nibi rebuild; DES's private trained SOMs, PAUS+COSMOS, and exact per-injection weighting scheme remain the only untested ingredients.

![Single-ingredient ablations relative to fiducial narcissus SOMPZ](../figures/desy6_ablations.png)

*Mean-redshift shifts $\Delta\langle z \rangle$ per bin for 18 single-ingredient changes relative to the fiducial run. Orange bars exceed DES Table 2's $\pm 1\sigma$ SOMPZ band (grey shading); teal bars stay inside it.*

## Uncertainty budget and weak-lensing modes

All four SOMPZ uncertainty terms are evaluated with `narcissus.redshift` (`2,000` `sample_3sdir_nz` draws on $\Delta z = 0.05$ with `10` superphenotypes, overlap metric `0.654`; `100` LHS deep zero-point draws with $\sigma_{\rm ZP} = [0.055, 0.005, 0.005, 0.005, 0.005, 0.008, 0.008, 0.008]$ mag on C3/E2/X3 holding COSMOS fixed, moving `15.9%` of deep objects between cells per draw; and `100` LHS redshift-sample bias draws built from `11,871` matched `spec-COSMOS` pairs).

| $\sigma_{\langle z \rangle}$ component | Bin 1 | Bin 2 | Bin 3 | Bin 4 |
|---|---:|---:|---:|---:|
| Shot noise (`3sDir`, raw counts) | `0.0015` | `0.0010` | `0.0008` | `0.0010` |
| Shot noise (`3sDir`, Balrog $N_{\rm eff}$ counts) | `0.0023` | `0.0014` | `0.0011` | `0.0016` |
| Shot noise (DES Table 2) | `0.003` | `0.002` | `0.001` | `0.003` |
| `SVSN` (`3sDir`, $b = 1$, `1.38 deg²`) | `0.0034` | `0.0025` | `0.0018` | `0.0035` |
| `SVSN` (`3sDir`, $b(z) = 1 + 0.84z$, $N_{\rm eff}$) | `0.0046` | `0.0034` | `0.0025` | `0.0044` |
| `SVSN` (DES Table 2) | `0.008` | `0.005` | `0.004` | `0.009` |
| Zero points (`ZPU`, 100 LHS, fixed deep SOM) | `0.0038` | `0.0035` | `0.0022` | `0.0012` |
| Zero points (DES Table 2 quadrature diff) | `0.0060` | `0.0062` | `0.0045` | `0.0044` |
| Redshift-sample bias (`RU`, one coherent $g$) | `0.0170` | `0.0207` | `0.0244` | `0.0420` |
| Redshift-sample bias (`RU`, independent per-cell $g$) | `0.0049` | `0.0064` | `0.0069` | `0.0121` |
| Redshift-sample bias (DES Table 2 quadrature diff) | `0.0066` | `0.0075` | `0.0104` | `0.0262` |
| Total SOMPZ (per-cell `RU` / coherent `RU`) | `0.0075` / `0.0179` | `0.0080` / `0.0213` | `0.0076` / `0.0246` | `0.0130` / `0.0422` |
| Total SOMPZ (DES Table 2) | `0.012` | `0.011` | `0.012` | `0.028` |

![Uncertainty budget per tomographic bin against DES Table 2](../figures/desy6_uncertainty_budget.png)

*Per-component $\sigma_{\langle z \rangle}$ from `narcissus` (teal) against DES Table 2 (grey).*

**What is not reproduced and why.**
- **Shot noise and `SVSN` run `0.5–0.7×` DES's.** Two causes are visible: (i) Balrog weights cut the effective redshift sample size to median $N_{\rm eff}/N_{\rm raw} = 0.432$ across deep cells — scaling `counts_cz` by $N_{\rm eff}/N_{\rm raw}$ lifts `SN` from `0.0015/0.0010/0.0008/0.0010` to `0.0023/0.0014/0.0011/0.0016`, near DES's `0.003/0.002/0.001/0.003`; (ii) `sample_3sdir` holds $p^D(c)$ fixed inside $p(c|b)$ rather than drawing separate deep-field $p^D(c|T) p^D(T)$ fluctuations (Yin+25 Eq. 17), and uses a simple $b(z) = 1 + 0.84z$ rather than DES's COSMOS2015-calibrated galaxy bias.
- **`ZPU` runs `0.3–0.6×` DES's** (`0.0038/0.0035/0.0022/0.0012` vs `0.0060/0.0062/0.0045/0.0044`). Reassigning deep galaxies to fixed SOM prototypes does not propagate zero-point shifts into the injected Balrog photometry or SOM retraining.
- **`RU` brackets DES.** Drawing a single coherent Gaussian $g$ across all `COSMOS2020` cells gives `1.6–2.8×` DES's `RU` (`0.0170–0.0420`, partly because PAUS objects are folded into the single COSMOS2020 draw and our public `spec-COSMOS` set is smaller at faint $i$), while independent draws per $(i, z)$ cell give `0.5–0.8×` DES (`0.0049–0.0121`).
- **Clustering redshifts (`WZ`) and blending (`BL`) are not run here.** BOSS DR12 South and eBOSS DR16 SGC reference catalogues are staged in `$SCRATCH/desy6/raw/wz_refs/`, while `WZ` lives outside `narcissus.redshift` and blending requires DES's image-simulation shear slices.

**Weak-lensing mode compression.** Running `narcissus.redshift.fit_nz_modes` with `cosmic_shear_metric` (`f_sky = 0.0977`, `n_eff = 8.22 arcmin⁻²`, $\sigma_e = 0.29$, `25` multipoles in $\ell \in [30, 2000]$) on `4,000` draws of DES's public ensemble gives total $E[\Delta\chi^2] = 7.94$ and requires `5` modes to discard `< 1%` of $\Delta\chi^2$ (`99.47%` captured; `7` modes — DES's published count — capture `99.95%`, leaving $\Delta\chi^2 = 0.0038$). On our rebuilt `2,000`-draw SOMPZ ensemble it gives $E[\Delta\chi^2] = 5.24$ with the same eigenvalue decay (`4` modes at `1%`, `7` modes capturing `99.95%`).

![WL-modes cosmic-shear Fisher compression on DES public and rebuilt ensembles](../figures/desy6_wl_modes.png)

*Left: fraction of expected cosmic-shear $\Delta\chi^2$ discarded versus number of `WL-modes` kept on DES's public ensemble (black) and the rebuilt `narcissus` ensemble (teal). Right: leading cosmic-shear mode $\delta n(z)$ across the four tomographic bins.*

## Reproduce

Stage the public column subsets under `$SCRATCH/desy6/` from the login node (see `scratch/desy6/README.md`), then run SOM training/assignment on an A100 GPU and calibration/validation on CPU:

```bash
sbatch --account=def-waerbeke_gpu --gpus=a100:1 --cpus-per-task=4 --mem=24G --time=0:30:00 \
    --export=ALL,MODULES="python/3.12.4 cuda/12.6",VENV=/scratch/cdaley/fwdmodel-render-gpu-venv \
    slurm/run.sh python -u scripts/run_desy6_som.py --part deep
sbatch --account=def-waerbeke_gpu --gpus=a100:1 --cpus-per-task=4 --mem=24G --time=0:30:00 \
    --export=ALL,MODULES="python/3.12.4 cuda/12.6",VENV=/scratch/cdaley/fwdmodel-render-gpu-venv \
    slurm/run.sh python -u scripts/run_desy6_som.py --part wide
sbatch --account=def-waerbeke_cpu --cpus-per-task=16 --mem=32G --time=0:30:00 \
    --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv \
    slurm/run.sh python -u scripts/validate_desy6.py
```

Writes `results/desy6_validation.json` and the four figures above.
