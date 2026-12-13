# Born approximation against ray tracing

The Born sum in [`lensing`](../tools/lensing.md) adds up matter shells along straight lines of sight.
Fed the matter shells of the Takahashi et al. (2017) full-sky simulation, it reproduces the simulation's ray-traced convergence power to better than $10^{-3}$ at every multipole up to $\ell = 6000$ and every source redshift from 0.2 to 2, a shift worth $\Delta\chi^2 = 0.05$ for a Euclid-like ten-bin cosmic-shear data vector to $\ell = 3000$.
Its errors show up in higher-order statistics instead: on 2-arcmin maps of sources at $z = 2$, the Born skewness is high by 1.7 Stage-IV standard deviations with shape noise (2.6 without), and the convergence PDF moves by $\Delta\chi^2 = 6$ (22).
These are the effects the ray tracer in [`raytrace`](../tools/raytrace.md) exists to model. The same comparisons show that the published Takahashi maps include lens-lens coupling but not the Born correction, and that placing galaxies at lensed positions while painting them with unlensed-position shear is a far larger error than the Born approximation.

## The simulation and what is compared

- **Simulation.** Takahashi et al. (2017) realisation r000 at `nside` 4096 (0.86 arcmin pixels): the published projected overdensity $\Sigma/\bar\Sigma - 1$ of 42 shells, each 150 $h^{-1}$Mpc thick, out to $z = 7.1$, and the published convergence, shear and rotation from multi-plane ray tracing through the same shells (GRayTrix) for source planes at the shell boundaries. WMAP9 cosmology: $\Omega_m = 0.279$, $h = 0.7$, $\sigma_8 = 0.82$, $n_s = 0.97$.
- **Born, plane centres.** `lensing.born_weights(..., quadrature=False)`: each shell's matter at its central distance, as the ray tracing places it. This isolates the Born approximation.
- **Born, 16-node cells.** The `lensing` default, which integrates the lensing kernel across each shell. It differs from the thin-plane reference by the shell-thickness effect Takahashi et al. (2017, Appendix B) correct for, which is not a Born error.
- **Ray traced.** `raytrace.raytrace` through the same 25 shells, `lmax = 8192`.
- **Lens-lens only.** `raytrace.raytrace(..., deflect_rays=False)`: the distortion matrix is propagated through the planes, but every plane is evaluated along the undeflected direction.
- **Stage-IV errors.** One tomographic bin of a Euclid-like survey: $f_{\rm sky} = 0.36$, $n_{\rm eff} = 3$ arcmin$^{-2}$, $\sigma_e = 0.26$ per component. Power-spectrum shifts are quoted as $\Delta\chi^2$ over 24 logarithmic bands with Gaussian errors; one-point statistics use the scatter between 192 equal-area sky patches, scaled to $f_{\rm sky}$.

## Power spectra of single source planes

| Source plane | $z_s$ | rms deflection | Born / ray traced, $\ell \le 6000$ | $\Delta\chi^2$, Born | $\Delta\chi^2$, 16-node Born |
|---|---:|---:|---:|---:|---:|
| `zs4` | 0.21 | 0.42′ | within $3.5 \times 10^{-4}$ | 0.000 | 0.65 |
| `zs9` | 0.51 | 0.69′ | within $3.1 \times 10^{-4}$ | 0.000 | 0.42 |
| `zs12` | 0.71 | 0.83′ | within $3.6 \times 10^{-4}$ | 0.000 | 0.32 |
| `zs16` | 1.03 | 1.03′ | within $4.6 \times 10^{-4}$ | 0.002 | 0.23 |
| `zs21` | 1.53 | 1.26′ | within $5.3 \times 10^{-4}$ | 0.006 | 0.14 |
| `zs25` | 2.05 | 1.45′ | within $7.2 \times 10^{-4}$ | 0.010 | 0.10 |

*Convergence power of the Born sum (plane-centre weights) against `narcissus` ray tracing through the same shells, the largest band deviation over 24 bands from $\ell = 20$ to 6000; and $\Delta\chi^2$ of one Stage-IV bin to $\ell = 3000$ between each Born scheme and ray tracing. The rms deflection is the measured angle between each ray's observed and source position.*

The post-Born change in the convergence power is below $10^{-3}$ everywhere and below one fiftieth of a Stage-IV error.
The 16-node default sits 0.3–5% below the thin-plane references at $z_s < 1$ (0.65 in $\chi^2$ at $z_s = 0.21$): with 150 $h^{-1}$Mpc shells, a plane at each shell centre and the kernel integrated over the shell give different answers, and it is the thin plane that is approximate (the continuum comparison is in [`lensing`](../tools/lensing.md#born-weights-and-shell-thickness)). Compare `narcissus` with thin-plane simulations using `quadrature=False`.

![Born and ray-traced convergence spectra, map residuals and rotation spectra against the Takahashi maps](../figures/raytrace_takahashi.png)

*Top: convergence power of the two Born schemes and of the published maps minus `narcissus` ray tracing, in units of a Stage-IV error for one bin (grey: $\pm 1\sigma$). Born with plane-centre weights is indistinguishable from zero; the 16-node default departs by up to 0.2$\sigma$ at low redshift through the shell-thickness difference. Middle: power of the map difference from the published convergence; the published maps sit $10^{-8}$ from lens-lens-only ray tracing, $10^{-5}$ from Born, and far from full ray tracing at small scales (next section). Bottom: rotation spectra; published and `narcissus` are on top of each other, and both follow the leading-order Pratten & Lewis (2016) prediction to 5% for $\ell = 50$–$1500$ at $z_s \ge 0.5$.*

## The published maps omit the Born correction

Rays leave the observer at the pixel centres but reach each plane up to an arcminute away, so a ray-traced map samples every plane at displaced positions: the remapping, or Born correction.
It barely changes the power (table above) but decorrelates the ray-traced map from the Born map at small scales: for $z_s = 1.03$ their difference carries 1.5% of the convergence power at $\ell \approx 1000$, 10% at $\ell \approx 2600$ and 27% at $\ell \approx 4200$.
Two independent ray tracers through the same shells, `narcissus` and Dorian ([landscape](landscape/raytrace.md)), show it equally.
The published maps do not: they lie $10^{-5}$ from the Born sum, and $2 \times 10^{-8}$ ($\ell < 1000$) to $7 \times 10^{-6}$ ($\ell = 6000$) from `narcissus` with `deflect_rays=False`, which propagates the distortion matrix but reads every plane along the undeflected direction; that residual is a uniform $1.2 \times 10^{-4}$ amplitude offset, and the two rotation maps cross-correlate above 0.997 to $\ell = 6000$.
So the public (shells, maps) pair carries lens-lens coupling but not the Born correction (the maps were made that way, or the shells were stored already remapped).
For power spectra this is immaterial at $10^{-4}$; for higher-order statistics it is not (next section), and it means the suite tests lens-lens coupling but not full ray tracing.

Two more properties of the published maps: their shear has the opposite sign to the HEALPix Kaiser-Squires convention of `lensing` and GLASS, and their shear B-mode power exceeds their rotation power by 3 to 16 times and is uncorrelated with the lens-lens B modes: numerical E-to-B leakage, as Takahashi et al. (2017, Appendix C) themselves note. In `narcissus` ray tracing the shear B-mode spectrum equals the rotation spectrum (ratio 0.997–1.000), as it must at leading order. Details in the [upstream notes](landscape/raytrace-upstream.md).

## Higher-order statistics

One-point statistics of the convergence smoothed with a 2 or 5 arcmin Gaussian, noiseless and with Stage-IV shape noise ($n_{\rm eff} = 3$ arcmin$^{-2}$, $\sigma_e = 0.26$): skewness, the PDF in 20 bins of $\nu = \kappa/\sigma_\kappa$ from −4 to 6, and peak counts in the same bins. Each difference from `narcissus` ray tracing is in units of the Stage-IV error; $\Delta\chi^2$ uses the full patch covariance.

| $z_s$ | Map | Born skewness | Born PDF $\Delta\chi^2$ | Born peaks $\Delta\chi^2$ | Lens-lens-only (published) skewness |
|---:|---|---:|---:|---:|---:|
| 1.03 | 2′, noisy | +0.33$\sigma$ | 2.9 | 0.9 | −0.21$\sigma$ |
| 1.03 | 2′, noiseless | +0.60$\sigma$ | 5.8 | 3.8 | −0.42$\sigma$ |
| 1.53 | 2′, noisy | +0.91$\sigma$ | 2.9 | 2.3 | −0.52$\sigma$ |
| 1.53 | 2′, noiseless | +1.48$\sigma$ | 12.9 | 3.3 | −0.89$\sigma$ |
| 2.05 | 2′, noisy | +1.69$\sigma$ | 6.1 | 4.7 | −0.88$\sigma$ |
| 2.05 | 5′, noisy | +1.10$\sigma$ | 2.0 | 2.8 | −0.74$\sigma$ |
| 2.05 | 2′, noiseless | +2.56$\sigma$ | 22.2 | 6.9 | −1.41$\sigma$ |

At $z_s \le 0.71$ every Born skewness shift is below $0.25\sigma$ and every $\Delta\chi^2$ at most 3.4, except the noiseless 2′ peak counts at $z_s = 0.21$ (5.6), where the published lens-lens-only map scores the same (5.7): there the difference is noise in the peak finder, not physics.
The Born approximation overestimates the skewness, lens-lens coupling alone overcorrects it, and the Born correction brings it back: the two post-Born pieces partly cancel. Petri, Haiman & May (2017) likewise found Born skewness biases up to $2.5\sigma$ for an LSST-like survey in flat-sky ray tracing, and a cancellation among the higher-order post-Born terms.
Peak counts move less than the PDF; at $z_s = 2.05$ no single peak-height bin moves by more than $1.4\sigma$.

**A second realisation.** The same comparison in realisation r001 (independent shells, ray traced the same way; `scripts/validate_raytrace.py scatter`, errors from the ray-traced map's own patches):

| $z_s$ | Map | Born skewness r000 / r001 | Born PDF $\Delta\chi^2$ r000 / r001 | Born peaks $\Delta\chi^2$ r000 / r001 |
|---:|---|---:|---:|---:|
| 1.03 | 2′, noisy | +0.32$\sigma$ / +0.31$\sigma$ | 3.1 / 4.0 | 0.8 / 2.6 |
| 1.03 | 2′, noiseless | +0.59$\sigma$ / +0.67$\sigma$ | 5.6 / 8.0 | 4.0 / 4.6 |
| 2.05 | 2′, noisy | +1.67$\sigma$ / +1.69$\sigma$ | 7.4 / 6.1 | 4.3 / 4.5 |
| 2.05 | 5′, noisy | +1.10$\sigma$ / +1.10$\sigma$ | 2.0 / 1.9 | 3.1 / 2.8 |
| 2.05 | 2′, noiseless | +2.53$\sigma$ / +2.86$\sigma$ | 22.2 / 24.9 | 6.8 / 11.0 |

The skewness shift repeats to 0.02$\sigma$ with shape noise and to about 10% without; the PDF and peak $\Delta\chi^2$ move by 20–60% between realisations, the peaks most. The power-spectrum shift for one bin to $\ell = 3000$ is 0.002 / 0.001 at $z_s = 1.03$ and 0.010 / 0.009 at 2.05.

![PDF and peak-count differences from ray tracing at z = 2.05](../figures/raytrace_one_point.png)

*Convergence PDF (top) and peak counts (bottom) of sources at $z_s = 2.05$ smoothed over 2 arcmin, Born and lens-lens-only minus full ray tracing, per bin in units of the Stage-IV error (grey $\pm 1\sigma$). Born skews the PDF towards high $\nu$ and lacks low-$\nu$ pixels.*

## Tomography

Tomographic convergence spectra built from the 30 published source planes up to $z = 2.94$, for a Euclid-like sample (Smail $n(z)$ with $z_0 = 0.9/\sqrt 2$, ten equipopulated bins with photometric scatter $0.05(1+z)$, 30 galaxies arcmin$^{-2}$, $\sigma_e = 0.21$, $f_{\rm sky} = 0.36$) and a UNIONS-like one (a single bin with median redshift near 0.65, 7 arcmin$^{-2}$, $\sigma_e = 0.29$, 3500 deg$^2$). Ray-traced bins come from `raytrace(..., nz_weights=...)`; $\Delta\chi^2$ uses the Gaussian covariance of all auto- and cross-spectra in 20 bands.

| Sample | Comparison | $\ell \le 1500$ | $\ell \le 3000$ | $\ell \le 5000$ |
|---|---|---:|---:|---:|
| Euclid-like, 55 spectra | Born (plane centres) vs ray traced | 0.019 | 0.045 | 0.054 |
| | published (lens-lens only) vs ray traced | 0.015 | 0.061 | 0.093 |
| | 16-node Born vs thin-plane ray traced | 5.95 | 8.80 | 10.07 |
| UNIONS-like, 1 spectrum | Born (plane centres) vs ray traced | 0.0001 | 0.0002 | 0.0002 |
| | 16-node Born vs thin-plane ray traced | 0.18 | 0.20 | 0.21 |

The Born approximation is negligible for Stage-IV cosmic-shear two-point statistics. The 16-node line measures how much the thin planes of the simulation lose against the kernel integrated through 150 $h^{-1}$Mpc shells, not a Born error; it suggests that thin-plane simulations with shells this thick need the shell-thickness correction Takahashi et al. (2017, Appendix B) provide before they are compared with Euclid-precision theory.

![Euclid-like tomographic auto-spectra, Born and published over ray traced](../figures/raytrace_tomography.png)

*Auto-spectrum ratios for the ten Euclid-like bins. All within $\pm 7 \times 10^{-4}$, fluctuating with $\ell$ in the same way for every bin: the scatter of one realisation of the post-Born field, not a trend.*

## CMB lensing

Ray tracing the 42 shells (to $z = 7.1$) at `nside` 2048 to the last-scattering surface (9900 $h^{-1}$Mpc) changes the CMB-lensing convergence power by less than $2.4 \times 10^{-3}$ for $\ell \le 3000$, with no trend, in line with the $\lesssim 0.2\%$ post-Born correction Pratten & Lewis (2016) predict. The rotation spectrum peaks at $5 \times 10^{-12}$ near $\ell = 200$, five orders of magnitude below the convergence; the published rotation map, which also includes Gaussian planes from $z = 7.1$ to 1100, is 1.7 times higher and correlates with ours at 0.92 ($\ell \approx 10$) to 0.68 ($\ell \approx 3000$), presumably the missing high-redshift planes. In full ray tracing the shear B modes equal the rotation; with lens-lens coupling alone they do not (about 40 times the rotation at $\ell = 10$), so the Born correction is needed for a consistent curl field.

![CMB-lensing convergence ratio and rotation spectrum](../figures/raytrace_cmb.png)

*Left: CMB-lensing convergence power of full and lens-lens-only ray tracing over Born, within $\pm 0.25\%$. Right: rotation spectra against the Born convergence spectrum.*

## Which positions to paint shear at

[`galaxies`](../tools/galaxies.md) draws sources at their true positions $\boldsymbol\beta$ from the shells; an observer sees them at $\boldsymbol\theta$. Born shear evaluated where the galaxy is placed, $\gamma_{\rm Born}(\boldsymbol\theta)$ at $\boldsymbol\theta$, reproduces the ray-traced shear power to $10^{-4}$ at every redshift. Painting the shear of the true position and then moving the galaxy to where it is seen, $\gamma_{\rm Born}(\boldsymbol\beta(\boldsymbol\theta))$ at $\boldsymbol\theta$, which is what `raytrace.lens_positions` followed by painting at the drawn position would give, raises the E-mode power by 0.4–0.6% at $\ell < 100$ and 3% at $\ell \approx 2000$, worth $\Delta\chi^2 = 1.2$, 4.4, 14, 37 and 63 for one Stage-IV bin at $z_s = 0.5$, 0.7, 1.0, 1.5 and 2.0.
Positions and the field painted at them must refer to the same point: paint first and keep the drawn positions, or deflect the positions and evaluate the (ray-traced or Born) field at the observed ones.

![Shear power with the two position choices](../figures/raytrace_positions.png)

*Solid: shear of the unlensed position carried to the observed one; dashed: Born shear at the observed position; both over the ray-traced shear power. Above $\ell = 3000$ the remapped curves lose power to the band limit of the evaluation and are not shown.*

## What this means for `narcissus`

- **Two-point statistics:** the Born sum is accurate to $\Delta\chi^2 \le 0.05$ for a Euclid-like ten-bin cosmic-shear vector to $\ell = 3000$ and $2 \times 10^{-4}$ for UNIONS-like data, and to 0.25% for CMB lensing. It stays the default.
- **Higher-order statistics** (PDF, skewness, peaks) of sources at $z \gtrsim 1.5$ on arcminute scales differ from ray tracing by 1–2.6 Stage-IV standard deviations: use `raytrace`.
- **Source positions:** deflection changes nothing measurable if fields and positions refer to the same point, and changes a great deal if they do not.
- **Thin-plane simulations as references:** compare with `quadrature=False`; the default 16-node weights differ from thin planes by the shell-thickness effect, which matters for Euclid at 150 $h^{-1}$Mpc.
- **Not tested here:** other suites. CosmoGridV1 (UFalcon) and the AbacusSummit lensing maps are, to our knowledge, Born integrations of their own shells, so they cannot test the Born approximation; HalfDome, MassiveNuS and DEMNUni were not downloaded or checked. Two Takahashi realisations were used for the higher-order statistics at $z_s = 1.03$ and 2.05 and one for everything else; the comparisons are paired on the same shells, so cosmic variance largely cancels.

## Reproduce

```bash
export TAKAHASHI_DATA=<dir with allskymap_nres12r000.delta_shell.dat and allskymap_nres12r000.zs*.mag.dat>
sbatch --account=<account> --cpus-per-task=4  --mem=48G  --time=01:00:00 slurm/run.sh python scripts/validate_raytrace.py born
sbatch --account=<account> --cpus-per-task=32 --mem=230G --time=03:00:00 slurm/run.sh python scripts/validate_raytrace.py trace
sbatch --account=<account> --cpus-per-task=32 --mem=230G --time=03:00:00 slurm/run.sh python scripts/validate_raytrace.py trace --lens-lens-only
sbatch --account=<account> --cpus-per-task=32 --mem=200G --time=10:00:00 slurm/run.sh python scripts/validate_raytrace.py compare
sbatch --account=<account> --cpus-per-task=16 --mem=64G  --time=04:00:00 slurm/run.sh python scripts/validate_raytrace.py scatter --realisations 0 1   # after born and trace with --realisation 1
sbatch --account=<account> --cpus-per-task=8  --mem=24G  --time=01:00:00 slurm/run.sh python scripts/validate_raytrace.py theory
sbatch --account=<account> --cpus-per-task=32 --mem=120G --time=03:00:00 slurm/run.sh python scripts/validate_raytrace.py cmb
sbatch --account=<account> --cpus-per-task=32 --mem=230G --time=04:00:00 slurm/run.sh python scripts/validate_raytrace.py tracebins
sbatch --account=<account> --cpus-per-task=32 --mem=200G --time=08:00:00 slurm/run.sh python scripts/validate_raytrace.py bins
sbatch --account=<account> slurm/run.sh python scripts/plot_raytrace.py
```

The realisation (one shell file of 32 GB and 31 lensing-map files of 3.2 GB) is public at `http://cosmo.phys.hirosaki-u.ac.jp/takahasi/allsky_raytracing/` (`nres12`, `r000`). Numbers are in `results/raytrace_takahashi.json`, `results/raytrace_scatter.json`, `results/raytrace_tomography.json`, `results/raytrace_cmb.json` and `results/raytrace_theory.json`.
