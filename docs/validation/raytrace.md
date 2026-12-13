# Born approximation against ray tracing

The Born sum in [`lensing`](../tools/lensing.md) adds up matter shells along straight lines of sight; [`raytrace`](../tools/raytrace.md) follows the deflected rays.
Through particle-mesh lightcone shells, the two agree on the convergence power to $7 \times 10^{-4}$ or better for $\ell \le 3000$ and source redshifts 1 and 2, a shift worth $\Delta\chi^2 \le 0.007$ for one Stage-IV tomographic bin.
The Born errors show up in higher-order statistics instead: on 2-arcmin maps of sources at $z = 2$ with Stage-IV shape noise, the Born skewness is high by 1.9 to 2.7 standard deviations and the convergence PDF moves by $\Delta\chi^2 = $ 6 to 11.
A larger error than either is painting galaxies with the shear of their true positions after moving them to where they are seen: $\Delta\chi^2 = $ 10 to 15 for one bin at $z = 2$.

The Takahashi et al. (2017) full-sky suite, the public reference with both density shells and ray-traced maps, turns out to publish its shells in the image frame: each holds the density the observed rays met, not the density at true positions. Propagating the distortion matrix through them along undeflected rays reproduces the published maps to residual power $2 \times 10^{-8}$, which validates the ray tracer's Jacobian against GRayTrix; full ray tracing through them applies the remapping twice, so the true-frame tests below carry the Born-versus-ray-tracing numbers.

## Simulations and what each tests

- **Particle-mesh shells (true frame).** `narcissus.nbody.pm_shells`: $512^3$ particles in a 1000 $h^{-1}$Mpc box tiled around the observer, 2LPT from $a = 0.1$ and four kick-drift-kick steps, then one step per shell; 25 shells of 150 $h^{-1}$Mpc to 3750 $h^{-1}$Mpc ($z = 2.05$) at `nside` 2048, in the Takahashi cosmology ($\Omega_m = 0.279$, $h = 0.7$, $\sigma_8 = 0.82$, $n_s = 0.97$, the suite's linear power spectrum). Two seeds. The particle spacing (2 $h^{-1}$Mpc) and the bilinear painting kernel remove power above $\ell \approx 1000$ (about 9% at $\ell = 1000$; see [`nbody`](../tools/nbody.md)), so small-scale effects are underestimated here.
- **Lognormal shells (true frame).** `narcissus.lognormal` on the same edges from CAMB halofit (Takahashi 2012) total-matter spectra: realistic power to small scales, lognormal non-Gaussianity.
- **Takahashi et al. (2017), realisations r000 and r001** at `nside` 4096: 42 published shells of 150 $h^{-1}$Mpc to $z = 7.1$, image frame (below), and the published GRayTrix convergence, shear and rotation for source planes at the shell boundaries.
- **Born** is `lensing.born_weights(..., quadrature=False)`, each shell's matter on its central plane as the ray tracers place it, so the comparison isolates the Born approximation. The 16-node default of `lensing` differs from any thin-plane reference by the shell-thickness effect (Takahashi et al. 2017, Appendix B), which is not a Born error.
- **Stage-IV errors.** One tomographic bin of a Euclid-like survey: $f_{\rm sky} = 0.36$, $n_{\rm eff} = 3$ arcmin$^{-2}$, $\sigma_e = 0.26$ per component. Power-spectrum shifts are $\Delta\chi^2$ over logarithmic bands with Gaussian errors to $\ell = 3000$; one-point statistics (Gaussian smoothing of 2 or 5 arcmin, the PDF and peak counts in 20 bins of $\nu = \kappa/\sigma_\kappa$ from −4 to 6) use the scatter between 192 equal-area sky patches scaled to $f_{\rm sky}$, with the full covariance for $\Delta\chi^2$.

## Born against ray tracing, true-frame shells

| Shells | $z_s$ | rms deflection | Born / traced power, $\ell \le 3000$ | $\Delta\chi^2$ power | Skewness, 2′ noisy | PDF $\Delta\chi^2$, 2′ noisy | Peaks $\Delta\chi^2$, 2′ noisy | Skewness, 2′ noiseless | PDF $\Delta\chi^2$, 2′ noiseless | Painting mismatch $\Delta\chi^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PM, seed 100 | 1.03 | 0.99′ | within $7.1 \times 10^{-4}$ | 0.002 | $+0.44\sigma$ | 2.6 | 2.7 | $+1.06\sigma$ | 9.0 | 2.7 |
| PM, seed 101 | 1.03 | 0.95′ | within $3.9 \times 10^{-4}$ | 0.001 | $+0.42\sigma$ | 3.3 | 1.7 | $+1.19\sigma$ | 7.5 | 2.7 |
| lognormal | 1.03 | 1.11′ | within $3.4 \times 10^{-4}$ | 0.001 | $+0.69\sigma$ | 1.4 | 2.1 | $+1.67\sigma$ | 11.5 | 2.5 |
| PM, seed 100 | 2.05 | 1.29′ | within $4.6 \times 10^{-4}$ | 0.005 | $+2.12\sigma$ | 6.4 | 6.5 | $+3.62\sigma$ | 26.0 | 14.7 |
| PM, seed 101 | 2.05 | 1.25′ | within $5.3 \times 10^{-4}$ | 0.002 | $+1.91\sigma$ | 6.2 | 8.1 | $+3.49\sigma$ | 26.1 | 14.7 |
| lognormal | 2.05 | 1.50′ | within $6.0 \times 10^{-4}$ | 0.007 | $+2.68\sigma$ | 11.3 | 7.7 | $+4.84\sigma$ | 33.9 | 9.8 |

*Born (plane centres) against full ray tracing through the same true-frame shells at `nside` 2048 (`lmax` 4096). "Born / traced power" is the largest deviation over the logarithmic bands from $\ell = 20$ to 3000 (in the last band below the `lmax = 4096` band limit of the traced planes it reaches $4 \times 10^{-3}$, an edge effect); $\Delta\chi^2$ are for one Stage-IV bin (power to $\ell = 3000$; one-point statistics with the patch covariance); skewness shifts are Born minus ray traced in Stage-IV standard deviations. The painting mismatch paints the Born shear of each galaxy's true position at its observed position. With 5-arcmin smoothing and noise the skewness shift at $z_s = 2.05$ is $+1.2\sigma$ to $+1.4\sigma$ and the PDF $\Delta\chi^2$ 1.9–2.8. Numbers in `results/raytrace_trueframe.json`.*

![Born against ray tracing through particle-mesh shells](../figures/raytrace_trueframe.png)

*Left: Born over ray-traced convergence power for sources at $z = 1.03$ (teal) and 2.05 (orange): particle-mesh seeds 100 (solid) and 101 (dashed), lognormal shells (dotted). Middle: PDF and peak-count differences at $z = 2.05$, 2-arcmin smoothing with shape noise, per bin in Stage-IV standard deviations (grey $\pm 1$). Right: shear E-mode power when the Born shear of each galaxy's true position is carried to its observed position, over the ray-traced shear power.*

The post-Born change in the convergence power is below one hundredth of a Stage-IV error per bin. In the higher-order statistics Born overestimates the skewness, and the bias grows with source redshift and shrinks with smoothing and noise: at $z = 2$ it is a 2σ effect for one bin of a Stage-IV survey analysed on 2-arcmin maps. Petri, Haiman & May (2017) found Born skewness biases of up to $2.5\sigma$ for an LSST-like survey in flat-sky ray tracing; Ferlito et al. (2024) found percent-level higher-order differences in MillenniumTNG.
The rotation $\omega$ and the shear B modes agree with each other to $4 \times 10^{-3}$ at every multipole, as they must at leading order.

## Which positions to paint shear at

[`galaxies`](../tools/galaxies.md) draws sources at their true positions $\boldsymbol\beta$ from the shells; an observer sees them at $\boldsymbol\theta$. Born shear evaluated where the galaxy is placed, $\gamma_{\rm Born}(\boldsymbol\theta)$ at $\boldsymbol\theta$, reproduces the ray-traced shear power ($\Delta\chi^2 \le 0.002$ and $\le 0.007$ per bin at $z = 1$ and 2). Painting the shear of the true position and then moving the galaxy to where it is seen, $\gamma_{\rm Born}(\boldsymbol\beta(\boldsymbol\theta))$ at $\boldsymbol\theta$, raises the E-mode power by up to 0.6% at $\ell < 100$ and 1–2% at $\ell \approx 1000$–3000, $\Delta\chi^2 = $ 2.5–2.7 per bin at $z = 1$ and 10–15 at $z = 2$. On the Takahashi shells, whose small-scale power is higher, the same test gives $\Delta\chi^2 = 14$ and 63 (an image-frame measurement, so indicative only). Positions and the field painted at them must refer to the same point: paint first and keep the drawn positions, or deflect the positions and evaluate the field at the observed ones (`catalog.paint_sources` says so).

## The Takahashi shells are in the image frame

Rays leave the observer at the pixel centres and reach each plane up to an arcminute away, so ray tracing through true-frame shells samples every plane at displaced positions. Through the published Takahashi shells, two independent ray tracers (`narcissus` and Dorian, [landscape](landscape/raytrace.md)) do not reproduce the published maps: at $z_s = 1.03$ their difference carries 1.5% of the convergence power at $\ell \approx 1000$, 10% at $\ell \approx 2600$ and 27% at $\ell \approx 4200$. Propagating the distortion matrix through the same shells along undeflected rays (`deflect_rays=False`) reproduces the published maps to $2 \times 10^{-8}$ ($\ell < 1000$) to $7 \times 10^{-6}$ ($\ell = 6000$) for sources from $z = 0.21$ to 2.05, a uniform $1.2 \times 10^{-4}$ amplitude offset, and the rotation maps cross-correlate above 0.997 to $\ell = 6000$.
The reason is that the published shells are stored in the image frame. An independent check on the suite's halo catalogue found that for the 20,000 most massive haloes on plane 16 the mean shell $1 + \delta$ is 6.99 at their image positions and 4.55 at their true positions (random-offset controls 4.09 and 4.24), and that the catalogue's image-minus-true offsets grow with distance as ray deflections do (0.59, 0.73, 1.09 arcmin rms on planes 5, 9, 16). The data page does not say so. Consequences:

- `deflect_rays=False` through the published shells is a like-for-like comparison with GRayTrix, and its $2 \times 10^{-8}$ agreement validates the distortion-matrix propagation, the parallel-transported frame and the rotation.
- Full ray tracing, or painting galaxies, through the published shells as if they were true-frame density applies lensing twice.
- The Born sum of the published shells already contains the first-order Born correction; Born against full tracing through them differs by the post-Born terms at second order, which is why the Takahashi numbers in the [earlier comparison](#takahashi-numbers) agree with the true-frame ones in order of magnitude.

The published shear has the opposite sign to GLASS's convention (flip $\gamma_1, \gamma_2$), and its B-mode power exceeds the rotation power by 3 to 16 times, which Takahashi et al. (2017, Appendix C) attribute to numerical E-to-B leakage. Both are noted in the [upstream notes](landscape/raytrace-upstream.md).

![Published maps against the Born sum and undeflected propagation through the image-frame shells](../figures/raytrace_takahashi.png)

*Top: power of the difference between the published convergence and the Born sum of the published shells (blue), and between the published convergence and `raytrace(..., deflect_rays=False)` through them (indigo). Bottom: rotation spectra, published and `raytrace` on top of each other, and the leading-order Pratten & Lewis (2016) prediction, which both follow to 5% for $\ell = 50$–$1500$ at $z_s \geq 0.5$.*

### Takahashi numbers

These were measured on the image-frame shells (Born sum against full tracing through them), so they are second-order estimates of the post-Born effect, with the higher small-scale power of a $2048^3$-particle simulation at `nside` 4096:

- **Convergence power:** Born and traced within $7.2 \times 10^{-4}$ for $\ell \le 6000$ and $z_s = 0.21$–2.05; $\Delta\chi^2 \le 0.010$ per bin to $\ell = 3000$.
- **Higher-order statistics**, two realisations (r000 / r001), 2-arcmin smoothing with shape noise: Born skewness high by $+1.67\sigma$ / $+1.69\sigma$ at $z_s = 2.05$ and $+0.32\sigma$ / $+0.31\sigma$ at 1.03; PDF $\Delta\chi^2$ 7.4 / 6.1 at 2.05. Without noise at $z_s = 2.05$: $+2.53\sigma$ / $+2.86\sigma$, PDF $\Delta\chi^2$ 22 / 25.
- **Tomography:** for a Euclid-like ten-bin sample (Smail $n(z)$ with $z_0 = 0.9/\sqrt 2$, equipopulated bins with photometric scatter $0.05(1+z)$, 30 arcmin$^{-2}$, $\sigma_e = 0.21$, $f_{\rm sky} = 0.36$) built from the 30 published source planes to $z = 2.94$, Born against tracing shifts the 55 spectra by $\Delta\chi^2 = 0.019$, 0.045, 0.054 to $\ell = 1500$, 3000, 5000; for a UNIONS-like single bin (median redshift near 0.65, 7 arcmin$^{-2}$, $\sigma_e = 0.29$, 3500 deg$^2$), by $2 \times 10^{-4}$. The 16-node Born weights against the thin-plane tracing shift the Euclid-like vector by 5.95, 8.80, 10.07: thin-plane simulations with 150 $h^{-1}$Mpc shells need the shell-thickness correction before Euclid-precision comparisons.
- **CMB lensing:** tracing the 42 shells (to $z = 7.1$) at `nside` 2048 to 9900 $h^{-1}$Mpc changes the convergence power by less than $2.4 \times 10^{-3}$ for $\ell \le 3000$, with no trend, in line with the $\lesssim 0.2\%$ Pratten & Lewis (2016) predict; the rotation spectrum peaks at $5 \times 10^{-12}$ near $\ell = 200$.

![Euclid-like tomographic auto-spectra, Born over ray traced](../figures/raytrace_tomography.png)

*Auto-spectrum ratios for the ten Euclid-like bins (Takahashi image-frame shells). All within $\pm 7 \times 10^{-4}$, fluctuating with $\ell$ in the same way for every bin: one realisation of the post-Born field, not a trend.*

![CMB-lensing convergence ratio and rotation spectrum](../figures/raytrace_cmb.png)

*Left: CMB-lensing convergence power over Born (Takahashi image-frame shells). Right: rotation spectra against the Born convergence spectrum; the published rotation also includes Gaussian planes from $z = 7.1$ to 1100.*

## What this means for `narcissus`

- **Two-point statistics:** the Born sum is accurate to $\Delta\chi^2 \le 0.007$ per Stage-IV bin (true-frame shells) and about 0.05 for a Euclid-like ten-bin vector; it stays the default.
- **Higher-order statistics** (PDF, skewness, peaks) of sources at $z \gtrsim 1.5$ on arcminute scales differ from ray tracing by one to a few Stage-IV standard deviations: use `raytrace`.
- **Source positions:** deflection changes nothing measurable if fields and positions refer to the same point, and a great deal if they do not.
- **Reference simulations:** know which frame the shells are in before ray tracing or painting through them; compare thin-plane simulations with `quadrature=False`.
- **Not tested here:** other suites. CosmoGridV1 (UFalcon) and the AbacusSummit lensing maps are, to our knowledge, Born integrations of their own shells, so they cannot test the Born approximation; HalfDome, MassiveNuS and DEMNUni were not downloaded or checked.

## Reproduce

```bash
export TAKAHASHI_DATA=<dir with allskymap_nres12r00{0,1}.delta_shell.dat and allskymap_nres12r000.zs*.mag.dat>
# true-frame shells
sbatch --account=<account> --gpus=a100:1 --mem=64G --time=01:30:00 slurm/run.sh python scripts/validate_raytrace.py pm --seed 100   # and --seed 101
sbatch --account=<account> --cpus-per-task=16 --mem=80G  --time=03:00:00 slurm/run.sh python scripts/validate_raytrace.py lognormal --seed 100
sbatch --account=<account> --cpus-per-task=32 --mem=96G  --time=03:00:00 slurm/run.sh python scripts/validate_raytrace.py trueframe --shells pm_seed100   # pm_seed101, lognormal_seed100
# Takahashi shells
sbatch --account=<account> --cpus-per-task=4  --mem=48G  --time=01:00:00 slurm/run.sh python scripts/validate_raytrace.py born         # --realisation 1 too
sbatch --account=<account> --cpus-per-task=32 --mem=150G --time=02:00:00 slurm/run.sh python scripts/validate_raytrace.py trace        # --realisation 1 too
sbatch --account=<account> --cpus-per-task=32 --mem=150G --time=02:00:00 slurm/run.sh python scripts/validate_raytrace.py trace --lens-lens-only
sbatch --account=<account> --cpus-per-task=32 --mem=200G --time=10:00:00 slurm/run.sh python scripts/validate_raytrace.py compare
sbatch --account=<account> --cpus-per-task=16 --mem=64G  --time=04:00:00 slurm/run.sh python scripts/validate_raytrace.py scatter --realisations 0 1
sbatch --account=<account> --cpus-per-task=8  --mem=24G  --time=01:00:00 slurm/run.sh python scripts/validate_raytrace.py theory
sbatch --account=<account> --cpus-per-task=32 --mem=120G --time=03:00:00 slurm/run.sh python scripts/validate_raytrace.py cmb
sbatch --account=<account> --cpus-per-task=32 --mem=230G --time=04:00:00 slurm/run.sh python scripts/validate_raytrace.py tracebins
sbatch --account=<account> --cpus-per-task=32 --mem=200G --time=08:00:00 slurm/run.sh python scripts/validate_raytrace.py bins
sbatch --account=<account> slurm/run.sh python scripts/plot_raytrace.py
```

The Takahashi realisations are public at `http://cosmo.phys.hirosaki-u.ac.jp/takahasi/allsky_raytracing/` (`nres12`; one 32 GB shell file per realisation, 3.2 GB per lensing map). Numbers are in `results/raytrace_trueframe.json`, `results/raytrace_takahashi.json`, `results/raytrace_scatter.json`, `results/raytrace_tomography.json`, `results/raytrace_cmb.json` and `results/raytrace_theory.json`.
