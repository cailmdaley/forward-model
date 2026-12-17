# `nbody`: matter shells from particle lightcones

## What it does

`nbody` builds the same full-sky matter shells as [`lognormal`](lognormal.md), but from particles moved by gravity instead of from a lognormal transform of their power spectra, so the shells carry the halos, filaments and voids that set the bispectrum, the one-point distribution and peak counts.
From a white-noise field and a linear power spectrum it draws Gaussian initial conditions in a periodic box, displaces a particle lattice with second-order Lagrangian perturbation theory (2LPT), and either stops there or evolves the particles with a particle-mesh (PM) N-body integrator.
The integrator is the kick-drift-kick scheme of FastPM (Feng et al. 2016), whose step factors make every step exact for linear growth, so a few steps already reach the right large-scale amplitude.
The observer sits at the origin of the box tiled periodically, so a box of side $L$ fills a lightcone many times deeper than $L/2$; each particle image moves along its trajectory to the time at which its distance equals the lightcone radius $\chi(a)$ and is painted there, with bilinear HEALPix weights, onto the shell that contains it.
Shell $s$ is the surface-density contrast $\Sigma/\bar\Sigma - 1$ of the matter between comoving distances `chi_edges[s]` and `chi_edges[s+1]`, the definition N-body lightcone products use; `shell_windows` gives the same shells as redshift windows, so [`theory`](theory.md) and [`lognormal`](lognormal.md) model them on the same footing and [`lensing`](lensing.md), [`clustering`](clustering.md) and [`condition`](condition.md) take the maps unchanged.

Everything is a JAX function of the white noise, the linear power spectrum and the cosmology ($\Omega_m$, $w_0$, $h$), and reverse-mode gradients with respect to all of them cost memory independent of the number of steps: painting has a hand-written adjoint, and the PM adjoint reconstructs earlier particle states by running the integrator backwards (as in `pmwd`, Li et al. 2022) rather than storing the trajectory.

Against the full-sky N-body lightcones of Takahashi et al. (2017), with $512^3$ particles in a $1000\,h^{-1}$Mpc box and 24 PM steps (24 s on one A100), the Born convergence at $z_s = 1.03$ has the reference power to within 2% for $140 \le \ell \le 300$, falls 5% short at $\ell = 450$ and 12% at $\ell = 900$ to 1450, and carries 81% to 87% of the reference skewness on 2 to 10 arcmin; lognormal shells given the reference power carry 48% to 54% of it with the usual shift of 1, and 92% to 96% with each shell's shift fitted to the N-body skewness; 2LPT carries 46% to 55%.

## Use it

```python
import jax
import jax.numpy as jnp
import numpy as np
from narcissus.cosmology import theory
from narcissus.fields import lensing, nbody

cosmo = theory.Cosmology(omega_m=0.279, omega_b=0.046, h=0.7, n_s=0.97, sigma_8=0.82, A_s=None, m_nu=0.0)
k = jnp.geomspace(1e-4, 50.0, 1024)                                    # Mpc^-1
pk = theory.linear_matter_power(cosmo, k, 0.0)                         # Mpc^3, or any tabulated P(k, z=0)
box, n = 1000.0 / 0.7, 512                                             # Mpc, particles per side
chi_edges = np.arange(21) * 150.0 / 0.7                                # 20 shells to 3000 Mpc/h

latents = jax.random.normal(jax.random.key(0), (n, n, n), dtype=jnp.float32)
delta = nbody.linear_field(latents, box, k, pk)                        # (n, n, n) at z = 0
shells = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048)
shells_lpt = nbody.lpt_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=2048)
# shells: (20, 12 * 2048**2) HEALPix RING surface-density contrast

windows = nbody.shell_windows(cosmo, chi_edges)                        # the same shells for theory / lognormal
```

`pm_shells` takes `n_steps_init` steps (default 4, uniform in $a$) from the 2LPT initial conditions at `a_init` (default 0.1) to the far edge of the lightcone, then one step per `shells_per_step` shells with step boundaries on shell edges; `mesh_factor` (default 2) sets the force mesh to `mesh_factor * n` cells per side.
`pm_particles` evolves the box to a single time and returns positions and momenta, and `lpt`, `linear_field`, `background` and `healpix_interp_weights` are the building blocks.
Run with `jax_enable_x64` on (the growth and distance tables are float64) and particle arrays in `float32`.

**Lensing.** The shells are top-hat in comoving distance, so pass their edges as the Born quadrature cells: `lensing.born_weights(chi_src, z_eff, w_lens, chi, h_over_h0, omega_m, chi_edges=chi_edges / d_hubble)`, with all distances in units of $c/H_0$ and `z_eff`, `chi`, `h_over_h0` at the shell mid-distances (`nbody.background` gives them in the same cosmology).

**Geometry and cost.** Particles are grouped into `n_blocks`$^3$ lattice blocks (default 8 per side), and only the block-replica pairs that can reach a shell are visited, assuming no particle moves more than `margin` (default 64 Mpc) from its lattice block; painting cost scales with the number of particle images in the lightcone, $\bar n\,V_{\rm lightcone}$, so a smaller box at fixed particle number costs more to paint.
Peak device memory is about $25\,$GiB for $512^3$ particles, a $1024^3$ mesh and 20 shells at `nside` 2048.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| Bilinear HEALPix weights, `nside` 4 to 64, poles included | `healpy.get_interp_weights` | $< 10^{-9}$ | `tests/test_nbody.py` |
| Linear growth $D_1(z)$, $z \le 5$ | exact $\Lambda$CDM integral | $< 10^{-6}$ relative | same |
| 2LPT displacements of two crossed plane waves | analytic | $< 10^{-12}$ | same |
| PM displacement at the fundamental mode after 3 steps from $a = 0.1$ | $D_1(a)\,\psi_1$ | $< 3 \times 10^{-3}$ | same |
| Gradients of `lpt_shells`, `pm_shells`, `pm_particles` and the force with respect to white noise and $\Omega_m$ | central finite differences | $< 2\%$ (shells), $10^{-4}$ (particles), $10^{-6}$ (force) | same |
| Lightcone shells, 20 shells to $z = 1.42$, two to six realisations | Takahashi et al. (2017) Gadget-2 lightcone `r000` | figure and table below | `results/nbody_validation.json` |
| Born convergence on the reference shells | the reference's ray-traced convergence | power within 1.5% for $\ell > 100$ (same realisation); skewness 1% above the ray-traced value of the same realisation | same |
| Shell power at $40 \le \ell \le 300$, reference and PM | CAMB halofit (Takahashi et al. 2012), non-Limber | within 4% | `results/nbody_lowell.json` |
| The same lightcone in `jax-fli` (PM, $256^3$ particles, $2000\,h^{-1}$Mpc box, mesh = particle grid, different white noise) | `nbody` with the same settings | convergence power within 5% at $\ell \le 450$, skewness within 2% | same |
| Box power spectrum, $256^3$ particles in $500\,h^{-1}$Mpc, 100 steps, mesh $2\times$, same white noise | `pmwd` with the same settings | 0.998, 1.000, 1.015 at $k = 0.1, 0.5, 1\,h$/Mpc | `scripts/bench_nbody.py compare` |

The reference is the full-sky Gadget-2 ray-tracing suite of Takahashi et al. (2017): WMAP9 cosmology, shells $150\,h^{-1}$Mpc thick from nested boxes with $2048^3$ particles each, HEALPix `nside` 4096.
Its public density shells are stored on the image-pixel grid: each pixel holds the density where the ray seen at that pixel crossed the shell (an independent comparison of the reference's halo catalogue with its shells shows this), so they are remapped by lensing by about an arcminute relative to the true-frame shells `nbody` paints; the effect on shell power and skewness at 2 to 10 arcmin is expected to be small but was not measured.
Every model below starts from the same linear power spectrum (the one the reference used), paints the same 20 shells (to $3000\,h^{-1}$Mpc, $z = 1.42$), and is compared at `nside` 1024 through the same Born weights, against source planes at $z_s = 0.64$ (with 7 galaxies per arcmin$^2$ and shape noise 0.30 per component on 3500 deg$^2$, "UNIONS-like") and $z_s = 1.03$ (30 per arcmin$^2$, 0.26, 14000 deg$^2$, "Euclid-like").
The lognormal model is [`lognormal`](lognormal.md) fed every auto- and cross-spectrum measured on the reference shells, so it matches their two-point statistics by construction.
Particle shells carry the bilinear painting kernel, which lowers power by 3% at $\ell = 500$ and 9% at $\ell = 1000$ for shells painted at `nside` 2048 (`results/nbody_painting_window.json`); they are compared with the reference passed through the same kernel.

![Shell and convergence statistics of lognormal, 2LPT and PM shells against the N-body lightcone](../figures/nbody_validation.png)

*Against the Takahashi et al. N-body lightcone, Euclid-like source plane ($z_s = 1.03$). (a) Power of the shell at $z = 0.48$ against the reference realisation `r000`: PM with 24 steps stays within 1% to $\ell \approx 1000$ (the rise above is particle shot noise); 2LPT and 3-step PM lose power above $\ell \approx 150$ and 400. (b) Convergence power against the mean of 10 ray-traced reference realisations: lognormal follows `r000`, whose spectra it was given; PM with 24 steps falls 5% low at $\ell = 450$ and 12% at $\ell \ge 900$, set by the low-redshift shells. (c) Convergence skewness relative to the reference: lognormal and 2LPT carry half of it on every scale, PM with 8 or 24 steps 74% to 87%. (d) to (f) One-point distribution, peak counts and minimum counts relative to the reference; the grey band is the Euclid-like error from the scatter between the reference's 12 HEALPix base pixels, scaled to 14000 deg$^2$.*

| Model ($z_s = 1.03$) | $C_\ell^{\kappa\kappa}$ / ref. at $\ell$ = 227, 455, 911, 1447 | Skewness / ref. at 2', 5', 10' | Wall time per lightcone |
|---|---|---|---|
| lognormal, reference spectra | 1.00, 1.01, 0.99, 1.00 | 0.48, 0.50, 0.54 | 10 to 17 s on 8 CPU cores, after an 18 s solve |
| lognormal, reference spectra, shifts fitted to the reference skewness | 1.00, 1.01, 0.99, 1.00 | 0.92, 0.93, 0.96 | same as lognormal |
| 2LPT, $512^3$, $1000\,h^{-1}$Mpc | 0.71, 0.46, 0.23, 0.18 | 0.46, 0.48, 0.55 | 9.9 s on one A100 |
| PM, 3 steps | 0.83, 0.64, 0.45, 0.41 | 0.49, 0.50, 0.58 | 9.8 s |
| PM, 8 steps | 0.97, 0.92, 0.83, 0.81 | 0.74, 0.76, 0.81 | 11.9 s |
| PM, 14 steps | 0.98, 0.94, 0.87, 0.87 | 0.81, 0.82, 0.86 | 16.0 s |
| PM, 24 steps | 0.99, 0.95, 0.88, 0.87 | 0.81, 0.83, 0.87 | 24.4 s |
| PM, 24 steps, $500\,h^{-1}$Mpc box ($0.98\,h^{-1}$Mpc spacing) | 0.98, 0.96, 0.92, 0.93 | 0.87, 0.88, 0.90 | 128 s |

![Convergence statistics against particle spacing, box size and code](../figures/nbody_resolution.png)

*Resolution and code. Halving the particle spacing (the $500\,h^{-1}$Mpc box) recovers part of the high-$\ell$ power and skewness; a force mesh equal to the particle grid loses power above $\ell \approx 300$; at $3.9$ to $7.8\,h^{-1}$Mpc spacing particle shot noise dominates above $\ell \approx 500$. `jax-fli` (dashed) and `nbody` (solid) at the same settings agree.*

**Lognormal shells with tuned shifts.** A lognormal shell $\delta = \lambda\,(e^{g - \sigma_g^2/2} - 1)$ has reduced skewness $S_3 = 3/\lambda + \sigma^2/\lambda^3$, so with $\lambda = 1$ it has about half the skewness of N-body shells at arcminute scales. Setting each shell's shift so that this formula matches the reference shell's pixel variance and skewness at `nside` 1024 (3.4 arcmin) gives $\lambda = 0.78$ for the nearest shell, falling to 0.53 at $z \approx 1$; the spectra are still matched exactly (`lognormal_shells(..., shifts=...)`), no Gaussian spectrum turns negative, and positive definiteness needs the same cross-spectrum shrinkage at 12 multipoles as with $\lambda = 1$. The convergence then carries 92%, 93% and 96% of the reference skewness at 2, 5 and 10 arcmin (Euclid-like plane; 87% to 88% for the UNIONS-like one), its peak counts follow the reference to within 5% up to $\nu \approx 4$ and its minimum counts for $\nu < 1.5$, and its one-point distribution to within 10% for $-1.8 < \nu < 4.5$ (figure below).
What it costs: the field cannot fall below $-\lambda$, while 0.1% (nearest shell) to 2% ($z \approx 0.3$ to 0.5) of the reference's pixels are emptier than that, so the convergence distribution has too few pixels below $\nu \approx -2$ (40% of the reference at $\nu = -2.6$); and one shift per shell does not hold across scales: calibrated at 3.4 arcmin, the shells at $z = 0.48$ and 0.91 are 25% and 38% too skewed at 10 arcmin, while the nearest shells stay 15% short. Shifts predicted without the N-body skewness, from tree-level perturbation theory ($S_3 = 36/7 - \tfrac{3}{2}(n + 2)$ for the shell spectra smoothed at 10 arcmin), are 0.75 to 1.12 and raise the convergence skewness only to 58% to 64% of the reference. The shifts were fitted to the one-point moments of the same reference realisation the convergence is compared with.

![Shifted lognormal shells against lognormal, PM and the N-body reference](../figures/nbody_lognormal_shifts.png)

*Euclid-like source plane. (a) Convergence skewness against the reference: shift 1 (teal) carries half of it, shifts from perturbation theory (orange) 60%, shifts fitted to the reference shells' pixel skewness (indigo) 92% to 96%, more than PM with 24 steps (saffron). (b) One-point distribution at 5 arcmin: the fitted shifts follow the reference except below $\nu \approx -2$, where the floor $\delta > -\lambda$ empties the deepest voids, and in the far positive tail. (c, d) Peak and minimum counts at 5 arcmin with shape noise; the grey band is the Euclid-like error.*

**The reference at large scales.** Every particle model has 2% to 5% more convergence power than the reference at $\ell = 30$ to 130. The reference builds its lightcone from separate N-body boxes, one per three shells ($450\,h^{-1}$Mpc), with independent initial conditions, so shells in different boxes are uncorrelated: the correlation coefficient of adjacent shells drops to zero at every box edge (figure below, b), where a single simulation keeps 3% to 7% at $60 \le \ell \le 160$. Removing the cross-box shell correlations from the PM spectra lowers its convergence power by 2.6% to 4.8% at $\ell = 50$ to 130 and 1% to 2% at $\ell = 130$ to 230, which accounts for the excess (c). Shell by shell, both the reference and PM in boxes of 1000 and $2000\,h^{-1}$Mpc are within 4% of the halofit theory (CAMB, Takahashi et al. 2012, without the Limber approximation) at $40 \le \ell \le 300$ and within 1% of each other (a); PM in a $500\,h^{-1}$Mpc box is 6% to 8% low at $40 \le \ell < 100$ because the box lacks the longest modes. The large-scale excess is therefore neither box replication nor missing long modes on the `nbody` side.

![Large-scale shell and convergence power: theory, the reference's box edges, and the convergence power they remove](../figures/nbody_lowell.png)

*(a) Mean shell power over the 16 shells at $z = 0.29$ to 1.37 relative to halofit theory: the reference and PM in 1000 and $2000\,h^{-1}$Mpc boxes agree with theory to 4% and with each other to about 1%; a $500\,h^{-1}$Mpc box is short of the longest modes. (b) Correlation coefficient of adjacent shells at $60 \le \ell \le 160$: the reference's vanishes at each of its box edges (grey). (c) Convergence power of PM over the reference (solid) and the ratio of PM's convergence power with and without the correlations that cross the reference's box edges (dashed).*

**Which model for which survey.** Measured against the reference's survey errors (`results/nbody_validation.json`, `models.*.kappa.*`):

- **Two-point statistics**: lognormal reproduces any input spectra by construction; PM with 24 steps at $1.95\,h^{-1}$Mpc spacing stays within the UNIONS-like Gaussian error up to $\ell \approx 320$ and falls 5% short at $\ell = 450$ and 12% at $\ell \ge 900$. Its 2% to 5% excess at $\ell = 30$ to 130 is the reference's deficit (next paragraph), not the model's. To model cosmic-shear power to $\ell = 2000$ a particle lightcone needs sub-Mpc force resolution near the observer, or a correction.
- **Higher-order statistics**: lognormal shells with tuned shifts (below) come closest: their convergence skewness is within 1.4 to 1.6 noisy-map standard deviations of the reference for the UNIONS-like survey, and peak and minimum counts within 1.8 and 0.8; for the Euclid-like survey they are still off by 2 to 7 standard deviations in skewness and about 4 in peaks and minima. PM with 24 steps at $1.95\,h^{-1}$Mpc spacing is off by 3 to 5 (UNIONS-like) and 9 to 19 (Euclid-like) in skewness and 4 and 13 in peaks, and halving the particle spacing only partly closes that. Lognormal shells with shift 1 and 2LPT carry half the reference skewness on every scale. For higher-order statistics, a shift-tuned lognormal is the cheapest useful model at UNIONS-like precision, but its shifts come from an N-body run (perturbation theory does not predict them), it has no halos and its voids are floored; at Euclid-like precision none of these models is accurate, and simulation-based inference must still be calibrated against N-body runs.
- **Time steps**: PM converges by about 14 steps in the lightcone; 8 steps lose 5% of power at $\ell \approx 450$, and 3 steps are no better than 2LPT.

Reproduce (the reference shells are downloaded from the Takahashi et al. site first; see the script's docstring). The scripts keep their intermediate files under the directory named by the environment variable `NBODY_WORK`, which must be set (exported to the jobs) before running them:

```bash
sbatch --account=<account> --cpus-per-task=4 --mem=24G --time=01:00:00 slurm/run.sh python scripts/validate_nbody.py truth
sbatch --account=<account> --gpus=a100:1 --mem=64G --time=01:00:00 slurm/run.sh python scripts/validate_nbody.py simulate --n 512 --box 1000 --name pm-n512-L1000
sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=01:00:00 slurm/run.sh python scripts/validate_nbody.py lognormal
sbatch --account=<account> --cpus-per-task=4 --mem=32G --time=01:00:00 slurm/run.sh python scripts/validate_nbody.py window
sbatch --account=<account> --cpus-per-task=4 --mem=32G --time=01:00:00 slurm/run.sh python scripts/validate_nbody.py compare --name pm-n512-L1000
python scripts/plot_nbody.py
```

The same lightcone in other codes, and box and gradient benchmarks against JaxPM, `pmwd`, `jax-fli` and FastPM, are on the [landscape page](../validation/landscape/beyond-lognormal.md).

## Limits

- **Force resolution sets the small-scale accuracy.** PM forces are softened at the mesh cell; with $512^3$ particles the shells below $z \approx 0.3$ lose 20% to 45% of their power at $\ell \ge 450$, and convergence power and skewness fall short accordingly. Smaller boxes resolve more but repeat structure and cost more to paint; no sub-grid correction (such as potential-gradient descent, Dai et al. 2018) is applied.
- **Replicated box.** The periodic tiling repeats structure along directions more than $L$ apart, which can add spurious correlation between distant parts of the sky; we see no effect of it on shell or convergence power at $\ell \ge 30$ between boxes of 1000 and $2000\,h^{-1}$Mpc, while a $500\,h^{-1}$Mpc box loses 6% to 8% of the shell power at $40 \le \ell < 100$ for lack of long modes.
- **Shot noise.** Particle shot noise, $4\pi / N_{\rm shell}$ per shell, is not subtracted; it raises the power of distant shells by 4% to 19% at $\ell \ge 1400$ at $512^3$ in $1000\,h^{-1}$Mpc.
- **Painting kernel.** Bilinear painting is continuous in the particle positions, so the maps are differentiable, but it smooths them like a one-pixel tent filter (power down 9% at $\ell = $ `nside` for maps painted at `nside`); paint at twice the `nside` you analyse.
- **Lognormal is the cheaper alternative only with N-body shifts.** Tuned shifts make lognormal shells match the N-body skewness better than this PM does, but the shifts must come from N-body shells, hold at one angular scale per shell, and floor the voids at $-\lambda$; PM needs none of that and also models halos, but loses small-scale power to its force resolution.
- **Physics.** Collisionless matter only: no baryons, massive neutrinos or radiation in the dynamics or the background ($\Omega_m$ and $w_0$ only). Shells use the observer's lightcone without redshift-space distortions.
- **Reverse mode only.** The custom adjoints do not support forward-mode differentiation (`jax.jvp`, `jax.jacfwd`).
- **Static geometry.** Shell edges, box size, particle number, `nside` and the block layout are static; a different set recompiles. Particles displaced more than `margin` from their lattice block are not painted.
- **Single device.** No multi-GPU decomposition; one 40 GB A100 holds the forward lightcone with $512^3$ particles and the gradient up to about $448^3$ particles with a mesh equal to the particle grid.
