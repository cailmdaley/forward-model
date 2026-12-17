# `baryonify`: baryonification and gas painting of shells around halos

`baryonify` corrects an N-body shell for baryons at the map level, halo by halo, and paints the hot gas of the same halos onto maps.
It reimplements in JAX the map-level algorithm of BaryonForge (Anbajagane, Pandey & Chang 2024), with two halo profile sets: Schneider et al. (2019) (`model="s19"`, `S19_PARAMS`) and the component-wise model of Schneider et al. (2025, [arXiv:2507.07892](https://arxiv.org/abs/2507.07892); `model="s25"`, `S25_PARAMS`, used for map-level SZ painting in Kovač et al. 2026, [arXiv:2611.21733](https://arxiv.org/abs/2611.21733)).
`halo_table` tabulates three quantities on a grid of redshift, $M_{200c}$, and concentration from one parameter set:

- the radial displacement that turns the projected mass of a dark-matter-only halo into the baryonified one,
- the projected Compton-$y$ from hydrostatic pressure,
- the projected Thomson optical depth $\tau$.

In `model="s25"`, total matter includes relaxed collisionless matter (non-iterative relaxation), central and satellite stars, hot gas, and cold inner gas, while $y$ and $\tau$ use only the ionized hot-gas phase.

`baryonify_shell` moves the content of each pixel by the summed displacements of the halos around it, and conserves mass exactly.
`paint_shell` sums projected profiles at pixel centers (with optional signed per-halo `weights`).
`paint_ksz` paints the kinetic Sunyaev-Zel'dovich (kSZ) temperature shift $\Delta T_{\rm kSZ} = -T_{\rm CMB} \sum_h \tau_h(\theta) v_{{\rm los}, h} / c$ (default output in $\mu\text{K}$, positive $v_{\rm los}$ receding).
For lightcones without particle velocities, `linear_velocity_cls` computes exact non-Limber linear-theory angular spectra $(C_\ell^{\delta\delta}, C_\ell^{v\delta}, C_\ell^{vv})$ from the linear continuity equation, `linear_velocity_shells` draws constrained Gaussian line-of-sight velocity maps (in $\text{km}\,\text{s}^{-1}$) correlated with the matter shells, and `halo_velocities` interpolates them at halo positions.
This velocity field is strictly a linear-theory approximation; it omits nonlinear bulk-flow damping and small-scale velocity dispersion.
Everything from the profile parameters (and `v_los`) to the maps is differentiable, and the reverse pass doesn't store per-pair intermediates.
[`baryons`](baryons.md) suppresses the power spectrum; `baryonify` also changes the peaks and the one-point probability density function (PDF), but it needs halos.

**`narcissus` has no halo finder.**
For both operations, use an external halo lightcone from the same simulation as the shell.
Halos from [`sample_halo_galaxies`](clustering.md) are linearly biased Poisson draws, not the collapsed structures of the shell itself.
They're fine for painting $y$ and $\tau$.
Don't pass them to `baryonify_shell`, which would push mass out of places that contain no halo.
Their cross-correlation with the matter also lacks the one-halo term.
Their masses are $M_{200m}$, so convert them to $M_{200c}$.

## Usage

```python
from narcissus.fields import baryonify as bfy

pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M)               # host, once per catalog
paint_pairs = bfy.halo_pairs(cosmo, nside, theta, phi, z, M, min_pixels=0)
table = bfy.halo_table(bfy.S25_PARAMS, cosmo, z_nodes, M_nodes, c_nodes,
                       proj_cutoff=(chi_hi - chi_lo) / 2, model="s25")  # or S19_PARAMS, model="s19"
shell_bary = bfy.baryonify_shell(shell, pairs, table, z, M, c)
y = bfy.paint_shell(paint_pairs, table, z, M, c, field="y")
ksz = bfy.paint_ksz(paint_pairs, table, z, M, c, v_los)              # microkelvin; v_los in km/s

# Optional linear-theory velocities when the lightcone lacks particle velocities
cl_dd, cl_vd, cl_vv = bfy.linear_velocity_cls(cosmo, windows, lmax=192)
v_maps = bfy.linear_velocity_shells(delta_shells, cl_dd, cl_vd, cl_vv, latents, lmax=192)
v_los_lin = bfy.halo_velocities(v_maps[i], theta, phi)
```

Units are comoving Mpc and $M_\odot$ without $h$.
`baryonify_shell` and `paint_shell` interpolate the table multilinearly and clamp at its edges, so choose nodes that cover the catalog.
For the validation below, 2 redshifts × 20 masses × 6 concentrations per shell were enough.

## Validation

We compared `baryonify` with BaryonForge (c0326f6) on the BaryonForge example particle shell at `nside` 1024 ($0.213 < z < 0.240$), with 18,512 halos above $10^{14}\,M_\odot$ and 50.4 million halo–pixel pairs within $20 R_{200c}$.

- The pixel disks match `healpy.query_disc` exactly.
- Against BaryonForge run to convergence, the displacement tables agree to $5.1\times10^{-5} R_{200c}$ (displacements reach $0.20 R_{200c}$), $y$ to $4.6\times10^{-4}$, and $\tau$ to $1.5\times10^{-4}$.
  At its default precision, BaryonForge itself is 0.9% off in $y$.
- End to end, the two baryonified maps differ by $2.2\times10^{-4}$ rms, against a 0.60 rms change from baryonification.
  $C_\ell^{\rm bary}/C_\ell^{\rm orig}$ (0.82 at $\ell = 2000$) agrees to $1.3\times10^{-5}$ for $100 \le \ell \le 2000$.
  Peak counts above $\nu = 2$ agree to 0.34%, where baryons change them by 13%.
  The PDF agrees to $5.7\times10^{-4}$, and the $y$ map to $5.8\times10^{-5}$ of its maximum.
- Gradients with respect to $\log_{10} M_c$, $\theta_{\rm ej}$, and $\eta$ match central finite differences with a step of $3\times10^{-5}$, to $2.5\times10^{-5}$ for the map and $10^{-7}$ for $y$.
  The bilinear redistribution is piecewise linear, so a $10^{-3}$ step is 0.8% off.
- On 2 CPU threads, a new parameter set takes 4.5 s for the tables and 6.5 s for the map, against 32 s and 19 s for BaryonForge.
  Painting $y$ takes 1.8 s against 12 s, and pair finding adds 18 s once per catalog.
  Peak memory is 2.8 GB against 1.4 GB for BaryonForge, because `baryonify` stores every pair.

We computed these Schneider et al. (2019) numbers with `scripts/validate_baryonify.py`, `scripts/baryonify_reference.py` for the BaryonForge side, and `scripts/bench_baryonify.py`.

We validated `model="s25"`, `paint_ksz`, and the linear-theory velocity field on the same `nside` 1024 shell and on a 6-shell Gaussian ensemble (`scripts/validate_baryonify_s25_ksz.py` and `scripts/baryonify_s25_reference.py`, 2 CPU threads):

- Against converged BaryonForge `Schneider25` tables ($0.01 < R/R_{200c} < 10$), displacements agree to $1.16\times10^{-4} R_{200c}$ max ($3.3\times10^{-6}$ median; displacements reach $0.135 R_{200c}$), $y$ to $8.6\times10^{-4}$ max ($5.0\times10^{-5}$ median), and $\tau$ to $2.9\times10^{-4}$ max ($3.0\times10^{-5}$ median).
- End to end on the 18,512 halos, the S25 baryonified map differs by $2.0\times10^{-4}$ rms (against a 0.362 rms change from baryonification, exact mass conservation), the $y$ map by $4.9\times10^{-5}$ of its maximum ($2.5\times10^{-5}$ in sum), and the $\tau$ map by $2.8\times10^{-5}$ of its maximum ($1.7\times10^{-5}$ in sum).
- For 6 contiguous tophat shells ($0.2 \le z \le 0.8$, $\ell_{\max} = 192$, `nside` 128), `linear_velocity_cls` matches `theory.shell_cls(..., nonlinear=False)` to $1.3\times10^{-3}$ in $C_\ell^{\delta\delta}$, and matches direct `scipy.special.spherical_jn` quadrature to $1.2\times10^{-4}$–$5.2\times10^{-3}$ in $C_\ell^{vv}$ and $1.1\times10^{-5}$–$8.1\times10^{-4}$ in $C_\ell^{v\delta}$ for $\ell \in \{2, 10, 30, 80\}$.
  Across 24 Gaussian realizations, the mean $\hat{C}_\ell^{vv}/C_\ell^{vv}$ over $5 \le \ell \le 100$ is $0.995$ ($\chi^2/\text{dof} = 0.84$), with the expected infall signs ($C_\ell^{v_i \delta_{i+1}} > 0$ and $C_\ell^{v_i \delta_{i-1}} < 0$).
- Painting kSZ on the single shell with uncorrelated velocities at the 3D linear RMS ($\sigma_v = 315.8\,\text{km}\,\text{s}^{-1}$) matches the exact one-halo Hankel prediction for the same halos to a mean ratio of $0.971$ (max deviation $5.3\%$) over $300 \le \ell \le 1000$, giving $\mathcal{D}_{1000}^{\rm kSZ} = 8.20\times10^{-3}\,\mu\text{K}^2$ (one-halo model $8.43\times10^{-3}\,\mu\text{K}^2$) and $\mathcal{D}_{2000}^{\rm kSZ} = 1.39\times10^{-3}\,\mu\text{K}^2$.
  This single thin, high-mass slice is a small fraction of the full-lightcone late-time kSZ ($\mathcal{D}_{3000}^{\rm kSZ} \sim 1.5\text{–}3\,\mu\text{K}^2$, e.g. Shaw et al. 2012; Stein et al. 2020), which is dominated by lower-mass halos and higher redshifts.
  With the single-shell correlated linear velocity map ($\sigma_v = 202.5\,\text{km}\,\text{s}^{-1}$, reduced by radial averaging over the 106 Mpc shell), $\mathcal{D}_{1000}^{\rm kSZ} = 3.53\times10^{-3}\,\mu\text{K}^2$, scaling with $\sigma_v^2$.
- Velocity-weighted stacking around 1,500 halos ($2\text{–}5\times10^{14}\,M_\odot$) recovers the mean input $\tau(R)$ to $2.2\%$ median relative difference over $1.5\text{–}6\,\text{Mpc}$ with uncorrelated velocities; with correlated linear velocities it matches the core and sits above the one-halo profile beyond $3\,\text{Mpc}$ due to the coherent two-halo bulk flow.
- On the 500 most massive halos, S25 gradients match central finite differences to $6.0\times10^{-11}$–$2.9\times10^{-8}$ for $y$, $4.7\times10^{-11}$–$4.9\times10^{-10}$ for kSZ with respect to profile parameters ($0$ for $q_2$, which doesn't enter $\tau$), $6.6\times10^{-9}$ for kSZ with respect to $v_{\rm los}$, and $4.6\times10^{-6}$–$1.6\times10^{-4}$ for `baryonify_shell` (except $\theta_c$ at $2.6\times10^{-2}$, where the random-weight projection is tiny, $2.1\times10^{-8}$, near a piecewise-linear HEALPix boundary at step $10^{-6}$).
- On 2 CPU threads, S25 tables take 3.6 s (against 37.9 s converged and 10.0 s default in BaryonForge), baryonifying takes 6.7 s (against 11.4 s), painting $y$ or $\tau$ takes 1.9 s (against 8.9 s), painting kSZ takes 1.8 s, `linear_velocity_cls` takes 13.6 s (including compilation), and `linear_velocity_shells` takes 0.55 s for 6 shells.
  Peak RSS for the full validation script is 4.08 GB (against 1.50 GB for BaryonForge).

![Schneider et al. 2025 table residuals, linear-theory velocity spectra, single-shell kSZ power spectrum, and stacked kSZ optical-depth recovery](../figures/baryonify_s25_ksz_validation.png)

*Top: S25 table residuals against converged BaryonForge at median $(M, c)$, and ensemble-mean linear-theory velocity auto- and cross-spectra. Bottom: painted kSZ power against the exact one-halo prediction for the same halos, and velocity-weighted stacked $\tau(R)$ recovery.*

![Displacement and y tables against BaryonForge, shell power-spectrum ratio, the most massive halo's cutout before and after, and peak and PDF ratios](../figures/baryonify_validation.png)

*The tables, spectrum ratio, peaks, and PDF agree with BaryonForge's; in both codes the spectrum ratio turns up above $\ell \approx 1500$, probably from shot noise at two particles per pixel.*

## Limitations

- We validated `baryonify` at `nside` 1024 on one shell at $z \approx 0.23$, with halos above $10^{14}\,M_\odot$.
  We haven't validated it on GPU or at `nside` 4096, where the pair indices alone take about 7 GB.
- Both codes use the linear correlation function from `narcissus`, so the comparison doesn't check the two-halo term independently.
- `baryonify` evaluates profiles at pixel centers, without a pixel window.
  For halos smaller than four pixels, it baryonifies the four pixels around the halo center.
- We checked gradients only with respect to model parameters; `halo_pairs` fixes the halo positions.
- `model="s25"` matches BaryonForge's `Schneider25` normalization cutoff of `10 Mpc` and drops the constant-mass origin offset in `m_clm` caused by differentiating and re-integrating $\ln M_{\rm clm}$.
- `linear_velocity_shells` uses linear perturbation theory only; it underestimates small-scale velocity dispersion and doesn't replace particle or halo velocities from an N-body simulation.
- `baryonify` doesn't paint the cosmic infrared background (CIB), radio sources, or per-frequency tSZ.
