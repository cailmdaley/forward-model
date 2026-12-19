# Hybrid bias closure against an HOD oracle

This study checks the differentiable four-parameter hybrid Lagrangian bias expansion (`galaxies.clustering.hybrid_bias`) against a discrete halo-occupation-distribution (HOD) oracle (`galaxies.clustering.sample_halo_galaxies`) painted onto particle-mesh N-body lightcones (`fields.nbody.pm_shells`).
We run `galaxies.clustering.bias_closure` across 16 independent full-sky realizations at $0.3 \le z \le 0.5$ and compare the fitted galaxy auto-spectrum $C_\ell^{gg}$ and galaxy–matter cross-spectrum $C_\ell^{gm}$ against the HOD mocks and against a linear-only bias fit.

## Headline result

Across $12 \le \ell \le 456$ ($0.012 \le k \le 0.412\,h\,\mathrm{Mpc}^{-1}$), fitting $(b_1, b_2, b_s, b_\nabla)$ on $10 \le \ell \le 250$ plus a constant excess stochasticity $c_{\rm shot}$ matches the shot-noise-subtracted HOD $C_\ell^{gg}$ within **2.1%** on all measured scales (within **1.3%** for $\ell \ge 22$) and matches $C_\ell^{gm}$ within **1.0%** up to $\ell = 276$ ($k = 0.250\,h\,\mathrm{Mpc}^{-1}$) and within **2.5%** up to $\ell = 456$.
By contrast, a linear-only fit ($b_1$ plus $c_{\rm shot}$) tilts from $-2.4\%$ at $\ell = 13$ to $+10.5\%$ at $\ell = 456$ in $C_\ell^{gg}$ (and from $-1.2\%$ to $+4.0\%$ in $C_\ell^{gm}$).

Because the ensemble compares 16 full-sky mocks with $3.19 \times 10^7$ galaxies per sky on the same underlying matter realizations (cancelling cosmic variance), the paired standard error of the mean is only $0.1\%$ to $0.3\%$.
At that precision, a strict paired-$\chi^2$ test ($\mathrm{PTE} > 0.05$) detects the residual $0.6\%$ to $1.0\%$ mismatch above $\ell = 13$.

## Setup and usage

We evolve 16 independent Gaussian initial-condition boxes ($128^3$ particles, box side $L = 1024\,\mathrm{Mpc}$, `mesh_factor = 2`, 8 initial PM steps from $a_{\rm init} = 0.1$, 6 equal-comoving-distance lightcone shells covering $0.3 \le z \le 0.5$) with `nbody.pm_shells(..., operators=nbody.SCALAR_OPERATORS)` at `nside = 256` ($\ell_{\max} = 512$), using $\Omega_m = 0.315$, $\Omega_b = 0.049$, $h = 0.674$, $\sigma_8 = 0.811$, $n_s = 0.965$, and $m_\nu = 0$.
On each realization's matter shells `basis["1"] - 1`, `clustering.sample_halo_galaxies` draws central and satellite galaxies using Tinker et al. (2008) halo mass functions, Tinker et al. (2010) linear halo bias, and a Zheng et al. (2007) HOD ($\log_{10} M_{\min} = 12.3$, $\sigma_{\log M} = 0.3$, $\log_{10} M_0 = 12.3$, $\log_{10} M_1 = 13.5$, $\alpha_{\rm sat} = 1.0$, $11.75 \le \log_{10}(M_{200m}/M_\odot) \le 15.0$).
The sample has effective redshift $z_{\rm eff} = 0.411$, effective comoving distance $\chi_{\rm eff} = 1640.8\,\mathrm{Mpc}$, satellite fraction $f_{\rm sat} = 0.172$, analytic effective Eulerian bias $b_{\rm eff} = 1.3333$ (Lagrangian $b_1 = 0.3333$), mean count $3.190 \times 10^7$ galaxies per sky (analytic expectation $3.161 \times 10^7$), and Poisson shot noise $1/\bar{n} = 3.940 \times 10^{-7}\,\mathrm{sr}$.

To run the closure check on your own operator basis and oracle overdensity maps, call `clustering.bias_closure`:

```python
from narcissus.galaxies import clustering

res = clustering.bias_closure(
    proj_basis,          # dict of (n_real, npix) maps: "1", "delta", "delta2", "s2", "nabla2delta"
    delta_g,             # (n_real, npix) oracle galaxy overdensity maps
    ell_edges,           # bandpower edges
    lmax=512,
    lmin_fit=10,
    lmax_fit=250,
    shot_noise=shot,     # (n_real,) Poisson 1 / nbar in sr
)
print(res["coefficients"], res["c_shot"])
```

We reproduced all numbers in `validation/results/bias_closure.json` and the figure below on Narval (16 CPUs, 64 GB RAM, 816 s total wall time) with:

```bash
sbatch --account=def-waerbeke_cpu --cpus-per-task=16 --mem=64G --time=02:00:00 \
    --export=ALL,VENV=/project/def-waerbeke/cdaley/forward-model/.venv,HEALPY_DATAPATH=/project/def-waerbeke/cdaley/forward-model/.healpy_data \
    validation/slurm/run.sh python validation/validate_bias_closure.py --n-real 16 --n-threads 16
```

## Results

`clustering.bias_closure` solves the 4×4 harmonic-space field-level least-squares system over $10 \le \ell \le 250$ ($k \le 0.226\,h\,\mathrm{Mpc}^{-1}$), weighting each multipole by $2\ell + 1$.
A split-half check (fitting on the first 8 realizations only) returns nearly identical coefficients, confirming that the 4-parameter fit does not overfit.

| Fit | $b_1$ | $b_2$ | $b_s$ | $b_\nabla\;[\mathrm{Mpc}^2]$ | $c_{\rm shot}\;[\mathrm{sr}]$ | $\chi^2_{gg}$ ($\ell \le 215$, 12 dof) | $\chi^2_{gm}$ ($\ell \le 215$, 12 dof) | $\chi^2_{gg}$ ($\ell \le 456$, 15 dof) | $\chi^2_{gm}$ ($\ell \le 456$, 15 dof) |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid (16 skies) | `0.2992` | `-0.0793` | `0.0632` | `1.725` | `3.438e-7` | `112.2` | `149.7` | `241.3` | `2507.2` |
| Hybrid (first 8 skies) | `0.2994` | `-0.0769` | `0.0615` | `1.760` | — | — | — | — | — |
| Linear (16 skies) | `0.2789` | `0` | `0` | `0` | `3.478e-7` | `706.2` | `665.5` | `15662.8` | `7131.9` |

The positive higher-derivative term $b_\nabla = 1.725\,\mathrm{Mpc}^2$ contributes $-b_\nabla k^2 \delta_L < 0$, which tracks the scale-dependent damping from satellite NFW profiles (and PM shell smoothing).
The fitted $b_1 = 0.2992$ sits slightly below the analytic Tinker (2010) prediction $0.3333$ because `sample_halo_galaxies` clips $1 + b_h \delta_m$ at zero in deep underdensities on the `nside = 256` PM shells, and $b_2 = -0.0793$ absorbs part of that nonlinearity.
The constant excess stochasticity $c_{\rm shot} = 3.438 \times 10^{-7}\,\mathrm{sr}$ equals $87\%$ of the Poisson shot noise and captures the super-Poisson one-halo contribution from satellite pairs.
Adding $b_2$, $b_s$, and $b_\nabla$ reduces the cumulative paired $\chi^2$ at $\ell \le 456$ by $65\times$ for $C_\ell^{gg}$ and $2.8\times$ for $C_\ell^{gm}$.

The field-level cross-correlation coefficient $r_{cc}$ starts at `0.997` at $\ell = 13$, holds at `0.986` at $\ell = 101$ ($k = 0.091\,h\,\mathrm{Mpc}^{-1}$) and `0.957` at $\ell = 215$ ($k = 0.194\,h\,\mathrm{Mpc}^{-1}$), and drops to `0.843` at $\ell = 456$ ($k = 0.412\,h\,\mathrm{Mpc}^{-1}$) as uncorrelated one-halo satellite stochasticity grows relative to the two-halo signal.

![Hybrid Lagrangian bias against the HOD oracle](../figures/bias_closure.png)

*Ensemble-mean closure over 16 full-sky particle-mesh lightcones at $0.3 \le z \le 0.5$ (`validation/results/bias_closure.json`). Top: ratio of model galaxy auto-spectrum (plus $c_{\rm shot}$) to the shot-noise-subtracted HOD auto-spectrum. Middle: ratio of model galaxy–matter cross-spectrum to the HOD cross-spectrum. Bottom: field-level cross-correlation coefficient $r_{cc}$. The shaded band marks $\pm 5\%$ and the vertical dotted line marks the fit cutoff $\ell_{\max,\mathrm{fit}} = 250$ ($k = 0.226\,h\,\mathrm{Mpc}^{-1}$). Error bars show the standard error of the paired realization difference.*

## Limitations

- `sample_halo_galaxies` places halos on the PM matter shells using linear Eulerian Tinker (2010) bias with zero-clipping rather than running a halo finder directly on the N-body particles.
- The stochasticity model adds a single white-noise constant $c_{\rm shot}$ and does not include a $k^2$ one-halo scale-dependent term.
- `nbody.shell_windows` returns unnormalized `chi^2 / E(z)` radial weights, whereas `sample_halo_galaxies` integrates $\int W_s(z) n_h(z)\,dz$ directly assuming unit-height partition-of-unity windows; `validate_bias_closure.py` constructs unit-height top-hat windows from the shell edges before calling `sample_halo_galaxies`.
