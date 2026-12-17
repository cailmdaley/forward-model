# Lagrangian operators: hybrid bias, field-level alignments and diffuse electrons on particle lightcones

## What it does

[`nbody`](nbody.md) lightcones move particles from their lattice sites $\mathbf q$ to their lightcone crossings.
With `operators`, each particle also carries functions of the linear field at its own $\mathbf q$, scaled by the linear growth $D_1(a)^n$ at its crossing, and the painter returns one basis shell per operator: the painted sum of that weight, divided by the mean number of particles per pixel of the shell.
Any model linear in these operators is then a linear combination of the basis, so its parameters change without repainting and gradients with respect to them are exact.

| Operator | Particle weight | Painted as |
|---|---|---|
| `"1"` | $1$ | scalar, $1 + \delta_m$ |
| `"delta"` | $D\,\delta_L$ | scalar |
| `"delta2"` | $D^2(\delta_L^2 - \langle\delta_L^2\rangle)$ | scalar |
| `"s2"` | $D^2(s^2 - \langle s^2\rangle)$, $s^2 = s_{ab}s_{ab}$ | scalar |
| `"nabla2delta"` | $D\,\nabla^2\delta_L$ (Mpc$^{-2}$) | scalar |
| `"s"` | $D\,s_{ab}$ | spin 2 |
| `"delta_s"` | $D^2\,\delta_L s_{ab}$ | spin 2 |
| `"s_s"` | $D^2\,s_{ac}s_{cb}$ | spin 2 |

with $s_{ab}(\mathbf k) = (k_ak_b/k^2 - \delta_{ab}/3)\,\delta_L(\mathbf k)$, all derivatives spectral, and means over the box.
A tensor is projected on the sky at each particle's own crossing direction, as the HEALPix spin-2 pair $(O_{\phi\phi} - O_{\theta\theta}, -2O_{\theta\phi})$: the sign and normalisation in which the tidal tensor of a shell is the shear of a convergence equal to its density.
This is the field-level construction of the hybrid effective field theory of Modi, Chen & White (2020) and Kokron et al. (2021), of the hybrid Lagrangian alignment model HYMALAIA (Maion et al. 2024) and of Kokron, Ivanov & Sullivan (2026), and of the diffuse-gas model of Raikman et al. (2026), with the operators following `montecosmo`'s `lagrangian_bias` and `anzu`; no public code paints them on a lightcone, so they are written here in JAX on the existing painter.

Three combinations are provided:

- **Hybrid Lagrangian bias**, `clustering.hybrid_bias`: $\delta_g = \delta_m + b_1 O_\delta + \tfrac{b_2}{2} O_{\delta^2} + b_s O_{s^2} + b_\nabla O_{\nabla^2\delta}$, the convention of `anzu` and `aemulus_heft`. On large scales the Eulerian biases of [`spectra.NumberCounts`](spectra.md) are $1 + b_1$, $b_2 + \tfrac{8}{21}b_1$ and $2b_s - \tfrac47 b_1$.
- **Lagrangian intrinsic alignments**, `alignments.lagrangian_intrinsic_shear_alm`: $\gamma^I = c_s\Gamma_s + c_{\delta s}\Gamma_{\delta s} + c_{ss}\Gamma_{ss}$, returned as `(S or B, 2, nalm)` coefficients like `tatt_intrinsic_shear_alm`. With $c_s$ = `nla_amplitude`, the linear term is NLA on large scales. The painted fields are particle weighted, so density weighting comes from the dynamics: on large scales TATT's $C_{1\delta} \approx c_s + c_{\delta s}$ and $C_2 \approx c_{ss}$.
- **Diffuse electrons**, `baryons.diffuse_electron_shells`: $\delta_e = \delta_m/(1 + c_f^2k^2) + b_1 O_\delta$ (Raikman et al. 2026 Eq. 8), the filter applied per shell with $k = (\ell + 1/2)/\chi$.

RESULTS_SUMMARY

## Use it

```python
from narcissus.fields import alignments, baryons, nbody
from narcissus.galaxies import clustering

ops = ("1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s")
basis = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024, operators=ops)
# basis["delta2"]: (S, npix); basis["s"]: (S, 2, npix); basis["1"] - 1 is pm_shells without operators

delta_g = clustering.hybrid_bias(basis, b1=1.0, b2=0.5, bs=-0.3, bnabla=0.0)    # Lagrangian biases, scalars or (S,)
lam = clustering.expected_counts(delta_g, windows, z, nz, ngal)                   # clips 1 + delta_g at zero

z_eff = jnp.array([w.zeff for w in nbody.shell_windows(cosmo, chi_edges)])
c_s = alignments.nla_amplitude(cosmo, z_eff, a_ia=1.0)                            # (S,) NLA normalisation
ia_alm = alignments.lagrangian_intrinsic_shear_alm(basis, c_s, c_delta_s=0.0, c_ss=0.5 * c_s, lmax=2047,
                                                   weights=alignments.shell_nz_weights(windows, z, nz_src))

chi_mid = 0.5 * (chi_edges[1:] + chi_edges[:-1])
delta_e = baryons.diffuse_electron_shells(basis, b1=-0.1, cf2=0.5**2, chi=chi_mid, lmax=2047)   # cf2 in Mpc^2
```

`lpt_shells` takes the same `operators`.
Each particle carries 9 extra floats (`nbody.lagrangian_fields`), and the quadratic tensors are formed from them at painting time; the painter's output grows by one shell per scalar and two per tensor.
Gradients flow to the white noise, the linear power spectrum and the cosmology through the existing hand-written adjoints, and the basis shells are independent of the bias and alignment parameters.

## Checked against

CHECKS

![Lagrangian operator basis against the Aemulus-nu HEFT emulator and theory](../figures/lagrangian_operators.png)

FIGURE_CAPTION

Reproduce (about 40 minutes on 2 threads; scratch files under `$LAGOPS_WORK`; the reference step needs a Python with `aemulus_heft`, `velocileptors` and `pyyaml`):

```bash
python scripts/validate_lagrangian_operators.py box
/path/to/refvenv/bin/python scripts/validate_lagrangian_operators.py reference
python scripts/validate_lagrangian_operators.py lightcone
python scripts/validate_lagrangian_operators.py bench none
python scripts/validate_lagrangian_operators.py bench 1,delta,delta2,s2,nabla2delta,s,delta_s,s_s
python scripts/validate_lagrangian_operators.py plot
```

## Limits

LIMITS
