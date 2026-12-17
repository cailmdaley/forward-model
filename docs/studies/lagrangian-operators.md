# Lagrangian operators: hybrid bias, alignments and diffuse electrons from particle lightcones

A particle in an [`nbody`](../tools/nbody.md) lightcone remembers where it started.
With `operators`, each particle carries functions of the linear field at its initial lattice site $\mathbf q$, scaled by the linear growth $D_1(a)^n$ at its lightcone crossing, and the painter returns one basis shell per operator: the painted sum of that weight divided by the mean number of particles per pixel.
Any model linear in these operators is a linear combination of the basis, so its parameters change without repainting and its gradients are exact.
It is the field-level form of hybrid effective field theory (Modi, Chen & White 2020; Kokron et al. 2021), of its shape counterpart (Chen & Kokron 2023; HYMALAIA, Maion et al. 2024; Kokron, Ivanov & Sullivan 2026) and of the diffuse-gas model of Raikman et al. (2026).
No public code paints these operators on a lightcone; we wrote them in JAX on the existing painter, following `montecosmo`'s `lagrangian_bias` and `anzu`.

| Operator | Particle weight | Shell |
|---|---|---|
| `"1"` | $1$ | $1 + \delta_m$ |
| `"delta"` | $D\,\delta_L$ | scalar |
| `"delta2"` | $D^2(\delta_L^2 - \langle\delta_L^2\rangle)$ | scalar |
| `"s2"` | $D^2(s^2 - \langle s^2\rangle)$, $s^2 = s_{ab}s_{ab}$ | scalar |
| `"nabla2delta"` | $D\,\nabla^2\delta_L$ (Mpc$^{-2}$) | scalar |
| `"s"`, `"delta_s"`, `"s_s"` | $D\,s_{ab}$, $D^2\delta_L s_{ab}$, $D^2 s_{ac}s_{cb}$ | spin 2 |
| `"t"` | $D^2 t_{ab}$, $t_{ab} = \tfrac27\mathcal D_{ab}\mathcal G_2$, $\mathcal G_2 = s^2 - \tfrac23\delta_L^2$ | spin 2 |
| `"nabla2s"` | $D\,\nabla^2 s_{ab}$ (Mpc$^{-2}$) | spin 2 |

Here $\mathcal D_{ab}(\mathbf k) = k_ak_b/k^2 - \delta_{ab}/3$, $s_{ab} = \mathcal D_{ab}\delta_L$, and every derivative is spectral.
$t_{ab}$ is the velocity shear, the trace-free part of the second-order displacement gradient, $\tfrac43{\rm TF}[\partial_a\Psi^{(2)}_b]$.
`nbody` projects a tensor at each particle's own crossing direction onto the HEALPix spin-2 pair $(O_{\phi\phi} - O_{\theta\theta}, -2O_{\theta\phi})$, the sign and normalization in which the tidal tensor of a shell is the shear of a convergence equal to its density.
In that convention the E mode of a tensor whose cross-spectrum with the density is $\langle O_{ab}\delta\rangle = \mathcal D_{ab}X$ has $C^{E\delta}_\ell \simeq -X$ (Limber), as `lensing` has $E = -\kappa$.

## Usage

```python
from narcissus.fields import alignments, baryons, nbody
from narcissus.galaxies import clustering

ops = nbody.SCALAR_OPERATORS + nbody.SPIN2_OPERATORS
basis = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024, operators=ops)
# basis["delta2"]: (S, npix); basis["s"]: (S, 2, npix); basis["1"] - 1 is pm_shells without operators

delta_g = clustering.hybrid_bias(basis, b1=1.0, b2=0.5, bs=-0.3, bnabla=0.0)   # Lagrangian biases
c_s = alignments.nla_amplitude(cosmo, z_eff, a_ia=1.0)                         # (S,)
ia_alm = alignments.lagrangian_intrinsic_shear_alm(basis, c_s, c_ss=0.5 * c_s, c_t=0.2 * c_s, lmax=2047)
delta_e = baryons.diffuse_electron_shells(basis, b1=-0.05, cf2=(0.5 / h) ** 2, chi_edges=chi_edges, lmax=2047)
```

- `clustering.hybrid_bias`: $\delta_g = \delta_m + b_1 O_\delta + \tfrac{b_2}{2} O_{\delta^2} + b_s O_{s^2} + b_\nabla O_{\nabla^2\delta}$, the convention of `anzu` and `aemulus_heft`. On large scales the Eulerian biases of [`spectra.NumberCounts`](../tools/spectra.md) are $1 + b_1$, $b_2 + \tfrac{8}{21}b_1$, $2b_s - \tfrac47 b_1$ and $b_{k^2} = -b_\nabla$: the painted $\nabla^2\delta$ shell is $-k^2\delta_L$, and on the box below $P_{\nabla^2\delta,m}/P_{\delta,m} = -k^2$ to ⟨⟩ at $k < 0.2\,h$/Mpc.
- `alignments.lagrangian_intrinsic_shear_alm`: $\gamma^I = c_s\Gamma_s + c_{\delta s}\Gamma_{\delta s} + c_{ss}\Gamma_{ss} + c_t\Gamma_t + c_{\nabla^2 s}\Gamma_{\nabla^2 s}$, shaped like `tatt_intrinsic_shear_alm`'s output and taking the same `weights`. With $c_s$ = `nla_amplitude` the linear term is NLA on large scales. The shells are particle weighted, so density weighting comes from the dynamics; on large scales TATT's $C_{1\delta} \approx c_s + c_{\delta s}$ and $C_2 \approx c_{ss}$. Kokron, Ivanov & Sullivan's Galileon basis is a relabelling: $c_{\mathcal G^s} = c_{ss}$, $\delta s$ shifted by $c_{ss}/3$.
- `baryons.diffuse_electron_shells`: $\delta_e = \delta_m/(1 + c_f^2k^2) + b_1 O_\delta$ (Raikman et al. Eq. 8, the advected $b_1$ term unfiltered), filtered per shell with the Lorentzian averaged over the shell's volume at $k = (\ell + 1/2)/\chi$. Raikman et al. quote $k$ in $h$/Mpc, so their $c_f$ is in Mpc/$h$; `cf2` is in Mpc$^2$.

A nonzero coefficient of an operator missing from `basis` raises.
`lpt_shells` takes the same `operators`.
Each particle carries only the linear-field columns its operators read, from none (`"1"`) to 19 floats (all ten), and the output grows by one shell per scalar and two per tensor.
Gradients flow to the white noise, the linear power spectrum and the cosmology through the existing step-reversing adjoint.

## Results

⟨results⟩

## Operators we omit

⟨omit⟩

## Limits

⟨limits⟩
