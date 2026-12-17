# Lagrangian operators: hybrid bias, alignments and diffuse electrons from particle lightcones

A particle in an [`nbody`](../tools/nbody.md) lightcone remembers where it started.
With `operators`, each particle carries functions of the linear field at its initial lattice site $\mathbf q$, scaled by the linear growth $D_1(a)^n$ at its lightcone crossing, and the painter returns one basis shell per operator: the painted sum of that weight divided by the mean number of particles per pixel.
Any model linear in these operators is a linear combination of the basis, so its parameters change without repainting and its gradients are exact.
It is the field-level form of hybrid effective field theory (Modi, Chen & White 2020; Kokron et al. 2021), of its intrinsic-alignment counterpart (HYMALAIA, Maion et al. 2024; Kokron, Ivanov & Sullivan 2026) and of the diffuse-gas model of Raikman et al. (2026).
No public code paints these operators on a lightcone; they are written in JAX on the existing painter, following `montecosmo`'s `lagrangian_bias` and `anzu`.

| Operator | Particle weight | Shell |
|---|---|---|
| `"1"` | $1$ | $1 + \delta_m$ |
| `"delta"` | $D\,\delta_L$ | scalar |
| `"delta2"` | $D^2(\delta_L^2 - \langle\delta_L^2\rangle)$ | scalar |
| `"s2"` | $D^2(s^2 - \langle s^2\rangle)$, $s^2 = s_{ab}s_{ab}$ | scalar |
| `"nabla2delta"` | $D\,\nabla^2\delta_L$ (Mpc$^{-2}$) | scalar |
| `"s"`, `"delta_s"`, `"s_s"` | $D\,s_{ab}$, $D^2\delta_L s_{ab}$, $D^2 s_{ac}s_{cb}$ | spin 2 |

Here $s_{ab}(\mathbf k) = (k_ak_b/k^2 - \delta_{ab}/3)\,\delta_L(\mathbf k)$ with spectral derivatives.
A tensor is projected at each particle's own crossing direction onto the HEALPix spin-2 pair $(O_{\phi\phi} - O_{\theta\theta}, -2O_{\theta\phi})$, the sign and normalisation in which the tidal tensor of a shell is the shear of a convergence equal to its density.

## Usage

```python
from narcissus.fields import alignments, baryons, nbody
from narcissus.galaxies import clustering

ops = ("1", "delta", "delta2", "s2", "nabla2delta", "s", "delta_s", "s_s")
basis = nbody.pm_shells(cosmo, delta, box_size=box, chi_edges=chi_edges, nside=1024, operators=ops)
# basis["delta2"]: (S, npix); basis["s"]: (S, 2, npix); basis["1"] - 1 is pm_shells without operators

delta_g = clustering.hybrid_bias(basis, b1=1.0, b2=0.5, bs=-0.3, bnabla=0.0)   # Lagrangian biases
c_s = alignments.nla_amplitude(cosmo, z_eff, a_ia=1.0)                         # (S,)
ia_alm = alignments.lagrangian_intrinsic_shear_alm(basis, c_s, c_delta_s=0.0, c_ss=0.5 * c_s, lmax=2047)
delta_e = baryons.diffuse_electron_shells(basis, b1=-0.1, cf2=0.5**2, chi=chi_mid, lmax=2047)
```

- `clustering.hybrid_bias`: $\delta_g = \delta_m + b_1 O_\delta + \tfrac{b_2}{2} O_{\delta^2} + b_s O_{s^2} + b_\nabla O_{\nabla^2\delta}$, the convention of `anzu` and `aemulus_heft`. On large scales the Eulerian biases of [`spectra.NumberCounts`](../tools/spectra.md) are $1 + b_1$, $b_2 + \tfrac{8}{21}b_1$ and $2b_s - \tfrac47 b_1$.
- `alignments.lagrangian_intrinsic_shear_alm`: $\gamma^I = c_s\Gamma_s + c_{\delta s}\Gamma_{\delta s} + c_{ss}\Gamma_{ss}$, shaped like `tatt_intrinsic_shear_alm`'s output and taking the same `weights`. With $c_s$ = `nla_amplitude` the linear term is NLA on large scales; the shells are particle weighted, so density weighting comes from the dynamics and on large scales TATT's $C_{1\delta} \approx c_s + c_{\delta s}$, $C_2 \approx c_{ss}$.
- `baryons.diffuse_electron_shells`: $\delta_e = \delta_m/(1 + c_f^2k^2) + b_1 O_\delta$ (Raikman et al. Eq. 8), filtered per shell at $k = (\ell + 1/2)/\chi$.

`lpt_shells` takes the same `operators`.
Each particle carries 9 extra floats (`nbody.lagrangian_fields`); the quadratic tensors are formed at painting time, and the output grows by one shell per scalar and two per tensor.
Gradients flow to the white noise, the linear power spectrum and the cosmology through the existing step-reversing adjoint.

## Results

**Box against hybrid-EFT codes.** Paired fixed-amplitude PM boxes ($192^3$ particles in $384\,h^{-1}$Mpc, 20 steps to $z = 0.5$) paint the scalar operators on a mesh, and their ten auto- and cross-spectra are compared with the Aemulus-ν HEFT emulator (`aemulus_heft`) and one-loop LPT (`velocileptors`) at the same cosmology.
In units of $\sqrt{P_{ii}P_{jj}}$, every pair agrees within ±4% at $k < 0.2\,h$/Mpc, the size of the pair half-difference there.
$s^2\times1$ and $s^2\times\delta$ stay within 2% to $k = 1\,h$/Mpc (RMS 1.6% and 2.0%); the matter, $\delta$ and $\delta^2$ terms drift to −3% to −6% at $k = 0.6$ and −8% at $0.9\,h$/Mpc, the PM force resolution seen on the [`nbody`](../tools/nbody.md) page; $s^2\times\delta^2$ and $s^2\times s^2$ sit 5% to 10% low at $k = 0.4$–$0.9$ (RMS 8% to 9%), the lattice resolution of the quadratic operators.

**Lightcone against theory.** A PM lightcone ($192^3$ particles in $600\,h^{-1}$Mpc, `nside` 256, 13 shells of $100\,h^{-1}$Mpc to $z = 0.47$) paints all eight operators.
The 600 Mpc/h box makes single-shell spectra scatter by 10% to 15% against theory at $\ell < 60$, so the checks use ratios in which the realisation cancels.

- *Linear operator.* $C^{1\delta_L}/C^{\delta_L\delta_L}$ is 0.98 to 1.00 at $\ell \le 20$ on every shell above $z = 0.1$, the large-scale limit $\langle\delta_m\delta_L\rangle = \langle\delta_L\delta_L\rangle$.
- *Hybrid bias.* For $(b_1, b_2, b_s) = (1, 0.5, -0.3)$, painted $C^{gg}$ over the one-loop Eulerian prediction of `spectra`, divided by the same ratio for matter against HMcode-2020, is 1.042, 1.016 and 1.012 at $z = 0.12$, 0.23 and 0.39 (mean over $\ell = 10$–100).
- *Alignments.* The E mode of `"s"` correlates with NLA of the painted matter (`intrinsic_shear_alm`) at 0.92 to 0.96 for $\ell = 10$–100, and its B/E is below 0.8%. Its cross-spectrum with the spherical Kaiser–Squires shear of the `"delta"` shell, over that shear's auto-spectrum, is the fraction $\langle k_\perp^2/k^2\rangle$ of transverse modes in a $100\,h^{-1}$Mpc shell to within 3% to 9% at $\ell = 10$–40 above $z = 0.15$ (0.91 to 0.97): a 3D tidal field projected on a thick shell is weaker than the 2D shear of the projected density, and NLA's flat-shell construction misses this at $\ell \lesssim 50$.
- *Non-Gaussianity.* TATT in `alignments` draws its quadratic terms as the part correlated with the shell density plus a Gaussian residual; that residual has E-map skewness within ±0.03 at `nside` 128. The same residual of the painted `"delta_s"` has skewness −0.26 to −0.02 falling with redshift, and of `"s_s"` −0.07 rising to +0.08, which TATT cannot produce.

**Cost.** On the lightcone above, 2 CPU threads, painting all eight operators takes 486 s against 364 s for the matter alone (1.33×) and peaks at 9.8 GB against 8.9 GB resident memory (+10%). The reverse-mode gradient through every operator matches central finite differences on a $16^3$ box to 0.07% (2LPT) and 0.2% (PM) in the white noise and $10^{-5}$ in $\Omega_m$; `tests/test_nbody.py::test_operator_shells_and_gradients` asserts it. The gradient's cost on the lightcone was not benchmarked.

![Lagrangian operator basis against Aemulus-ν and theory](../figures/lagrangian_operators.png)

*(a, b) Box basis spectra against the Aemulus-ν emulator; (c) the linear operator on lightcone shells; (d) hybrid-bias $C^{gg}$ against one-loop theory, with the realisation divided out; (e) the tidal term against the expected transverse fraction and NLA; (f) E-map skewness of the quadratic alignment terms beyond their correlation with matter, painted and TATT.*

Reproduce (about an hour on 2 threads; the reference step needs a Python with `aemulus_heft`, `velocileptors` and `pyyaml`):

```bash
python scripts/validate_lagrangian_operators.py box
/path/to/refvenv/bin/python scripts/validate_lagrangian_operators.py reference
python scripts/validate_lagrangian_operators.py lightcone
python scripts/validate_lagrangian_operators.py bench none
python scripts/validate_lagrangian_operators.py bench 1,delta,delta2,s2,nabla2delta,s,delta_s,s_s
python scripts/validate_lagrangian_operators.py plot      # figure and results/lagrangian_operators.json
```

## Limits

- Resolution, not the model, limits agreement above $k \approx 0.4\,h$/Mpc: the PM force mesh for the matter-like terms and the Lagrangian lattice for the quadratic ones. Above $k \approx 0.95\,h$/Mpc (60% of the painted mesh's Nyquist frequency) aliasing dominates the $\delta^2$ auto-spectrum; quote box spectra below $0.9\,h$/Mpc at $2\,h^{-1}$Mpc spacing.
- Weighted particles carry shot noise $\langle w^2\rangle/\bar n$, a fair fraction of the `"delta"` shell's power at high $\ell$ in nearby shells with a few particles per pixel; it is not subtracted.
- The `"s"` shell's amplitude against the Kaiser–Squires shear of the `"delta"` shell falls below 90% of the transverse fraction above $\ell \approx 30$ at $z = 0.12$ and $\ell \approx 100$ at $z = 0.39$. We attribute this to advection, which breaks the relation between the advected tidal field and the tidal field of the advected density once displacements are comparable to the wavelength, plus the weighted shot noise above; it is the model, not an error, but there the Lagrangian alignment terms and NLA differ.
- Checked at one cosmology, $z \le 0.5$ and $192^3$ particles; `"nabla2delta"` is not compared against a reference code. Bias and alignment parameters for real samples must come from fits elsewhere (HYMALAIA; Raikman et al. for FLAMINGO gas).
- `quadratic_bias` in `clustering` and TATT in `alignments` remain for lognormal shells, which have no particles.
