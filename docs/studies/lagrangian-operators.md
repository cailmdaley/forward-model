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

- `clustering.hybrid_bias`: $\delta_g = \delta_m + b_1 O_\delta + \tfrac{b_2}{2} O_{\delta^2} + b_s O_{s^2} + b_\nabla O_{\nabla^2\delta}$, the convention of `anzu` and `aemulus_heft`. On large scales the Eulerian biases of [`spectra.NumberCounts`](../tools/spectra.md) are $1 + b_1$, $b_2 + \tfrac{8}{21}b_1$, $2b_s - \tfrac47 b_1$ and $b_{k^2} = -b_\nabla$: the painted $\nabla^2\delta$ shell is $-k^2\delta_L$, and on the box below $P_{\nabla^2\delta,m}/(-k^2P_{\delta,m})$ is 1.02, 1.09 and 0.96 at $k = 0.05$, 0.10 and $0.18\,h$/Mpc, falling to 0.64 at 0.34 as advection damps the painted operator.
- `alignments.lagrangian_intrinsic_shear_alm`: $\gamma^I = c_s\Gamma_s + c_{\delta s}\Gamma_{\delta s} + c_{ss}\Gamma_{ss} + c_t\Gamma_t + c_{\nabla^2 s}\Gamma_{\nabla^2 s}$, shaped like `tatt_intrinsic_shear_alm`'s output and taking the same `weights`. With $c_s$ = `nla_amplitude` the linear term is NLA on large scales. The shells are particle weighted, so density weighting comes from the dynamics; on large scales TATT's $C_{1\delta} \approx c_s + c_{\delta s}$ and $C_2 \approx c_{ss}$. Kokron, Ivanov & Sullivan's Galileon basis is a relabelling: $c_{\mathcal G^s} = c_{ss}$, $\delta s$ shifted by $c_{ss}/3$.
- `baryons.diffuse_electron_shells`: $\delta_e = \delta_m/(1 + c_f^2k^2) + b_1 O_\delta$ (Raikman et al. Eq. 8, the advected $b_1$ term unfiltered), filtered per shell with the Lorentzian averaged over the shell's volume at $k = (\ell + 1/2)/\chi$. Raikman et al. quote $k$ in $h$/Mpc, so their $c_f$ is in Mpc/$h$; `cf2` is in Mpc$^2$.

A nonzero coefficient of an operator missing from `basis` raises.
`lpt_shells` takes the same `operators`.
Each particle carries only the linear-field columns its operators read, from none (`"1"`) to 19 floats (all ten), and the output grows by one shell per scalar and two per tensor.
Gradients flow to the white noise, the linear power spectrum and the cosmology through the existing step-reversing adjoint.

## Results

We checked the basis three ways: on a periodic box against hybrid-EFT codes, on a lightcone against Limber projections of the same codes, and through the growth of each operator across lightcone shells.
`validation/validate_lagrangian_operators.py` produces every number below; `validation/results/lagrangian_operators.json` holds them.

**Box.** Paired fixed-amplitude PM boxes ($192^3$ particles in $384\,h^{-1}$Mpc, 20 steps to $z = 0.5$) carry the weights of `nbody._operator_channels`, the painter's own, with tensors projected with the line of sight along $z$.
Against the Aemulus-ν HEFT emulator (`aemulus_heft`), the RMS of $(P^{\rm PM}_{ij} - P^{\rm emu}_{ij})/\sqrt{P_{ii}P_{jj}}$ at $k < 0.3\,h$/Mpc is 1.9% to 2.2% for every pair involving matter, $\delta$ or a single quadratic operator, and 11% for $\delta^2\times\delta^2$, $s^2\times\delta^2$ and $s^2\times s^2$; the lowest $k$ bins, where the pairs still scatter, dominate both.
Above $k = 0.6\,h$/Mpc the matter-like terms drift low by 3% to 8%, the PM force resolution seen on the [`nbody`](../tools/nbody.md) page.
The tensors' E modes crossed with matter we compare with one-loop LPT for shapes (`spinosaurus`, Chen & Kokron 2023), times the fraction of transverse modes: $s$ agrees to 1% at $k < 0.35\,h$/Mpc; $t$ matches the theory's sign and its zero crossing near $k = 0.1\,h$/Mpc and sits at 0.83 of it at $k = 0.18$–0.26; $s_s$ is 0.77 to 0.99 there; $\delta s$ matches in sign above $k = 0.1$ (theory crosses zero at 0.06) and falls from 0.88 to 0.6 over $k = 0.12$–0.34.
For $\delta s$, $s_s$ and $t$ the residual over $k^2P_{\rm lin}$ is flat over $k = 0.1$–$0.5\,h$/Mpc ($-1.2$, $+0.1$ to $+0.2\,(h^{-1}{\rm Mpc})^2$): a counterterm, which `spinosaurus` fits carry and the painted bare operators do not.
For $\nabla^2\delta$ and $\nabla^2 s$ the reference is $-k^2$ times the linear operator, and the painted ones fall below it as advection damps them (0.89 for $\nabla^2 s$ at $k = 0.03$–0.25).

**Lightcone.** A PM lightcone ($128^3$ particles in $600\,h^{-1}$Mpc, `nside` 256, 13 shells of $100\,h^{-1}$Mpc to $z = 0.47$) paints all ten operators.
Single-shell spectra in a box this small scatter by 10% to 20% against theory at $\ell < 60$, so each check divides out the realisation.

- *Cross with matter, against Limber.* Each shell crossed with the painted matter, over the Limber projection of Aemulus-ν (scalars) or `spinosaurus` (tensors), divided by the same ratio for matter, averaged over $0.03 < k < 0.25\,h$/Mpc: $\delta$ 0.99 to 1.02 and $s$ 0.99 to 1.03 on the twelve shells above $z = 0.05$; $\nabla^2\delta$ 0.87 to 0.99 and $\nabla^2 s$ 0.87 to 1.01, damped by advection as in the box. The quadratic operators' cross-spectra with matter are small and realisation dominated: $\delta^2$ and $s^2$ scatter between 0.5 and 1.6, $s_s$ between 0.4 and 1.0, $t$ between 0.8 and 1.1 above $z = 0.25$, and $\delta s$ is meaningless because the theory crosses zero in the band.
- *Growth.* In the Limber limit a shell's $C_\ell$ times its volume at fixed $k$ scales as the shell average of $D^m$, with $m = 2$ for a linear operator and 4 for a quadratic one. Fitting $m$ to the auto-spectra at $k = 0.03$–$0.12\,h$/Mpc across eleven shells gives 1.97 to 2.30 for matter, $\delta$ and $s$; 3.98 to 4.22 for $\delta^2$, $s^2$, $\delta s$, $s_s$ and $t$; and 2.45 and 2.57 for $\nabla^2 s$ and $\nabla^2\delta$, steepened because advection damps them more at low redshift (Gaussian errors ±0.08). A wrong power of the growth would move $m$ by 2.
- *Linear operator.* $C^{1\delta_L}/C^{\delta_L\delta_L}$, whose large-scale limit is 1, is 0.91, 0.97 and 0.99 at $z = 0.12$, 0.23 and 0.39 averaged over $\ell = 10$–60.
- *Hybrid bias.* For $(b_1, b_2, b_s) = (1, 0.5, -0.3)$, painted $C^{gg}$ over the one-loop Eulerian prediction of `spectra`, divided by the same ratio for matter against HMcode-2020, is 1.063, 1.022 and 1.014 at $z = 0.12$, 0.23 and 0.39 (mean over $\ell = 10$–100).
- *Alignments.* The E mode of `"s"` correlates with NLA of the painted matter (`intrinsic_shear_alm`) at 0.92 to 0.96 for $\ell = 10$–100, and its B/E is below 0.8%. Its cross-spectrum with the spherical Kaiser–Squires shear of the `"delta"` shell, over that shear's auto-spectrum, is 0.93 to 0.98 of the transverse fraction $\langle k_\perp^2/k^2\rangle$ at $\ell = 10$–40 above $z = 0.15$ (0.85 at $z = 0.12$): a 3D tidal field projected on a thick shell is weaker than the 2D shear of the projected density, which NLA's flat-shell construction misses at $\ell \lesssim 50$.
- *Non-Gaussianity.* The part of the painted `"delta_s"` E map uncorrelated with matter has skewness $-0.24$ to $-0.02$, shrinking with redshift, and that of `"s_s"` $-0.06$ rising to $+0.09$. TATT in `alignments` draws this part as a Gaussian, so it carries none (panel f shows it for reference).

![Lagrangian operator basis against Aemulus-ν and theory](../figures/lagrangian_operators.png)

*(a, b) Box scalar spectra against Aemulus-ν and one-loop LPT; (c) the linear operator on lightcone shells; (d) hybrid-bias $C^{gg}$ against one-loop theory, with the realisation divided out; (e) the tidal term against the transverse fraction and NLA; (f) E-map skewness of the quadratic alignment terms beyond their correlation with matter.*

![Tensor operators, Limber comparison and growth exponents](../figures/lagrangian_operators_limber.png)

*(a) Box tensor E modes crossed with matter (solid) and `spinosaurus` (dashed), each scaled by the theory's largest magnitude; (b) lightcone shells crossed with matter over Limber, divided by matter's own ratio; (c) the growth exponent of each operator from its auto-spectra.*

**Diffuse electrons.** `diffuse_electron_shells` applies one Lorentzian per shell, averaged over the shell's volume, where the exact Limber integral filters each distance separately.
For $c_f = 0.5\,h^{-1}$Mpc that underestimates the filtered auto-spectrum of a $100\,h^{-1}$Mpc shell by 8.8% at $\ell = 300$ and 20% at $\ell = 1000$ for the shell at 100–200 $h^{-1}$Mpc (the mid-shell filter gives 18% and 40%), 3.4% at $\ell = 1000$ for 300–400 $h^{-1}$Mpc, and less than 1% beyond $800\,h^{-1}$Mpc at $\ell \le 3000$ (`electrons` subcommand).

**Cost.** On the lightcone above (`chunk_particles` $2^{19}$, 2 threads on a shared, loaded machine), painting all ten operators takes 265 s and 3.5 GB peak resident memory against 138 s and 2.6 GB for the matter alone.
In reverse mode each particle carries its linear-field columns (up to 19 floats for all ten operators) and their cotangents, and `pm_shells` shrinks the default chunk by $6/(6+K)$ for $K$ weight channels to hold the peak near the matter's.
For one gradient at $64^3$ particles, `nside` 128 and 6 shells at the default chunk, the matter alone takes 20 s and 4.1 GB, eight operators (all but $t$ and $\nabla^2 s$) 37 s and 3.7 GB, and all ten 40 s and 4.3 GB; the forward calls take 11 s and 2.2 GB, and 13 s and 2.1 GB.
Under a 4 GB limit, pass a smaller `chunk_particles` for the full set: at $2^{22}$, three gradients with all ten operators took 42 to 50 s and 2.9 to 3.1 GB.
The reverse-mode gradient through every operator matches central finite differences on a $16^3$ box to $10^{-3}$ at step $10^{-6}$; `tests/test_nbody.py::test_operator_shells_and_gradients` asserts it. At larger steps particles cross pixels and finite differences stop converging.

Reproduce (about two hours on 2 threads; the reference step needs a Python with `aemulus_heft`, `velocileptors`, `spinosaurus` and `pyyaml`):

```bash
python validation/validate_lagrangian_operators.py box        # three times: two PM runs, then the painting
/path/to/refvenv/bin/python validation/validate_lagrangian_operators.py reference
python validation/validate_lagrangian_operators.py lightcone
/path/to/refvenv/bin/python validation/validate_lagrangian_operators.py reference lightcone
python validation/validate_lagrangian_operators.py bench none  # and: bench all
python validation/validate_lagrangian_operators.py gradbench all grad   # and none forward, none grad, all forward; all grad 4194304
python validation/validate_lagrangian_operators.py plot       # main figure
python validation/validate_lagrangian_operators.py limber     # tensor and growth figure
python validation/validate_lagrangian_operators.py electrons
```

## Operators we omit

The basis is complete for second-order Lagrangian bias and for the shape operators of Chen & Kokron (2023) and Kokron, Ivanov & Sullivan (2026) through second order plus the leading higher-derivative terms.
We leave out:

- *Cubic shape operators* ($\delta t_{ab}$, $s_{ac}t_{cb}$, $s^3_{ab}$, $\delta^2 s_{ab}$, $\delta s^2_{ab}$, $s^2 s_{ab}$ and the third-order Lagrangian operator). At one loop the Zel'dovich-like cubics only renormalise $c_s$, so a fit with this basis absorbs them, and two non-degenerate combinations remain. Chen & Kokron find those consistent with zero for haloes, and Kokron, Ivanov & Sullivan measure the cubics, for haloes only, as constant amplitudes at $k < 0.07\,h$/Mpc. What omitting them costs for galaxies is not yet measured.
- *Cubic scalar bias* ($\delta^3$, $\delta s^2$, $s^3$, $\mathcal G_3$, $\Gamma_3$). `anzu` and `aemulus_heft` omit them too, so the emulator comparison cannot test them; at one loop their contribution to $P_{gm}$ is partly degenerate with $b_1$ and the counterterm.
- *$k^4$ and stochastic terms.* Higher-derivative terms beyond $\nabla^2$, and the white and $k^2$ stochastic contributions, have no deterministic field; add them as noise maps outside this basis.

## Limits

- Resolution, not the model, limits agreement above $k \approx 0.4\,h$/Mpc: the PM force mesh for the matter-like terms and the Lagrangian lattice for the quadratic ones. Aliasing dominates the $\delta^2$ auto-spectrum above 60% of the painted mesh's Nyquist frequency.
- The painted operators are bare: a counterterm-shaped residual separates $\delta s$, $s_s$ and $t$ from one-loop theory, and advection damps $\nabla^2\delta$ and $\nabla^2 s$ by 10% to 15% at $k \approx 0.1\,h$/Mpc. Fitted coefficients absorb both, so compare coefficients only between codes that paint the same fields.
- `pm_shells` and `lpt_shells` form each particle's spin-2 weights in its own $(e_\theta, e_\phi)$ basis and deposit them on pixels whose basis is defined at the pixel centre, so within the few pixels around each pole the spin-2 phase can be rotated by up to about 90 degrees; this affects a few pixels of $12\,n_{\rm side}^2$.
- Weighted particles carry shot noise $\langle w^2\rangle/\bar n$, a fair fraction of the `"delta"` shell's power at high $\ell$ in nearby shells with a few particles per pixel; we do not subtract it.
- One Lorentzian per shell misses the electron filter's variation across nearby shells (see above), since the volume average is exact only where the power spectrum is flat across the shell; use shells of $50\,h^{-1}$Mpc or less within $300\,h^{-1}$Mpc if that matters.
- We checked one cosmology, $z \le 0.5$, and lightcones of $128^3$ particles. Bias, alignment and gas parameters for real samples come from fits elsewhere (HYMALAIA; Raikman et al. for FLAMINGO gas).
- `quadratic_bias` in `clustering` and TATT in `alignments` remain for lognormal shells, which have no particles.
