# `spectra`: tomographic angular power spectra

## What it does

`spectra` computes the theory data vector of a 3×2pt or 6×2pt analysis: every auto- and cross-spectrum $C_\ell^{ab}$ of galaxy number counts, cosmic shear and CMB lensing convergence in tomographic bins, as a JAX function of the cosmology, the galaxy bias, magnification and intrinsic-alignment parameters, and the redshift distributions $n(z)$ themselves.
On the LSST DESC N5K non-Limber challenge (10 lens and 5 source bins, LSST Y10 errors) it reaches a spurious $\Delta\chi^2$ of 0.54 against the brute-force benchmark, below the challenge's target of 1, in 43 ms on one CPU core and 4.3 ms on a 1/7 slice of an A100; its Jacobian with respect to 25 nuisance parameters takes 2.1 s and 54 ms.
Intrinsic alignments in the TATT model and one-loop galaxy bias agree with CCL's perturbation-theory spectra to $0.01\sigma$ of Stage-IV errors in the lensing blocks, and their one-loop templates are computed in JAX, so they are differentiable with respect to the cosmology too.

Each observed field is a sum of terms with a radial kernel $K(\chi)$ per unit comoving distance $\chi$:

- **number counts**, $\delta_g = b\,\delta + \tfrac12 b_2\,\delta^2 + \tfrac12 b_s\,s^2 + \ldots + \delta_{\rm RSD} + (5s - 2)\,\kappa$: galaxy bias in the matter overdensity $\delta$ and its tidal field $s_{ij}$ ($s^2 = s_{ij}s_{ij}$) with every term of the one-loop power spectrum (below), linear (Kaiser) redshift-space distortions, and lensing magnification with the slope $s = {\rm d}\log_{10} N / {\rm d}m$ of the cumulative counts;
- **cosmic shear** (E-mode), with intrinsic alignments in the tidal alignment and tidal torquing (TATT) model of Blazek et al. (2019): the intrinsic shear is $C_1 s_{ij} + C_{1\delta}\,\delta\,s_{ij} + C_2\,(s_{ik}s_{kj} - \tfrac13\delta_{ij}s^2)$, with $C_1 = -A_1\bar C_1\rho_{\rm crit}\Omega_m/D(z)\,[(1+z)/(1+z_{\rm pivot})]^{\eta_1}$, $C_{1\delta}$ the same with $A_{1\delta}$, and $C_2 = 5A_2\bar C_1\rho_{\rm crit}\Omega_m/D(z)^2\,[(1+z)/(1+z_{\rm pivot})]^{\eta_2}$ (CCL's and DES's normalisation, $\bar C_1\rho_{\rm crit} = 0.0139$); the $C_1$ term alone is the nonlinear-alignment (NLA) model;
- **CMB lensing convergence**, with the source plane at the last-scattering surface.

A term enters the spectrum through $\Delta_\ell(k) = F(\ell)\int {\rm d}\chi\,K(\chi)\,J_\ell(k\chi)$, where $J_\ell$ is the spherical Bessel function $j_\ell$ (density), its second derivative $j_\ell''$ (redshift-space distortions) or $j_\ell/x^2$ (lensing and alignments, through the Poisson equation), and $F(\ell)$ is 1, $\ell(\ell+1)$ (convergence) or $\sqrt{(\ell+2)!/(\ell-2)!}$ (shear); then $C_\ell^{ab} = (2/\pi)\int {\rm d}k\,k^2 P(k)\,\Delta^a_\ell \Delta^b_\ell$, with the power at two times taken as $\sqrt{P(k,z_1)P(k,z_2)}$.
These are CCL's conventions (Chisari et al. 2019).

The Limber approximation evaluates this at every multipole with the full nonlinear $P(k,z)$.
Below `ell_limber` (default 800), `spectra` adds the difference between the exact projection and Limber for the linear power spectrum, whose time dependence factorises, $P_{\rm lin}(k,z) = D(z)^2 P_{\rm lin}(k,0)$; each term's exact projection is then one FFTLog, the kernel expanded in powers $\chi^{i\eta}$ whose Bessel integrals are analytic.
This is the split of Fang et al. (2020), the FKEM method CCL adopted after N5K.
What makes it accurate to $\ell = 800$ is that the subtracted Limber integral is evaluated on the FFTLog grid with the same interpolated kernels as the exact one, so the correction carries no quadrature difference; computed on separate grids, the error of the correction above $\ell \approx 300$ is as large as the correction itself.

The quadratic fields ($\delta^2$, $s^2$, $\delta\,s_{ij}$ and the tidal torque) correlate with the matter and with each other through one-loop perturbation-theory spectra, which grow as $D(z)^4$ and so do not factorise like $\sqrt{P(z_1)P(z_2)}$; they are added to the Limber integral as separate terms, with the coefficients of CCL's `EulerianPTCalculator`.
`one_loop_pk` computes their templates from $P_{\rm lin}(k, 0)$ with the FAST-PT algorithm (McEwen et al. 2016; Fang et al. 2017), written in JAX: each template is a sum of convolutions of the Fourier coefficients of $P_{\rm lin}$ on a log-spaced grid, so it is differentiable with respect to $P_{\rm lin}$, and through it with respect to the cosmology.
The higher-order bias terms also correlate with the $C_1$ alignment term, as they do with the matter, since the linear tidal field is a linear function of $\delta$; CCL leaves this term out.

With all its terms, the galaxy bias model is

$$P_{gm} = b P + \tfrac12 b_2 P_{d1d2} + \tfrac12 b_s P_{d1s2} + \left(b_{3\rm nl}\,\sigma_3^2 + b_{k^2} k^2\right) P_{\rm lin},$$

$$P_{gg} = b^2 P + b\,b_2 P_{d1d2} + b\,b_s P_{d1s2} + \tfrac14 b_2^2 P_{d2d2} + \tfrac12 b_2 b_s P_{d2s2} + \tfrac14 b_s^2 P_{s2s2} + 2b\left(b_{3\rm nl}\,\sigma_3^2 + b_{k^2} k^2\right) P_{\rm lin} + P_{\rm shot},$$

with $P$ the nonlinear matter power.

- **Third-order bias** $b_{3\rm nl}$ multiplies $\sigma_3^2(k)$ of McDonald & Roy (2009), computed by [`fullshape.eft.sigma3_sq`](fullshape_eft.md). The normalisation is that of Saito et al. (2014), where local Lagrangian bias predicts $b_{3\rm nl} = \frac{32}{315}(b - 1)$. Codes built on FAST-PT use its `sig3nl` $= \frac{64}{315}\sigma_3^2 P_{\rm lin}$ with $\tfrac12 b_{3\rm nl}$ in $P_{gm}$, where the same prediction reads $b_{3\rm nl} = b - 1$: a value quoted for one convention is wrong in the other by 315/32.
- **The $k^2$ counterterm** $b_{k^2}$ [Mpc$^2$] absorbs the finite size of haloes and the scales the loops cannot describe. It is $-c_{gm}$ of `fullshape.joint` and half of CCL's `bk2`.
- **Residual shot noise** $P_{\rm shot}$ [Mpc$^3$] is the departure from Poisson noise on large scales. It adds the same constant to every multipole, including between two bins of a sample that overlap in redshift. Poisson noise itself is not in the spectra: add it as $1/\bar n$, or as [`frostz.shot_noise_matrix`](frostz.md) for bins that share galaxies.
- **Renormalisation.** $P_{d2d2}$, $P_{d2s2}$ and $P_{s2s2}$ tend to 2, $\frac43$ and $\frac89$ times $\sigma^4 = \int dk\,k^2 P_{\rm lin}^2/2\pi^2$ as $k \to 0$, a white noise set by scales beyond perturbation theory. `one_loop_pk` subtracts it, as `fullshape` does, so quadratic bias leaves large scales unchanged and $P_{\rm shot}$ is the whole white noise.

`correlation` turns spectra into the real-space statistics analyses use, curved-sky and averaged over angular bins: $w(\theta)$, $\gamma_t(\theta)$ and $\xi_\pm(\theta)$ through Wigner $d^\ell_{00}$, $d^\ell_{20}$, $d^\ell_{2\pm2}$.
`bandpower_windows` gives top-hat band-power windows.

## Use it

```python
import jax
import numpy as np
from narcissus.cosmology import spectra, theory

cosmo = theory.Cosmology(omega_m=0.315, omega_b=0.049, h=0.674, n_s=0.965, sigma_8=0.81, A_s=None,
                         w0=-1.0, m_nu=0.06, log10_T_AGN=7.8)
pk = theory.make_cloelib_pk(nonlinear_model="mead2020_feedback")        # P(k, z) with baryonic feedback
pk_lin = theory.make_cloelib_pk(nonlinear_model="linear")                # for the non-Limber correction

tracers = [
    spectra.NumberCounts(z, nz_lens, bias=b, magnification_slope=s, rsd=True),   # nz_lens: (n_lens, n_z)
    spectra.WeakLensing(z, nz_src, a1=a1, eta1=eta1),                           # NLA; nz_src: (n_src, n_z)
    spectra.CMBLensing(),
]
ell = np.arange(2, 3001)
cls = spectra.angular_cls(cosmo, tracers, ell, pk, pk_lin_fn=pk_lin)   # (N, N, n_ell), N = n_lens + n_src + 1

theta = np.geomspace(2.5, 250, 21) / 60                                 # bin edges in degrees
cl_all = spectra.angular_cls(cosmo, tracers, np.arange(30001), pk, pk_lin_fn=pk_lin)
xi_p = spectra.correlation(cl_all[n_lens, n_lens], theta, "xi_plus")   # also "xi_minus", "gamma_t", "w"
```

The tracers are JAX pytrees, so `jax.jit`, `jax.grad` and `jax.jacfwd` differentiate with respect to their arrays as well as the cosmology.
A redshift shift is `NumberCounts(z + dz, nz, ...)`; `shift_stretch_nz(z, nz, shift=..., stretch=...)` shifts and stretches distributions about their means; any perturbation of `nz` itself works too.
`bias` and `magnification_slope` are scalars, per-bin arrays or functions of redshift sampled on `z`.
Without `pk_lin_fn`, every multipole is Limber.

TATT alignments and higher-order bias are further arguments of the same tracers; all but `p_shot` need `pk_lin_fn`:

```python
from narcissus.fullshape import coevolution_bias

bs, b3nl = coevolution_bias(b)                # local Lagrangian: -4/7 (b - 1), 32/315 (b - 1)
tracers = [
    spectra.NumberCounts(z, nz_lens, bias=b, b2=b2, bs=bs, b3nl=b3nl, bk2=bk2, p_shot=p_shot),
    spectra.WeakLensing(z, nz_src, a1=0.7, a1delta=0.7, a2=-1.36, eta1=-1.7, eta2=-2.5, z_pivot=0.62),
]
cls = spectra.angular_cls(cosmo, tracers, ell, pk, pk_lin_fn=pk_lin)
templates = spectra.one_loop_pk(k, pk_lin0)   # the z = 0 templates on a log-spaced k grid, by name
```

`a1delta` is $b_{\rm TA}A_1$ in DES's parametrisation; `a1`, `a1delta`, `a2` and the higher-order bias parameters left at `None` drop their terms, so `WeakLensing(z, nz, a1=a1)` is NLA.
`ell_limber=-1` makes every multipole Limber while keeping `pk_lin_fn` for the one-loop terms.
`pk_cb_fn` gives the density and redshift-space-distortion terms the power spectrum of cold dark matter and baryons (what galaxies trace when neutrinos are massive), with $\sqrt{P_{cb}P}$ in cross-spectra with lensing.
`pk_fn` can be any $P(k,z)$ with the [`theory`](theory.md) contract; `theory.TabulatedPowerSpectrum(k, z, pk)` interpolates a table, differentiably in its values.
Above the power spectrum's `z_max` (CMB lensing reaches $z = 1090$) $P$ is extrapolated with the linear growth.

## Checked against

| What | Reference | Agreement | Source |
|---|---|---|---|
| 120 spectra of the N5K challenge, $2 \le \ell \le 2000$ | brute-force non-Limber benchmark | spurious $\Delta\chi^2$ = 0.54 for LSST Y10 (Limber: 80.3; exact only below $\ell = 200$: 5.2) | `results/spectra_validation.json` |
| Exact projection of density, redshift-space distortions, magnification, shear, alignments and CMB lensing, $\ell$ = 2 to 40 | direct Bessel quadrature | $2\times10^{-3}$ of each spectrum or $10^{-3}$ of $\sqrt{C^{aa}C^{bb}}$; single terms $10^{-4}$ (lensing terms at $\ell = 2$: $10^{-3}$) | `tests/test_spectra.py` |
| Limber spectra of a 6×2pt set-up (N5K bins with magnification, alignments, CMB lensing), same $P(k,z)$ table | CCL 3.3.0 Limber | within $0.022\sigma$ of Stage-IV Gaussian errors for every block and multipole $2 \le \ell \le 2000$, spurious $\Delta\chi^2$ = 1.2 over all 1999 multipoles; auto-spectra $1.1\times10^{-5}$ median | same |
| Same, with redshift-space distortions | CCL 3.3.0 Limber | up to $1\sigma$ below $\ell = 100$: the two codes use different Limber forms of the $j_\ell''$ term, both replaced by the exact projection below `ell_limber` | same |
| TATT alignments (DES Y3-like: $A_1 = A_{1\delta} = 0.7$, $A_2 = -1.36$, $\eta_1 = -1.7$, $\eta_2 = -2.5$) and one-loop bias ($b_2$ from Lazeyras et al. 2016, $b_s$ and $b_{3\rm nl}$ of local Lagrangian bias, $b_{k^2} = -2$ Mpc$^2$, $P_{\rm shot} = 300$ Mpc$^3$) on the N5K bins, same $P(k,z)$ tables | CCL 3.3.0 `EulerianPTCalculator` with FAST-PT 4.1.1 | cosmic shear $0.0021\sigma$, galaxy-galaxy lensing $0.0096\sigma$, clustering $0.06\sigma$ (CCL's own resampling of $P$ onto its 20-per-decade grid: without it, $0.002\sigma$); the alignment terms GI, II and galaxy-intrinsic to $6.5\times10^{-4}$, $3.8\times10^{-3}$, $5.7\times10^{-5}$ of their largest value, their one-loop parts to $4.8\times10^{-3}$, $4.6\times10^{-3}$, $2.1\times10^{-4}$ | `results/spectra_validation.json` (`tatt`) |
| Each higher-order bias term alone ($b_2$, $b_s$, $b_{3\rm nl}$, $b_{k^2}$, $P_{\rm shot}$), clustering and galaxy-galaxy lensing | the same, each code given the published local Lagrangian $b_{3\rm nl}$ of its own convention, $\frac{32}{315}(b-1)$ and $b-1$ | median difference $1\times10^{-4}$, $5\times10^{-4}$, $3\times10^{-4}$, $9\times10^{-5}$, $9\times10^{-6}$ of the term or better; largest, $1.7\times10^{-3}$ of the largest $b_{3\rm nl}$ term (FAST-PT's grid) | same |
| White noise of a Poisson sample, $P_{\rm shot}(z) = 1/n_{3D}(z)$ | $1/\bar n$ at every multipole | within 0.3% | `tests/test_spectra.py` |
| The 14 one-loop templates at $z = 0$ | FAST-PT 4.1.1 as CCL calls it | alignment templates to $10^{-8}$ of their maximum, quadratic-bias auto-templates to $1.3\times10^{-4}$ ($10^{-14}$ before the $\sigma^4$ subtraction), $P_{d1d2}$ and $P_{d1s2}$ to $4\times10^{-4}$ and $5\times10^{-4}$ (FAST-PT evaluates their $J_{1,-1,\ell}$ integrals with a different FFT bias), $\sigma_3^2 P_{\rm lin}$ to 1.6%, and to $4\times10^{-4}$ of FAST-PT on a grid ten times finer; the five quadratic templates against direct two-dimensional integration, within 1.5% at $k$ = 0.01, 0.1 and 1 Mpc$^{-1}$ (FAST-PT itself: the same) | same; `tests/test_spectra.py` |
| Number counts with redshift-space distortions and magnification, two Gaussian bins and CMB lensing, $\ell \le 300$ | CAMB line-of-sight sources on the same linear $P(k)$ | 0.1% to 0.2% median; at $\ell = 2$, 0.8% and 1.6% (CAMB's general-relativistic terms); Limber off by up to 66% | same |
| Lognormal mocks (48 skies, `nside` 256, 100-Mpc shells): two lens bins with bias and magnification, two source bins, CMB lensing | the shells' own projection | $\chi^2$ = 123 for 150 band powers | same |
| $w(\theta)$, $\gamma_t(\theta)$, 2.5' to 250' | direct Legendre and associated-Legendre sums | $8\times10^{-6}$, $10^{-6}$ (CCL's Legendre method: 1.2%, 1.8%) | same |
| $\xi_\pm(\theta)$ below 1° | flat-sky Bessel sum at $(\ell+\tfrac12)\theta$ | $6\times10^{-4}$, $8\times10^{-6}$, the flat-sky error; closed-form $d^\ell_{2\pm2}$ to $10^{-4}$ in `tests/test_spectra.py` | same |
| Jacobian of a 6×2pt data vector, 12 parameters (cosmology with `cloelib`, baryons, neutrino mass, bias, magnification, alignments, a redshift shift) | central finite differences | $2.6\times10^{-5}$ of the derivative's scale for $h$, $1.4\times10^{-6}$ or better for the others; the Jacobian takes 2.5 s on 8 cores | same |
| Jacobian of the N5K data vector with TATT and one-loop bias, 12 parameters ($\Omega_m$, $\sigma_8$ through `cloelib`'s linear and HMCode-2020 spectra, $A_1$, $A_{1\delta}$, $A_2$, $\eta_1$, $\eta_2$, $b_2$, $b_s$, $b_{3\rm nl}$, $b_{k^2}$, $P_{\rm shot}$) | central finite differences | $5\times10^{-7}$ of the derivative's scale or better; the Jacobian takes 1.3 to 2.4 s on one core of a shared node | same (`tatt`) |

![N5K accuracy](../figures/spectra_n5k.png)

*Left: the largest deviation from the N5K benchmark in each block of spectra, in units of its LSST Y10 Gaussian error, for Limber (dashed) and narcissus (solid). Right: the spurious $\Delta\chi^2$ accumulated up to each multipole; the grey line is the challenge's target of 1. Exact projection to $\ell = 200$ leaves the Limber error of $\ell$ = 200 to 500 in the data vector; to $\ell = 800$ it does not.*

![Mock closure](../figures/spectra_mocks.png)

*Spectra measured on 48 lognormal skies (points, error of the mean), over the non-Limber theory. The mocks follow the projection of their own 100-Mpc shells (dashed), which broadens the lens bins ($\sigma_z = 0.08$) and lowers their auto-spectra by 1.8% and 3.0% at every $\ell$; cross-spectra and lensing are unaffected. Below $\ell \approx 20$ the mocks follow the exact projection, not Limber (orange).*

![CCL comparison](../figures/spectra_ccl.png)

*Limber spectra of the 6×2pt set-up against CCL from the same power-spectrum table: the largest deviation in each block, in units of its Stage-IV Gaussian error. Without redshift-space distortions (left) every block agrees to $0.022\sigma$; with them (right) clustering differs by up to $0.65\sigma$ near $\ell = 20$, where the two codes' different Limber forms of the $j_\ell''$ term are both replaced by the exact projection in narcissus. Isolated spikes are single multipoles of CCL's adaptive integration.*

![TATT against CCL](../figures/spectra_tatt.png)

*Left: the galaxy-intrinsic (GI, negative) and intrinsic-intrinsic (II) alignment terms of the auto-spectrum of N5K source bin 3, for TATT (solid) and its NLA part alone (dashed), from narcissus (lines) and CCL with FAST-PT (circles). Right: the largest difference to CCL in each block of the N5K data vector with TATT and one-loop bias, in units of its Stage-IV Gaussian error; the dotted line is the correlation of the higher-order bias with the $C_1$ alignment term, which narcissus includes and CCL does not (here added to CCL for the comparison). The clustering difference is CCL's resampling of $P$ for its perturbation-theory spectra.*

![Higher-order bias terms against CCL](../figures/spectra_bias.png)

*The change each higher-order bias term makes to the spectra, relative to linear bias, for the fifth N5K lens bin ($b = 1.69$, $b_2 = -0.52$): narcissus (lines) on CCL (circles). Third-order bias adds up to 7% to clustering and half that to galaxy-galaxy lensing. The quadratic terms are renormalised, so $b_2^2$ is negative white noise on small scales.*

![Real space](../figures/spectra_real.png)

*Real-space statistics against direct sums of their series: Legendre for $w$, associated Legendre for $\gamma_t$, and the flat-sky Bessel sum for $\xi_\pm$, whose own error grows as $\theta^2$ (the reference is used below 1°, grey line). Dotted: CCL's Legendre and Bessel methods, which resample $C_\ell$ and land at $10^{-3}$ to $2.5\times10^{-2}$.*

**Baryons and massive neutrinos** enter only through $P(k,z)$, so they are as differentiable as the power spectrum.
With `cloelib`'s HMCode-2020 feedback spectrum on the N5K bins, the derivative of the data vector by `jax.jvp` matches central finite differences to $2.2\times10^{-6}$ for $\log_{10} T_{\rm AGN}$ and $3\times10^{-8}$ for $\sum m_\nu$ (at fixed $\sigma_8$).
Raising $\log_{10} T_{\rm AGN}$ from 7.8 to 8.1 lowers the source-bin-5 shear spectrum by 4.7% at $\ell = 1000$ and moves single spectra by up to $26\sigma$ of Stage-IV errors; raising $\sum m_\nu$ from 0.06 to 0.15 eV moves them by up to $1.2\sigma$ (`python scripts/validate_spectra.py --part physics`).

![Baryons and neutrinos](../figures/spectra_physics.png)

*Logarithmic derivative of three spectra with respect to the AGN heating temperature (left) and the neutrino mass sum at fixed $\sigma_8$ (right): lines by automatic differentiation, points by central finite differences.*

Command: `sbatch --account=<account> --cpus-per-task=8 --mem=32G --time=3:00:00 slurm/run.sh python scripts/validate_spectra.py` with `N5K_DIR` pointing at a clone of the N5K repository and CCL (with FAST-PT, for `--part tatt`) on `PYTHONPATH`; figures from `python scripts/plot_spectra.py`.

## Speed

On the N5K problem, steady state after compilation:

| Code | $\Delta\chi^2$ | Data vector, 1 core | GPU slice | Jacobian (25 nuisance parameters), 1 core |
|---|---|---|---|---|
| narcissus, exact below $\ell = 800$ | 0.54 | 43 ms | 4.3 ms | 2.1 s |
| narcissus, Limber | 80.3 | 13 ms | 2.9 ms | 0.25 s |
| CCL 3.3.0, FKEM below $\ell = 200$ | 11.2 | 7.5 s | | 381 s (finite differences) |
| CCL 3.3.0, Limber | 80.1 | 0.79 s | | 41 s (finite differences) |
| jax-cosmo 0.1.0, Limber | 81.4 | 125 ms | | 1.4 s |
| LimberJack.jl 0.1.6, Limber | 84.4 | 0.98 s | | fails for tracer parameters alone |

Peak memory is the one loss: 1.1 to 1.7 GB, against 0.2 GB for CCL and 0.6 GB for LimberJack.jl.

Reproduce with `scripts/bench_spectra.sh` (command in the [landscape page](../validation/landscape/spectra.md)).

The one-loop terms roughly double the cost of a data vector: on the N5K bins, exact below $\ell = 800$, on one core of a shared node, it takes 41 to 59 ms with NLA alignments, 68 to 117 ms with TATT, and 83 to 142 ms with TATT and one-loop galaxy bias (six runs of `python scripts/validate_spectra.py --part tatt`; the last is in `results/spectra_validation.json`). The fourteen templates themselves take 4 to 5 ms; the rest is the Limber integral of the extra field pairs.

The [landscape page](../validation/landscape/spectra.md) has every code, the memory and the capability comparison.

## Limits

- **The nonlinear part is Limber.** Only the linear power is projected exactly; with a geometric-mean unequal-time spectrum this is what N5K measured, to $\Delta\chi^2$ below 1. Non-separable linear growth (massive neutrinos) enters the correction with $D(z)$ alone, a second-order error.
- **`ell_limber` at most about 1000.** The FFTLog grid reaches $k = 48$ Mpc$^{-1}$; above $\ell \approx 1000$ low-redshift lensing kernels need more, and the correction degrades (N5K $\Delta\chi^2$ = 8.8 with `ell_limber=2000`). Above 1000 the Limber error is far below Stage-IV errors.
- **Kernels below 10 Mpc are Limber** in the exact projection (they are tapered to avoid aliasing), which costs $10^{-3}$ of lensing spectra at $\ell = 2$.
- **No relativistic or gauge terms** in number counts: CAMB's line-of-sight counts include them, about 1% at $\ell \le 4$ for $z \lesssim 1$.
- **One-loop bias and Kaiser redshift-space distortions**: no fingers of God, and no one-loop redshift-space terms. The Limber form of the redshift-space term is a choice (three Bessel orders at their own distances); it matters only above `ell_limber`, where the term is negligible.
- **One-loop terms are Limber, in standard perturbation theory**, with templates $D(z)^4 P_{\rm 1loop}(k, 0)$ from `pk_lin_fn` at $z = 0$ (scale-dependent growth from massive neutrinos is ignored in them), and the linear-bias term on the nonlinear $P$ as in CCL. They hold where the loops are small, $k \lesssim 0.3\,h$ Mpc$^{-1}$; beyond it the renormalised $b_2^2$ term and the $k^2$ counterterm can make $P_{gg}$ negative. The templates are FAST-PT's, which match direct integration to about 1%.
- **The higher-order bias terms do not correlate with the quadratic alignment fields** ($C_{1\delta}$, $C_2$ terms): those one-loop templates (FAST-PT 4.1's galaxy-bias-alignment terms) are not built, as in CCL. Their correlation with the $C_1$ term is included, unlike in CCL; on the N5K set-up above it reaches $0.6\sigma$ of the Stage-IV error of galaxy-galaxy lensing.
- **Redshift distributions are truncated at `z_max`** (default 4) and interpolated with cubic Hermite polynomials, which ring slightly at the edges of top-hat bins.
- **Real-space transforms need $C_\ell$ at every $\ell$ up to the band limit**; `angular_cls` evaluates long $\ell$ lists on log-spaced nodes and interpolates (to $2\times10^{-4}$), and the monopole and dipole are Limber.
- **Flat cosmologies only**, as in [`theory`](theory.md).
