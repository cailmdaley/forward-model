# `clustering`: clustered galaxy catalogues from matter shells

## What it does

`narcissus.galaxies.clustering` turns the matter shells of a `narcissus` lightcone into the galaxy samples of a 3×2pt analysis: the lens sample of galaxy clustering and galaxy-galaxy lensing, and the source sample whose shapes carry the shear.

**Expected counts.** Given HEALPix matter overdensity shells $\delta_s(\hat n)$ with radial windows $W_s(z)$, a redshift distribution $n(z)$, a bias model and a surface density $\bar n$, `expected_counts` returns the expected number of galaxies per pixel in each shell,

$$\lambda_s(p) = \bar n_s A_{\rm pix}\,\max[1 + \delta_{g,s}(p), 0]\,\max[1 + 2(\alpha_s - 1)\kappa_s(p), 0]\,v(p),$$

where $\bar n_s = \bar n \int W_s n\,dz / \sum_s \int W_s n\,dz$, $A_{\rm pix}$ is the pixel area, $\delta_{g,s}$ the biased galaxy overdensity, $\alpha$ the slope of the cumulative number counts at the flux limit (lensing magnification scales the counts by $1 + 2(\alpha - 1)\kappa$, with convergence $\kappa$), and $v$ a visibility in $[0, 1]$.
It is a JAX function, differentiable with respect to the matter shells, $n(z)$, $\bar n$, the bias parameters, $\kappa$, $\alpha$ and the visibility: the field-level counterpart of the discrete draw.

**Discrete catalogues.** `sample_galaxies` draws Poisson counts in exactly $\lambda_s$, places each galaxy, and draws its true redshift from the shell's $n_s(z) = W_s(z)\,n(z)$ by exact inversion of the piecewise-linear cumulative distribution.
By default positions are uniform within each pixel (as in GLASS and FLASK), which multiplies the galaxy-matter cross-spectrum by the HEALPix pixel window $w_\ell$ and the auto-spectrum by $w_\ell^2$.
Given the harmonic coefficients of the shells (`delta_alm`), it instead draws positions from the band-limited field itself: candidates at an envelope rate (1.25 times the largest expected count among the pixel and its eight neighbours), each kept with probability $\lambda(\hat n)/\text{envelope}$, where $\lambda(\hat n)$ uses the matter field synthesised at the candidate's exact position (rejection sampling of an inhomogeneous Poisson process).
The galaxies then carry no pixel window: their clustering is that of the input field up to its band limit.
The draw runs on CPU threads (`nthreads`), reproducibly for any thread count, or on a GPU (`device=`).

**Bias.** `linear` ($\delta_g = b_1\delta$, clipped at $\delta_g \ge -1$), `loglinear` ($1 + \delta_g = (1+\delta)^{b_1}$), `quadratic` ($\delta_g = b_1\delta + \tfrac{b_2}{2}(\delta^2 - \langle\delta^2\rangle) + \tfrac{b_{s^2}}{2}(s^2 - \langle s^2\rangle)$, with $s^2$ the squared tidal field of the shell from `tidal_field`), or any function of $\delta$.
Each parameter is a number, a length-$S$ array, or a function of redshift averaged over each shell with weight $n_s(z)$.
Several tracer populations (lenses, sources, a spectroscopic sample) are separate calls on the same shells with their own $n(z)$, bias and density.
`sample_halo_galaxies` instead places haloes of each mass on the shells with their linear halo bias and fills them with central and satellite galaxies by a halo-occupation distribution: satellites follow an NFW profile in three dimensions and carry virial velocities.

**Redshift-space distortions.** `shell_velocities` computes the linear-theory radial peculiar velocity at each shell from the shells themselves: the shells define a three-dimensional overdensity (linear interpolation in redshift between shells), the velocity potential solves $\nabla^2\Phi = \delta$ with the exact radial Green's function of each multipole, and $v_r = -aHf\,\partial_\chi\Phi$.
`observed_redshifts` evaluates the velocity at each galaxy's position and redshift and returns $1 + z_{\rm obs} = (1+z)(1 + v_r/c)$, optionally adding the satellites' virial motions (fingers of god).

**Lensing of the galaxies.** `lens_galaxies` evaluates, at each galaxy's own redshift, the convergence, the shear and the deflection $\vec\alpha = \nabla\psi$ of the Born convergence of the shells, moves the galaxy to its observed position $\vec\theta = \vec\beta + \vec\alpha(\vec\beta)$ along a great circle, and returns the magnification $\mu = 1/[(1-\kappa)^2 - |\gamma|^2]$ that scales its flux (and $\sqrt\mu$ its size).
For a flux-limited sample, drawing galaxies deeper than the limit, magnifying their fluxes and applying the cut reproduces magnification bias from first principles; source galaxies drawn from the same shells trace the matter that lenses the sources behind them (source clustering).

## Use it

```python
import jax
from narcissus.fields import lensing, sht
from narcissus.galaxies import clustering

# deltas: (S, npix) matter shells; shells: theory.linear_windows(zb); cosmo: theory.Cosmology
lam = clustering.expected_counts(deltas, shells, z, nz, ngal=0.3, bias=lambda z: 1.0 + 0.8 * z)  # (S, npix), differentiable

delta_alm = np.stack([sht.map2alm(d, lmax) for d in deltas])           # or keep the engine's band-limited alm
cat = clustering.sample_galaxies(
    deltas, shells, z, nz, ngal=0.3, key=jax.random.key(0),
    bias=lambda z: 1.0 + 0.8 * z,             # or (b1, b2, bs2) with bias_model="quadratic", tidal=...
    visibility=mask,                          # (npix,) or (S, npix)
    delta_alm=delta_alm,                      # exact positions; omit for uniform-in-pixel
    nthreads=32,                              # or device=jax.devices("gpu")[0]
)                                             # GalaxyCatalog: ra, dec (deg), z, shell, shell_counts

v_alm = clustering.shell_velocities(delta_alm, shells, cosmo, lmax=256)  # v_r / c at each shell
z_obs = clustering.observed_redshifts(cat.z, cat.ra, cat.dec, v_alm, shells, nthreads=32)

kappa_alm = np.stack([lensing.kappa_to_alm(k, lmax=lmax) for k in kappa_shells])
lensed = clustering.lens_galaxies(cat.ra, cat.dec, cat.z, kappa_alm, shells, nthreads=32)
observed = flux * lensed.magnification > flux_limit                    # magnification bias, from fluxes

ra_r, dec_r, z_r = clustering.sample_uniform_randoms(1.5, jax.random.key(1), visibility=mask, z_nz=z, nz=nz)
```

## Checked against

Every validation below is produced by `scripts/validate_galaxies.py --section <name>` on Narval (with `narcissus.mplstyle` figures under `docs/figures/`). Head-to-head wall time and memory against GLASS, FLASK and CoLoRe are in [the galaxy-sampling landscape](../validation/landscape/galaxies.md).

| Check | Reference | Measured result | Command |
| :--- | :--- | :--- | :--- |
| Angular spectra (`nside=256`, $\ell \le 512$, 10 skies) | Input field & GLASS (`2026.5`) | Exact positions: $C_\ell^{g\delta}/(b C_\ell^{\delta\delta}) = 1.000 \pm 0.002$ and $(C_\ell^{gg} - 1/\bar n)/(b^2 C_\ell^{\delta\delta}) = 1.001$ at $\ell = 400$–$512$ (zero overflow warnings). Uniform-in-pixel matches GLASS and $w_\ell$ ($0.859 \pm 0.002$ vs $w_\ell = 0.860$; auto $0.739$ vs $w_\ell^2 = 0.740$). Two tracers cross-spectrum $0.998$ ($\ell = 20$–$400$). Redshifts (5.94M galaxies): $\bar z = 0.64683$ vs exact $0.64663$ (KS $p = 0.043$). | `python scripts/validate_galaxies.py --section clustering` |
| Real-space $w(\theta)$ (`nside=256`, pixel $13.74\ \text{arcmin}$, 4 skies) | Input-field Legendre transform (TreeCorr Landy–Szalay) | Exact positions: $w/w_{\rm th} = 1.009$ below the pixel scale and $0.987$ at $20$–$100\ \text{arcmin}$ (within $\sim 1\%$ from $2.5$ to $30\ \text{arcmin}$). Uniform-in-pixel drops to $0.936$ below the pixel scale ($\sim 10\%$ low at $6$–$10\ \text{arcmin}$) and overshoots $+9.4\%$ at $35.7\ \text{arcmin}$. | `python scripts/validate_galaxies.py --section wtheta` |
| Non-linear & tidal bias (`nside=512`, $b_1=1.4$, $b_2=1$, $b_{s^2}=-1.5$; log-linear $b=1.8$) | Exact correlation-function predictions | Field level ($\ell = 300$–$600$, where non-linear terms give $32$–$51\%$ of power): $0.9995 \pm 0.0006$ ($b_2$), $0.9998 \pm 0.0006$ ($b_{s^2}$), $1.0001 \pm 0.0006$ (both). Sampled galaxies ($\ell = 100$–$300$): $0.9995 \pm 0.0021$ ($b_2 + b_{s^2}$) and $0.9974 \pm 0.0020$ (log-linear; $1.026 \pm 0.020$ at $\ell = 300$–$600$, where exact theory is $43.8\times$ linear $b^2 C_\ell$). | `python scripts/validate_galaxies.py --section bias` |
| Halo-occupation draw ($0.3 < z < 0.5$, 4 skies) | Analytic angular halo model (Tinker08/Tinker10) | Number density $1.6730 \times 10^6\ \text{sr}^{-1}$ vs $1.6726 \times 10^6\ \text{sr}^{-1}$ ($+0.03\%$; $f_{\rm sat} = 17.3\%$). One-halo spectrum ratio: $1.003$ ($\ell = 100$–$300$), $1.003$ ($\ell = 300$–$1000$), $0.998$ ($\ell = 1000$–$3000$). | `python scripts/validate_galaxies.py --section hod` |
| Redshift-space distortions (`nside=128`, 40 & 20 Mpc shells, 4 skies) | Discrete-shell linear Kaiser & continuum CAMB | At $20\ \text{Mpc}$ spacing ($\ell = 20$–$100$), $C_\ell(z_{\rm obs})/C_\ell(z_{\rm true})$ matches the discrete-shell linear prediction within $0.4$–$1.5\%$ across all three bins ($1.155 \pm 0.003$ vs $1.147$ for $0.50 < z < 0.60$; $1.448 \pm 0.003$ vs $1.426$ for $0.50 < z < 0.53$; $1.0407 \pm 0.0003$ vs $1.0370$ for $0.40 < z < 0.80$) and converges toward CAMB ($1.229$, $1.685$, $1.061$) as shells thin from $40$ to $20\ \text{Mpc}$. | `python scripts/validate_galaxies.py --section rsd` |
| Per-galaxy lensing & magnification ($\alpha=2.5$, $z_s=0.921$, $2.23 \times 10^7$ galaxies, $\ell = 20$–$300$) | Analytic linear magnification response | Cross-spectrum response $C_\ell^{g\kappa}/C_\ell^{\kappa\kappa}$: deflection + flux cut $3.002 \pm 0.008$ (expected $3.0$), flux cut only $5.005 \pm 0.007$ ($5.0$), deflection only $-2.0005 \pm 0.0007$ ($-2.0$), counts-level `mag_alpha` $2.956 \pm 0.082$ ($3.0$). | `python scripts/validate_galaxies.py --section magnification` |

![Angular correlation function with exact vs uniform-in-pixel positions](../figures/galaxies_wtheta.png)
*Angular correlation function $w(\theta)$ measured with TreeCorr from 4 realisations (`nside = 256`, pixel size $13.74\ \text{arcmin}$, dashed vertical line). Exact sub-pixel sampling (`delta_alm`) tracks the input band-limited field to $\sim 1\%$ across the pixel scale, whereas uniform-in-pixel placement loses $\sim 10\%$ below the pixel scale and rings $+9\%$ near $36\ \text{arcmin}$.*

![Redshift-space distortions against linear shell theory and CAMB](../figures/galaxies_rsd.png)
*Redshift-space enhancement $C_\ell(z_{\rm obs})/C_\ell(z_{\rm true})$ for three redshift bins at $40\ \text{Mpc}$ (left) and $20\ \text{Mpc}$ (right) shell thickness. Mock spectra match the linear-theory prediction computed from the discrete shells (dashed) and move toward CAMB's continuum linear Kaiser prediction (solid) as the shells thin.*

![Quadratic, tidal and log-linear bias against exact predictions](../figures/galaxies_bias.png)
*Second-order local ($b_2$), tidal ($b_{s^2}$), combined ($b_2 + b_{s^2}$) and log-linear ($b = 1.8$) bias spectra against their exact correlation-function predictions. Both biased fields and sampled catalogues agree to better than $1\%$ across $\ell = 10$–$600$ (the final galaxy bin at $\ell > 450$ is shot-noise dominated as the Gaussian input spectrum cuts off).*

## Limits

- **Discrete draws are not differentiable.** Counts and positions have random sizes and zero pathwise gradients; `expected_counts` is the differentiable path.
- **Exact positions use the matter field only.** With `delta_alm`, $\delta$ is evaluated at the exact position but $\kappa$, the visibility and the tidal field at the pixel. The envelope is not a proven bound: a candidate whose rate exceeds it is accepted with probability one and the draw warns (1 in $10^6$ to $10^7$ candidates at band limit $2\,n_{\rm side}$). Exact positions run on the CPU only.
- **Radial structure within a shell.** True redshifts within a shell are drawn from $n_s(z)$ independently of position, so clustering along the line of sight is resolved only at the shell spacing; tomographic or spectroscopic bins narrower than a few shells need thinner shells.
- **Redshift-space distortions.** Velocities are linear theory computed from the shells (lognormal shells included), resolved radially at the shell spacing and blind to matter outside the shells' redshift range. Fingers of god come only from halo satellites or a user-supplied `v_los`.
- **Bias.** The tidal term uses the angular tidal field of each shell, not the three-dimensional tidal tensor. Haloes are biased Poisson points without exclusion, with masses at their bin centres.
- **Lensing of positions.** Single-plane Born deflection, first order in $\vec\alpha$, with fields interpolated between shells; for multi-plane ray tracing see [`raytrace`](raytrace.md) where available.
- **GPU draw.** Uniform-in-pixel positions only, with JAX random numbers (a different realisation from the CPU draw for the same key).
