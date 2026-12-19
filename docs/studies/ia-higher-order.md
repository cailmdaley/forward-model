# Intrinsic alignments beyond two points

On a noise-free 700 deg$^2$ convergence map smoothed at 10 arcmin, adding nonlinear-alignment (NLA) intrinsic alignments (IA) with $A_1 = 1$ removes 13% of the peaks above $3\sigma$ and narrows both wings of the one-point probability density function (PDF).
Density weighting roughly doubles that loss ($-24\%$ for $b_{\rm TA} = 1$, $-38\%$ for $b_{\rm TA} = 2$), and so does the Gaussian draw of tidal alignment and tidal torquing (TATT, $-40\%$).
Halo-based alignments tuned to the large-scale gravitational–intrinsic (GI) signal of NLA stay close to NLA ($-9\%$), with 2.3 times its intrinsic–intrinsic (II) signal.
Tidal torquing built from shell products reverses sign.
On a shell, it acts as a density weighting of opposite sign to NLA, so $A_2 = +1$ adds peaks ($+10\%$) where one-loop TATT with the same $A_2$ removes them.

## Setup

We use one lognormal lightcone ([`lognormal`](../tools/lognormal.md), 26 shells of 150 Mpc to $z = 1.25$, `nside` 512, `lmax` 1024) and one halo-occupation catalog in a 700 deg$^2$ disk ([`clustering.sample_halo_galaxies`](../tools/clustering.md), Tinker mass function and bias, 6.2 million galaxies, 34% satellites).
As in Gatti (2026), we evaluate every model at the same galaxies:

- NLA ($A_1 = 1$), density-weighted NLA ($\delta$NLA, $b_{\rm TA} = 1, 2$), NLA plus tidal torquing (TT, $A_2 = 1$), and their sum ($A_1 = b_{\rm TA} = A_2 = 1$), as the infusion of Harnois-Déraps et al. (2026) in `alignments.infusion_intrinsic_shear`
- the Gaussian TATT draw with the same amplitudes, conditioned on the same shells, from `alignments.tatt_intrinsic_shear_alm`
- [`halo_alignments`](../tools/halo_alignments.md): tidal-template centrals ($e = 0.25$, $\rho = 0.5$) with $A_c$ set so the central GI at $30 \le \ell < 200$ equals NLA's ($A_c = 0.040$), and radial satellites with Gatti's TNG300 $A_s = 0.025$

For the intrinsic shear of the bin, we take the per-pixel sum over the mean count.
We turn it into convergence by Kaiser-Squires inversion and add it to the Born convergence of the catalog's $n(z)$.
We measure statistics on the disk shrunk by 2 deg, where the lensing convergence has a 4.9% rms residual from the Kaiser-Squires edge.

## Results

| Model | GI / NLA | II / NLA | $N(>2\sigma)$ | $N(>3\sigma)$ |
|---|---:|---:|---:|---:|
| NLA | 1 | 1 | $-8\%$ | $-13\%$ |
| $\delta$NLA, $b_{\rm TA} = 1$ | 1.39 | 1.91 | $-14\%$ | $-24\%$ |
| $\delta$NLA, $b_{\rm TA} = 2$ | 1.78 | 3.41 | $-18\%$ | $-38\%$ |
| NLA + TT, $A_2 = 1$ | 0.21 | 0.83 | $+1\%$ | $+10\%$ |
| TATT infusion | 0.60 | 0.53 | $-4\%$ | $-7\%$ |
| TATT Gaussian | 1.60 | 3.36 | $-19\%$ | $-40\%$ |
| Halo (tidal centrals + satellites) | 1.00 | 2.27 | $-9\%$ | $-9\%$ |

*We measure GI over $30 \le \ell < 200$ and II over $100 \le \ell < 600$ on the masked maps; peak changes are relative to no IA, which has 314 and 82 peaks above $2\sigma$ and $3\sigma$.*

![Relative change of the convergence PDF and of the cumulative peak counts for seven IA models](../figures/ia_higher_order.png)

*Adding any model anti-correlated with the lensing signal narrows the PDF and removes high peaks, in proportion to its GI; NLA + TT with $A_2 = +1$ is the exception.*

With density weighting, the infusion reproduces the finding of Harnois-Déraps et al. that $\delta$NLA can double the effect of NLA on peaks.
The tidal torquing of the infusion doesn't reproduce one-loop TATT.
On a shell, it acts as a density weighting with $C_{1\delta} \to C_2/3$, whose cross-spectrum with the density is positive.
The one-loop $P_{\delta,2}$ basis is negative, about $-0.25$ times the density-weighting basis at $k = 0.1\,{\rm Mpc}^{-1}$.
So the GI of the infusion responds to $A_2$ with the opposite sign, and you can't use amplitudes fitted with one model in the other.
The extra II of the halo model is due to the scatter of central orientations and the one-halo term of the satellites.
At 10 arcmin, that extra II has little effect on the peaks beyond that of NLA.

## Limitations

We ran one realization, without shape noise, with 10 arcmin smoothing at `nside` 512.
With only 82 peaks above $3\sigma$, the high-$\nu$ end is noisy.
To turn these results into $\Delta\chi^2$ for a survey, we'd need a cluster run at `nside` 2048 with 5 arcmin smoothing, shape noise, and several realizations.
With a halo catalog that includes shapes, we'd replace the tidal central template.

```bash
OMP_NUM_THREADS=2 python validation/plot_ia_higher_order.py   # 20 min, 6.4 GB; caches its catalogue stage
```
