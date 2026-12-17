# Intrinsic alignments beyond two points

On a noise-free 700 deg$^2$ convergence map smoothed at 10 arcmin, NLA with $A_1 = 1$ removes 13% of the peaks above $3\sigma$ and narrows both wings of the one-point PDF.
Density weighting roughly doubles that ($-24\%$ for $b_{\rm TA} = 1$, $-38\%$ for $b_{\rm TA} = 2$), as does the Gaussian TATT draw ($-40\%$), while halo-based alignments tuned to NLA's large-scale GI follow NLA ($-9\%$) with 2.3 times its II.
Tidal torquing formed from shell products reverses sign: on a shell it is a density weighting of opposite sign to NLA, so $A_2 = +1$ adds peaks ($+10\%$) where one-loop TATT with the same $A_2$ removes them.

## Setup

One lognormal lightcone ([`lognormal`](../tools/lognormal.md), 26 shells of 150 Mpc to $z = 1.25$, `nside` 512, `lmax` 1024) and one halo-occupation catalogue in a 700 deg$^2$ disc ([`clustering.sample_halo_galaxies`](../tools/clustering.md), Tinker mass function and bias, 6.2 million galaxies, 34% satellites).
Every model is evaluated at the same galaxies, as in Gatti (2026):

- NLA ($A_1 = 1$), density-weighted NLA ($b_{\rm TA} = 1, 2$), NLA plus tidal torquing ($A_2 = 1$) and their sum ($A_1 = b_{\rm TA} = A_2 = 1$) as the infusion of Harnois-Déraps et al. (2026), `alignments.infusion_intrinsic_shear`;
- the Gaussian TATT draw with the same amplitudes, `alignments.tatt_intrinsic_shear_alm`, conditioned on the same shells;
- [`halo_alignments`](../tools/halo_alignments.md): tidal-template centrals ($e = 0.25$, $\rho = 0.5$) with $A_c$ set so the central GI at $30 \le \ell < 200$ equals NLA's ($A_c = 0.040$), and radial satellites with Gatti's TNG300 $A_s = 0.025$.

The intrinsic shear of the bin is the per-pixel sum over the mean count, turned into convergence by Kaiser-Squires and added to the Born convergence of the catalogue's $n(z)$.
Statistics use the disc shrunk by 2 deg; the Kaiser-Squires edge leaves a 4.9% rms residual on the lensing convergence there.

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

*GI over $30 \le \ell < 200$ and II over $100 \le \ell < 600$ from the masked maps; peak changes are relative to no IA, with 314 and 82 peaks above $2\sigma$ and $3\sigma$.*

![Relative change of the convergence PDF and of the cumulative peak counts for seven IA models](../figures/ia_higher_order.png)

*Every model anti-correlated with the lensing signal narrows the PDF and removes high peaks, in proportion to its GI; NLA + TT with $A_2 = +1$ is the exception.*

The density-weighted infusion reproduces Harnois-Déraps et al.'s finding that $\delta$NLA can double NLA's effect on peaks.
The infusion's tidal torquing does not reproduce one-loop TATT: on a shell it acts as a density weighting with $C_{1\delta} \to C_2/3$, whose cross-spectrum with the density is positive, while the one-loop $P_{\delta,2}$ basis is negative (about $-0.25$ times the density-weighting basis at $k = 0.1\,{\rm Mpc}^{-1}$), so its GI responds to $A_2$ with the opposite sign and amplitudes fitted with one model cannot be used in the other.
The halo model's extra II comes from the scatter of central orientations and the satellites' one-halo term; at 10 arcmin it barely changes the peaks beyond NLA.

## Limits

One realisation, no shape noise, 10 arcmin smoothing at `nside` 512; peaks above $3\sigma$ number 82, so the high-$\nu$ end is noisy.
A cluster run at `nside` 2048 with 5 arcmin smoothing, shape noise and several realisations would turn these into $\Delta\chi^2$ for a survey, and a halo catalogue with shapes would replace the tidal central template.

```bash
OMP_NUM_THREADS=2 python scripts/plot_ia_higher_order.py   # 20 min, 6.4 GB; caches its catalogue stage
```
