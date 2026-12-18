# Millimeter foregrounds in CMB lensing × galaxies

The CIB, radio sources, and tSZ at 150 GHz bias a temperature-only CMB-lensing reconstruction.
Over $100 \le L < 1000$ they lower its cross-spectrum with galaxy density by $1.9 \pm 0.4\%$ in our simulation.
Most of that comes from the CIB ($2.0 \pm 0.5\%$), then tSZ ($0.7 \pm 0.1\%$), with radio sources below 5 mJy contributing $0.1\%$.
Almost all of it is the term quadratic in the foreground, $\langle f f g \rangle$.
The point-source-hardened estimator removes that term: its bias is $-0.3 \pm 0.4\%$.
This study joins [`extragalactic`](../tools/extragalactic.md), [`baryonify`](../tools/baryonify.md), [`cmb`](../tools/cmb.md), [`cmb_hardening`](../tools/cmb_hardening.md), and [`clustering`](../tools/clustering.md) end to end, and is a demonstration at reduced resolution, not a forecast for a survey.

## Setup

Each of 8 realizations has the following parts:

1. Lognormal matter shells to $z = 4$ (11 shells, `nside` 1024, $\ell_{\max} = 2048$) and the Born CMB convergence, with a Gaussian tail beyond $z = 4$.
2. Halos from `clustering.sample_halo_galaxies` in a $30°$ polar cap ($f_{\rm sky} = 0.067$): Tinker et al. (2008) abundances and Tinker et al. (2010) bias for $10^{12} < M_{200m}/M_\odot < 4\times10^{15}$, $8.3\times10^7$ halos per realization.
3. CIB and radio temperature at 150 GHz from `extragalactic`, with every source brighter than 5 mJy removed (perfect masking), and tSZ from `baryonify.paint_shell` with the S19 gas model for $M_{200c} > 10^{13}\,M_\odot$, through `extragalactic.y_to_temperature`.
   We subtract each map's mean in the cap.
   At $\ell = 2500$ the spectra are $D_\ell = 15.5$ (CIB), 2.0 (tSZ), and 0.75 (radio) $\mu{\rm K}^2$.
4. A lensed CMB with a 1.4 arcmin beam and 6 $\mu$K-arcmin white noise, reconstructed with the TT quadratic estimator and the point-source-hardened one, using $30 \le \ell \le 2500$, out to $L = 1500$.
5. Galaxies from `clustering.sample_galaxies` in the same cap: a Euclid-like $n(z)$, $b(z) = 1 + 0.8z$, 1 per arcmin² ($10^7$ galaxies).

The bias of a foreground $f$ is $\hat\kappa[T + f] \times g - \hat\kappa[T] \times g$ on the same CMB, noise, and galaxies, so the cosmic variance of $\kappa \times g$ cancels.
For all foregrounds together we split it into $Q(f, f) \times g$, the reconstruction from the foregrounds alone, and the rest, $2Q(T, f) \times g$.
The plain estimator recovers $C_L^{\kappa g}$ to $0.994$ over $100 \le L < 1000$ without foregrounds.

## Results

![Foreground bias by component and by term](../figures/extragalactic_bias.png)

*Bias over the true $C_L^{\kappa g}$, mean and error of the mean over 8 realizations. Left: each foreground alone, all together, and all with the hardened estimator. Right: all foregrounds with the plain estimator, split by term.*

Fractional bias of $C_L^{\hat\kappa g}$ summed over $100 \le L < 1000$:

| Foreground | Plain TT | Hardened TT |
|---|---:|---:|
| CIB | $-1.97 \pm 0.49\%$ | |
| tSZ | $-0.74 \pm 0.08\%$ | |
| Radio, $S < 5$ mJy | $-0.10 \pm 0.05\%$ | |
| All | $-1.85 \pm 0.44\%$ | $-0.32 \pm 0.35\%$ |
| All, $Q(f, f)$ term | $-1.80 \pm 0.07\%$ | |
| All, $2Q(T, f)$ term | $-0.05 \pm 0.40\%$ | |

The $Q(f, f)$ term is negative because the estimator reads extra small-scale power as negative convergence in this configuration: a 5° patch of white noise with twice the variance reconstructs to $\hat\kappa \approx -0.04$.
Galaxies sit where the foreground sources are, so the extra source power correlates with $g$.
That is the source-power modulation the hardened estimator projects out, which is why it removes the term.

The $2Q(T, f)$ term is zero within errors above $L = 60$.
In the real sky it comes mostly from the one-halo correlation between a halo's foreground emission and its own lensing, which these halos don't have (see below), so this study underestimates it.

`validation/study_mm_foreground_bias.py run 0 8` produces the realizations, in about 40 minutes each on 2 CPU threads under 4 GB, and `plot` writes the figure and `validation/results/extragalactic_bias.json`.

## Limitations

- Halos from `sample_halo_galaxies` follow the matter only linearly: their positions are Poisson draws on the lognormal shells, not collapsed objects that lens the CMB behind them. The correlation between foregrounds and lensing is therefore only the two-halo part, and the $2Q(T, f)$ term is a lower bound. An N-body halo lightcone gives the one-halo part.
- The tSZ uses the S19 gas model, whose power is 0.13 to 0.24 of the Battaglia et al. (2012) pressure that Websky uses (see [`extragalactic`](../tools/extragalactic.md)), so the tSZ bias here is low.
- This machine caps the resolution: `nside` 1024, 11 shells, CMB multipoles to 2500, $L \le 1500$, and one 30° cap. Current experiments use $\ell_{\max} = 3000$ to 4000, where the foregrounds and their bias are larger.
- Masking of sources above 5 mJy is perfect; real masks and inpainting add their own response.
- The kSZ, galactic dust, and frequency combinations aren't included.
