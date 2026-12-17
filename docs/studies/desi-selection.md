# Selection on the DESI Legacy Imaging footprint

On the DESI Legacy Imaging footprint, the expected spectra of [`selection`](../tools/selection.md) match mocks for contaminated galaxy densities, convergence and shear, and randoms drawn from the forward-model selection are unbiased.
A physical selection with no free parameter reproduces the DESI emission-line galaxy (ELG) depth trend, though not its other systematic trends.
Injecting known contamination into mocks and removing it with the field's mitigation codes shows that linear methods recover linear contamination, and flexible regressions remove 4% to 18% of the real large-scale clustering at DESI-like densities.

## Setup

Everything runs on the DR9 south footprint (DECaLS and DES, about 13,000 deg²), with the DR9 survey-property maps (stellar density, $E(B-V)$, depths and PSF sizes in $g, r, z$) as templates and observing conditions.
The galaxy population for the physical selection is COSMOS2020 (Weaver et al. 2022): 72,000 galaxies and 3,400 stars over 1.59 deg², observed under each pixel's DR9 depth, seeing and extinction and passed through the DESI ELG cuts (Raichoor et al. 2023).

## Results

**Expected spectra.** Over 100 Gaussian mocks with 8 DR9 templates applied, `expected_cls` matches the pseudo-spectra with $\chi^2/\ell = 1.02$ for linear contamination and 1.09 for a product form with stellar obscuration and unclustered stars; leaving out the multiplicative cross-terms raises these to 2.08 and 2.56.
With a spatially varying $n(z)$ taken from the ELG selection, lognormal shell mocks match the lens, lens–convergence and convergence spectra within 1.5% for $\ell \ge 50$, and the shear EE, BB and lens–shear spectra agree with the expectation to 0.7% averaged over wide $\ell$ ranges at `nside` 512.
Assuming the footprint-mean source $n(z)$ instead underestimates shear EE by 2 to 7%, because deep regions hold both more sources and more distant ones.

**Physical selection.** The prediction reproduces the galaxy-depth trend in form and size (DECaLS: 2.9% observed, 5.2% predicted; DES: 4.4% and 2.7%): shallow regions gain targets because noise scatters the many faint galaxies over the fibre-magnitude limit.
It does not reproduce the trends with extinction, seeing or stellar density.
DESI's density falls with stellar density where contaminating stars would make it rise, so the dominant star effect in DR9 is a loss, from blending or unmasked halos; and it falls by 7% with worse seeing, where Tractor's seeing-dependent choice of source model is the likely missing piece.

![DESI ELG density trends against the physical selection](../figures/selection_desi_elg_trends.png)

*DESI DR9 ELG target density in percentile bins of each survey property (points) against the physical prediction (lines): the galaxy-depth trend is matched, the others are not.*

**Randoms.** With randoms drawn by `sample_randoms` from the forward-model selection, the Landy–Szalay $w(\theta)$ of a contaminated mock is within +1.7% of its clean twin below 0.5°, against +197% with uniform randoms and +7.5% with 100-group organised randoms.

**Mitigation closure.** Known contamination is injected into lognormal mocks (`nside` 256, 0.3 galaxies per arcmin², about 56 per pixel) and removed with each code at its published settings, without feature selection.
Each mock is generated with and without contamination from the same matter field, so the difference between a cleaned spectrum and its clean twin is the method's bias, free of cosmic variance.
The contaminations are none (*null*), linear in the templates (7.5% rms), nonlinear (quadratic terms, stellar obscuration and 3% unclustered stars), and *physical*, the DESI-ELG selection above (1.4% rms).

| Method | null | linear | nonlinear | physical |
|---|---:|---:|---:|---:|
| none | +0.0 ± 0.0% | +6583% ± 37% | +5879% ± 37% | +27.3 ± 2.3% |
| true selection | +0.0 ± 0.0% | -0.8 ± 0.6% | -5.7 ± 0.5% | -1.0 ± 0.4% |
| NaMaster deprojection | -0.7 ± 0.9% | +0.4 ± 1.2% | +251% ± 4% | +0.6 ± 1.0% |
| ISD (DES Y3) | -1.7 ± 0.7% | +17.2 ± 1.6% | +257% ± 5% | +0.4 ± 0.7% |
| ElasticNet (DES Y3) | -2.4 ± 0.8% | -4.6 ± 1.1% | +242% ± 4% | -2.6 ± 1.0% |
| random forest (`regressis`) | -13.4 ± 0.9% | -12.5 ± 1.0% | -16.2 ± 1.0% | -12.6 ± 1.0% |
| MLP (`regressis`) | -3.6 ± 0.6% | -1.5 ± 0.8% | -7.5 ± 0.8% | -3.1 ± 0.8% |
| SYSNet (DESI Y1 settings) | -18.4 ± 1.0% | -19.4 ± 1.1% | -24.8 ± 1.1% | -18.6 ± 1.1% |

*Bias of the cleaned spectrum against its clean twin, averaged over $\ell < 100$, with its error over 20 to 30 mocks.*

![Bias of each mitigation method against the clean twin](../figures/selection_mitigation_closure.png)

*Mean bandpower bias of each method against the clean twin, in units of one realisation's error: linear methods sit near zero except under nonlinear contamination, while the random forest and SYSNet sit low on large scales in every scenario, including the null.*

Methods linear in the templates leave a residual 2.4 to 2.6 times the clean large-scale signal under nonlinear contamination, and recover the physical selection to 0.4–2.6% because it is weak and nearly linear.
The flexible regressions remove real clustering that correlates with the templates even when there is nothing to remove.
Rezaie et al. (2020) found much less of this on mocks with about 7 galaxies per pixel; at our 56, as in DESI LRG and ELG samples, a flexible regression fits the large-scale structure itself, which is the regime where Rezaie et al. (2024) also found large over-correction.
No weighting, the true one included, undoes additive stars: they dilute the clustering by $(1 - f_\star)^2$.

## What it means for a user

- `expected_cls` predicts contaminated density, convergence and shear spectra for a given selection, including a spatially varying $n(z)$; ignoring that variation biases shear spectra by several percent.
- Draw randoms from the forward-model selection rather than from organised pixel groups.
- A physical selection built from imaging depth captures depth-driven trends; stellar losses and seeing-dependent source modelling are not captured by it.
- At DESI-like densities, flexible mitigation codes without feature selection or a mock-calibrated correction over-correct by 4% to 18%; linear methods are safe unless the contamination is strongly nonlinear.

Numbers from `scripts/validate_selection.py` and `scripts/validate_selection_mitigation.py`.
