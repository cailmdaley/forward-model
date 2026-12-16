# Selection on the DESI Legacy Imaging footprint

The checks behind [`selection`](../tools/selection.md), all on the DR9 south footprint (DECaLS and DES, `FRACAREA` > 0.95, $E(B-V) < 0.15$; about 13,000 deg²).
The templates and observing conditions are the DR9 survey-property maps (`pixweight-1-dark`: Gaia stellar density, SFD $E(B-V)$, point-source and galaxy depths and PSF sizes in $g, r, z$).
The galaxy population is COSMOS2020 (Weaver et al. 2022): HSC $g, r, z$ photometry used as DECam, HST half-light radii, LePhare redshifts; 72,000 galaxies and 3,400 stars over 1.59 deg².
In summary: the expected spectra are exact against mocks for densities, convergence and shear; the physical selection reproduces the DESI ELG depth trend and none of the others; randoms drawn from the forward-model selection are unbiased; and the closure with the field's mitigation codes shows where each method fails.

## Expected spectra of contaminated samples

Gaussian galaxy fields (a smooth, galaxy-like spectrum, `nside` 256) are contaminated with 8 standardized DR9 templates, Poisson-sampled with [`clustering.sample_positions_from_delta`](../tools/clustering.md) at 0.3 arcmin⁻², and their pseudo-spectra (`healpy.anafast` of the masked overdensity) compared with `expected_cls` plus the analytic shot noise, over 100 mocks.

| Contamination | $\chi^2/\ell$, $2 \le \ell \le 512$ | Without the multiplicative cross-terms | Worst 25-bin ratio |
|---|---:|---:|---:|
| Linear, $S = 1 + \sum_k a_k t_k$, 7.5% rms | 1.02 | 2.08 | 1.4% |
| Product with quadratic terms, stellar obscuration, 3% unclustered stars | 1.09 | 2.56 | 1.3% |

![Expected spectra of contaminated samples against mocks](../figures/selection_closed_form.png)

*Pseudo-spectra of 100 contaminated mocks against `expected_cls` (solid), the same model without the multiplicative cross-terms (dashed) and the uncontaminated spectrum (dotted). The contamination dominates below $\ell \approx 100$; the model without cross-terms drifts 0.5–0.9% low above $\ell = 50$, which the mocks resolve.*

## DESI ELG target density from a physical selection

The DESI main ELG selection (Raichoor et al. 2023: $g > 20$, fibre $g < 24.1$, $r - z > 0.15$, $g - r < 0.5(r - z) + 0.1$, $g - r < -1.2(r - z) + 1.6$, on dereddened fluxes) is applied through `selection_function` to COSMOS2020 objects observed under each `nside` 128 pixel's DR9 depth, seeing and extinction, with 8 noise draws per object.
The fibre flux is the Legacy Surveys definition (1.5″ fibre, 1″ Gaussian seeing).
The extended-source noise uses a noise radius 1.26 times the half-light radius, fitted to DR9's own ratio of galaxy to point-source depth.
Stars are a separate, unclustered population whose density scales with the local Gaia stellar density.
The prediction has no free parameter. It is compared with the DESI target density in the same pixels, separately for DECaLS (40,715 pixels) and DES (22,474).

| Survey property | DECaLS observed | DECaLS predicted | DES observed | DES predicted |
|---|---:|---:|---:|---:|
| galaxy depth $g$ − $A_g$ | 2.9% | 5.2% | 4.4% | 2.7% |
| PSF depth $g$ | 8.0% | 2.4% | 3.2% | 2.1% |
| $E(B-V)$ | 11.6% | 4.4% | 6.2% | 2.5% |
| seeing $g$ | 6.8% (falls) | 2.2% (rises) | 1.9% | 0.8% |
| stellar density | 9.2% (falls) | 7.8% (rises) | 5.4% | 3.6% |

*Peak-to-peak swing of the density across 10 percentile bins of each property.*

The galaxy-depth trend is reproduced in form and size: shallow regions gain targets because noise scatters the many faint galaxies over the fibre-magnitude limit more often than it scatters the few bright ones under it.
None of the other trends is reproduced.
Two tests of the obvious suspects fail. First, reddening the sky with CSFD (Chiang 2023, SFD with its extragalactic imprint removed) while dereddening with SFD, a dust-map error, changes the predicted extinction trend by at most 0.1%. Second, COSMOS stars that pass the cuts make the predicted density rise with stellar density, while DESI's falls: the dominant star effect in DR9 is a loss, from blending or unmasked halos, not contamination.
DESI's density also falls by 7% with worse seeing, where the model, in which seeing acts only through noise, predicts a small rise. Tractor's seeing-dependent choice between point-source and galaxy models is the likely missing piece.
The predicted mean density is 3,086 deg⁻² (2,869 noiseless galaxies plus 91 stars) against DESI's 2,439 (DECaLS) and 2,293 (DES). The 27% excess is within what one 1.6 deg² field's sample variance and the HSC–DECam colour terms allow.

![DESI ELG density trends against the physical selection](../figures/selection_desi_elg_trends.png)

*DESI DR9 ELG target density relative to its mean, in percentile bins of each survey property (points; DECaLS filled, DES open), and the physical prediction from COSMOS2020 (solid; dotted: sky reddened by CSFD, dereddened with SFD). Last panel: predicted $n(z)$ of the 10% shallowest and deepest DECaLS pixels; the shallow pixels hold more interlopers below $z = 0.5$. The spikes in $n(z)$ are COSMOS's own large-scale structure, from one 1.6 deg² field, not signal.*

## Spatially varying n(z): clustering and convergence

The ELG selection's per-pixel $n(z)$, which spans mean redshifts 1.05 to 1.12 (5th to 95th percentile of pixels), is turned into per-shell visibilities with `shell_visibility` for 20 matter shells to $z = 2$ (CAMB spectra).
A source sample (S/N > 10 and $r < 23.5$ in DR9, resolution > 0.3) gives per-pixel lensing weights through `lensing.born_source_weights`.
Forty lognormal shell mocks, sampled with `clustering.sample_galaxies` and the per-shell visibility, plus stars, test `expected_cls` for the lens auto-spectrum, the lens–convergence cross-spectrum and the convergence auto-spectrum. The $\chi^2/\ell$ values are 1.14, 1.12 and 1.15 over $2 \le \ell \le 512$; every spectrum is within 1.5% for $\ell \ge 50$.
Against the same angular selection with the footprint-mean $n(z)$, the varying $n(z)$ changes the lens auto-spectrum by 0.3–0.6% for $\ell > 30$, the cross-spectrum by −7 to −9% and the convergence auto-spectrum by +3 to +7%.
Deep regions hold both more sources and more distant ones, so source density and lensing efficiency are correlated across the sky.

![Variable-depth spectra against shell mocks](../figures/selection_variable_depth.png)

*Lens auto-spectrum, lens–convergence cross-spectrum and convergence auto-spectrum: 40 shell mocks against `expected_cls` with the per-pixel $n(z)$ (solid) and with the footprint-mean $n(z)$ under the same angular selection (dashed).*

The same machinery against CARDiAC (Baleato Lizancos & White 2023) on its own example is shown below. The example is a Gaussian $n(z)$ at $z = 0.59$ with $\sigma_z = 0.06$, its mean shifted pixel by pixel with rms 0.01, at `nside` 128, run through 40 shells. The fractional change of the galaxy spectrum is 1.35–1.43% here against 1.37–1.48% from CARDiAC for $50 \le \ell \le 256$, with the same template-specific wiggles; `narcissus` is 3% lower on average, as the shell windows widen $n(z)$ by $\Delta z^2/6$. It takes 3.3 s against 71 s.

![CARDiAC comparison](../figures/selection_vs_cardiac.png)

*Fractional change of the angular galaxy spectrum from a varying mean redshift, CARDiAC (Limber) against `narcissus` (exact coupling, 40 shells); right, the ratio of the mean-$n(z)$ spectra themselves (different projections of different CAMB set-ups; it cancels in the left panel).*

## Spatially varying n(z): shear

A shear analysis measures the shear of sources, not their convergence, so the same variable-depth source sample is tested in spin 2.
Sources are drawn as unclustered randoms with `sample_randoms`, which places each source in its pixel and draws its redshift from that pixel's $n(z)$ (0.3 arcmin⁻² where all of the parent passes, 1.46 million sources per mock).
Each source carries the shear of every matter shell weighted by its own Born weight at its redshift, and the pixel sum of their shears is the observed field.
Its expectation is $\sum_s \lambda_p \bar q_s(p)\,\gamma_s(p)$, with $\lambda_p$ the expected source count and $\bar q_s(p)$ the Born weight averaged over the pixel's $n(z)$.
`expected_cls` with `spins=(2, 2)` and `(0, 2)` predicts the EE and BB pseudo-spectra and the cross-spectrum with the ELG lens density. Noise is measured on the same sources with randomised shear orientations.

| | Result |
|---|---|
| NaMaster spin-2 and spin-0×2 coupling, one pair of shell windows | EE $3.6\times10^{-6}$, BB $4\times10^{-12}$ of the BB maximum, lens–shear $6.6\times10^{-6}$ relative |
| 20 mocks, $2 \le \ell \le 512$, EE / BB / lens × shear | $\chi^2/\ell$ = 1.31, 1.39, 1.10 (1.12 expected from 20 mocks); binned within 1.5% at $\ell \ge 50$; EE − BB, free of the noise subtraction, within 2σ in every bin |
| Varying against footprint-mean source $n(z)$, same angular selection | EE +2 to +7%, BB +0.6 to +7%, lens × shear 0 to −1.4% |

**How significant the $\chi^2/\ell$ excess is.** Neighbouring multipoles are correlated through the mask (residual correlation 0.3–0.45 at lag 1), so $\chi^2/\ell$ scatters more than for independent multipoles. Splitting the 20 mocks into random halves and comparing them gives $1.12 \pm 0.09$ as the null distribution. With unbiased errors the `nside` 256 values are 1.25 (EE, 1.4σ high), 1.32 (BB, 2.2σ) and 1.05 (lens × shear).
The one coherent residual is in BB at $300 \le \ell \le 512$: +0.8% (mean residual +0.6σ per multipole). Above $\ell \approx$ `nside` the pixelised product of the weight map and the shear field departs from the continuous product the expectation describes.
Rerunning the test at `nside` 512, with everything else equal (`python scripts/validate_selection.py shear` with `SHEAR_NSIDE=512`), removes it: −0.1% at $300 \le \ell \le 512$.
The remaining excess $\chi^2/\ell$ is scatter, not bias. At `nside` 512 the values are 1.13 (EE), 1.38 (BB) and 1.31 (lens × shear), so the excess changes spectrum between two independent mock sets, and in each case sits at $100 \le \ell < 300$ with a mean residual of 0.0σ to −0.1σ.
Averaged over the ranges $30 \le \ell < 100$, $100 \le \ell < 300$ and $300 \le \ell \le 512$, every spectrum agrees with the expectation to 0.7% at `nside` 512.
The usual suspects are excluded by construction:
- The sampling noise of sources is measured on the same sources with randomised orientations, and EE − BB, free of it, agrees in every bin.
- Shear is evaluated at pixel centres in both the mocks and the expectation, so there is no pixel window between them.
- Redshifts inside a pixel follow its binned $n(z)$, matched by bin-averaged Born weights.
- No apodisation is used, and the expectation is of the unapodised weighted map.

The E-to-B leakage of this footprint and weighting is large: the BB pseudo-spectrum is 60% of the EE one at $\ell < 10$ and still 13% of it at $\ell = 450$. It is predicted to the same accuracy as EE.
Holding the source $n(z)$ at its footprint mean under the same angular selection underestimates EE by 2 to 7%. Deep regions hold more and more distant sources, as for the convergence above. Here, unlike the convergence test, only the source $n(z)$ changes; the lens $n(z)$ varies in both.

![Variable-depth shear spectra against mocks](../figures/selection_shear.png)

*Shear EE, BB and lens–shear pseudo-spectra of 20 mocks with shear evaluated at source positions, against `expected_cls` with the per-pixel source $n(z)$ (solid) and with the footprint-mean $n(z)$ (dashed); dotted, the noise from randomised orientations.*

## Randoms

A linearly contaminated mock (0.05 arcmin⁻², 7.5% rms selection) is measured with TreeCorr's Landy–Szalay estimator using four kinds of randoms (3× the galaxy density). The reference is the uncontaminated twin of each mock with uniform randoms; 8 mocks are used.

| Randoms | Fractional bias of $w(\theta)$, $\theta < 0.5°$ | $\theta > 0.5°$ |
|---|---:|---:|
| uniform | +197% | ×61 |
| truth (`sample_randoms` with the forward-model selection) | +1.7% (every bin within 2σ) | +2.9% |
| organised, 100 groups (`organised_visibility`) | +7.5% | +29% |
| organised, 10 groups | +20% | +218% |

Groups of pixels with similar conditions cannot follow a continuous selection exactly; organised randoms need many groups, as KiDS's 100 to 800, and still leave a large-scale residual when the contamination is strong.

![Randoms against the clean twin](../figures/selection_randoms.png)

*Left: $w(\theta)$ of the clean mock and of the contaminated mock with each kind of randoms. Right: fractional bias against the clean twin.*

## Mitigation closure

Known contamination is injected into narcissus lognormal mocks (`nside` 256, DR9 south templates, 0.3 galaxies per arcmin², about 56 per pixel) and removed with each code.
Each mock is generated twice from the same matter field, without and with the contamination, so the difference between a cleaned spectrum and its clean twin is the method's bias, free of cosmic variance.
The table gives that bias averaged over $\ell < 100$, with its error over the mocks.
- *null*: no contamination.
- *linear*: $S = 1 + \sum_k a_k t_k$, 7.5% rms.
- *nonlinear*: product form with quadratic terms, stellar obscuration and 3% unclustered stars.
- *physical*: the DESI-ELG selection predicted above (1.4% rms).

Each code runs with its published settings:
- **NaMaster:** linear deprojection of the 8 templates, with the deprojection bias corrected from the input spectrum.
- **ISD:** linear 1D fits, threshold 2, $\Delta\chi^2_{68}$ calibrated on 40 null mocks.
- **ElasticNet:** 5-fold cross-validation over $\ell_1$ ratios 0.1, 0.5 and 0.9.
- **regressis** (Chaussidon et al. 2022): 12 folds of 1000-pixel patches; random forest with 200 trees, at least 20 pixels per leaf, weights $1/\sqrt{N}$; MLP (10, 8).
- **SYSNet:** the DESI Y1 command line (`desihub/LSS`: 4 × 20 network, Poisson likelihood, 5 folds, 5 chains, batch 1024, learning rate 0.003, weights clipped to [0.5, 2]), with Rezaie et al.'s (2024) 70 epochs instead of DESI's 200 (200 cost 2.5 GPU-hours per mock).

None uses feature selection.

| Method (mocks) | null | linear | nonlinear | physical | null-mock $\chi^2$, Rezaie et al. (2020) form | time per mock |
|---|---:|---:|---:|---:|---:|---:|
| none (30) | +0.0 ± 0.0% | +6583% ± 37% | +5879% ± 37% | +27.3 ± 2.3% | — | — |
| true selection (30) | +0.0 ± 0.0% | -0.8 ± 0.6% | -5.7 ± 0.5% | -1.0 ± 0.4% | — | — |
| NaMaster deprojection (30) | -0.7 ± 0.9% | +0.4 ± 1.2% | +251% ± 4% | +0.6 ± 1.0% | 0.1 | 3 s |
| ISD (DES Y3, `sys_mapping`) (30) | -1.7 ± 0.7% | +17.2 ± 1.6% | +257% ± 5% | +0.4 ± 0.7% | 0.0 | 2 s |
| ElasticNet (DES Y3, `sys_mapping`) (30) | -2.4 ± 0.8% | -4.6 ± 1.1% | +242% ± 4% | -2.6 ± 1.0% | 0.1 | 335 s (8–16 cores) |
| random forest (`regressis`) (23) | -13.4 ± 0.9% | -12.5 ± 1.0% | -16.2 ± 1.0% | -12.6 ± 1.0% | 33.6 | 573 s (8–16 cores) |
| MLP (`regressis`) (23) | -3.6 ± 0.6% | -1.5 ± 0.8% | -7.5 ± 0.8% | -3.1 ± 0.8% | 23.4 | 211 s (8–16 cores) |
| SYSNet (DESI Y1 settings) (20) | -18.4 ± 1.0% | -19.4 ± 1.1% | -24.8 ± 1.1% | -18.6 ± 1.1% | 490.7 | 3078 s (A100 MIG slice) |

**What the null row means, and how it compares with the codes' own papers.**
On mocks with nothing to remove, the linear methods take out at most 2% of the large-scale power, consistent with zero to within 2–3σ. The flexible regressions remove real clustering that happens to correlate with the templates: the random forest 13%, SYSNet 18% and the MLP 4%, each measured to about 1%.
The column in Rezaie et al.'s (2020) form expresses the same bias as the $\chi^2$ of the mean bias over six bandpowers above $\ell = 12$, in units of the error on a mean of 100 mocks (6 degrees of freedom).

The papers, compared on that footing (values read in the papers):
- **Rezaie et al. (2020, Fig. 19), SYSNet on DECaLS DR7 ELG mocks, 100 null mocks.** They found 0.74 with feature selection and 28.98 without; their linear fit gave 16.99 and their quadratic fit 54.15. Our 491 for SYSNet without feature selection is far above their 29.
- **Rezaie et al. (2024, Table B2), DESI LRGs, NN with 9 maps.** It shifts $f_{\rm NL}$ by −27 on clean $f_{\rm NL} = 0$ mocks, with a mean-spectrum $\chi^2$ of 5,481 for 34 degrees of freedom against the error on the mean of 1,000 mocks. That is 548 on our 100-mock normalisation, of the same order as our 491.
- **Chaussidon et al. (2025, Table 14), random forest on uncontaminated EZmocks.** It shifts $f_{\rm NL}$ by −26 (LRG) and −22 (QSO), 1.9 and 1.5 times the single-survey error; linear weights shift it by +1 and −9. Most of the random-forest shift disappears once they correct for the angular integral constraint (their Table 15). This is the same ordering as ours, at about 1σ per bandpower for the random forest.
- **Chaussidon et al. (2022).** Their only null test was on a small eBOSS-mock patch and found "tiny" over-fitting.

No setting explains why we see more than Rezaie et al. (2020) did:
- Our folds, pixel size and network follow the DESI code.
- We use 8 templates, fewer than DESI's 11 or 12, and more maps raise over-correction.
- Our footprint (13,000 deg²) is larger than DR7's, which lowers it.

The difference that does (inferred) is density: their mocks had about 7 galaxies per pixel, ours 56, as in DESI LRG and ELG samples. At low shot noise a flexible regression fits the large-scale structure itself, which is the regime in which Rezaie et al. (2024) also found large over-correction.
The table therefore stands as a statement about these codes at DESI-like densities without feature selection. Feature selection (Rezaie et al. 2020) or a mock-calibrated correction (Rezaie et al. 2024; Chaussidon et al. 2025) is how those papers contain it.

**The other rows.**
- **Linear contamination.** NaMaster recovers it to 0.4%, the MLP to 1.5% and ElasticNet to −4.6%. ISD with linear fits and a threshold of 2 stops early and leaves +17%.
- **Nonlinear contamination.** Every method linear in the templates leaves a residual 2.4 to 2.6 times the clean large-scale signal. The flexible ones end 7–25% below the truth.
- **Physical contamination.** The physical selection is weak and nearly linear in the templates, so the linear methods recover it to 0.4–2.6%.
- **Additive stars.** No weighting, the true one included, undoes them: weights correct the mean density, but the unclustered stars still dilute the clustering by $(1 - f_\star)^2$, −5.6% for $f_\star$ = 3%.

![Bias of each mitigation method against the clean twin](../figures/selection_mitigation_closure.png)

*Mean bandpower bias of the cleaned spectrum against its clean twin, in units of one realisation's statistical error, for each injected contamination. Grey dashed: no correction; black: weighting by the true selection.*

Reproduce with the commands on the [tool page](../tools/selection.md) and

```bash
sbatch --account=<account> --array=0-79 --cpus-per-task=8 --mem=24G --time=01:30:00 slurm/run.sh bash -c \
  'sc=(null linear nonlinear physical); i=$SLURM_ARRAY_TASK_ID; python scripts/validate_selection_mitigation.py run --scenario ${sc[$((i/20))]} --first $((200+i%20)) --count 1 --methods rf,nn'
sbatch --account=<account> --gpus=a100_1g.5gb:1 --array=0-79 --cpus-per-task=2 --mem=16G --time=01:45:00 slurm/run.sh bash -c \
  'sc=(null linear nonlinear physical); i=$SLURM_ARRAY_TASK_ID; python scripts/validate_selection_mitigation.py run --scenario ${sc[$((i/20))]} --first $((200+i%20)) --count 1 --methods sysnet'
sbatch --account=<account> --cpus-per-task=16 --mem=32G --time=02:00:00 slurm/run.sh python scripts/validate_selection_mitigation.py run --scenario linear --first 0 --count 10
python scripts/validate_selection_mitigation.py collect
```
