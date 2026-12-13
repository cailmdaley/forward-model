# Selection on the DESI Legacy Imaging footprint

The checks behind [`selection`](../tools/selection.md), all on the DR9 south footprint (DECaLS and DES, `FRACAREA` > 0.95, $E(B-V) < 0.15$; about 13,000 deg²).
The templates and observing conditions are the DR9 survey-property maps (`pixweight-1-dark`: Gaia stellar density, SFD $E(B-V)$, point-source and galaxy depths and PSF sizes in $g, r, z$).
The galaxy population is COSMOS2020 (Weaver et al. 2022): HSC $g, r, z$ photometry used as DECam, HST half-light radii, LePhare redshifts; 72,000 galaxies and 3,400 stars over 1.59 deg².
In summary: the expected spectra are exact against mocks for densities, convergence and shear; the physical selection reproduces the DESI ELG depth trend and none of the others; randoms drawn from the forward-model selection are unbiased; and the closure with the field's mitigation codes shows where each method fails.

## Expected spectra of contaminated samples

Gaussian galaxy fields (a smooth, galaxy-like spectrum, `nside` 256) are contaminated with 8 standardized DR9 templates, Poisson-sampled with [`galaxies.sample_positions_from_delta`](../tools/galaxies.md) at 0.3 arcmin⁻², and their pseudo-spectra (`healpy.anafast` of the masked overdensity) compared with `expected_cls` plus the analytic shot noise, over 100 mocks.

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

The ELG selection's per-pixel $n(z)$, which spans mean redshifts 1.06 to 1.13 (5th to 95th percentile of pixels), is turned into per-shell visibilities with `shell_visibility` for 20 matter shells to $z = 2$ (CAMB spectra).
A source sample (S/N > 10 and $r < 23.5$ in DR9, resolution > 0.3) gives per-pixel lensing weights through `lensing.born_source_weights`.
Forty lognormal shell mocks, sampled with `galaxies.sample_galaxies` and the per-shell visibility, plus stars, test `expected_cls` for the lens auto-spectrum, the lens–convergence cross-spectrum and the convergence auto-spectrum. The $\chi^2/\ell$ values are 1.17, 1.12 and 1.15 over $2 \le \ell \le 512$; every spectrum is within 1% for $\ell \ge 50$.
Against the same angular selection with the footprint-mean $n(z)$, the varying $n(z)$ changes the lens auto-spectrum by 0.3–0.6% for $\ell > 30$, the cross-spectrum by −7 to −8.5% and the convergence auto-spectrum by +3 to +7%.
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
| Varying against footprint-mean source $n(z)$, same angular selection | EE +2 to +6.4%, BB +0.6 to +6%, lens × shear −0.3 to −1.4% |

The E-to-B leakage of this footprint and weighting is large: the BB pseudo-spectrum is half the EE one at $\ell < 10$ and still 10% of it at $\ell = 500$. It is predicted to the same accuracy as EE.
Holding the source $n(z)$ at its footprint mean under the same angular selection underestimates EE by 2 to 6%. Deep regions hold more and more distant sources, as for the convergence above. Here, unlike the convergence test, only the source $n(z)$ changes; the lens $n(z)$ varies in both.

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

MITIGATION_SECTION

Reproduce with the commands on the [tool page](../tools/selection.md) and

```bash
sbatch --account=<account> --array=0-79 --cpus-per-task=8 --mem=24G --time=01:30:00 slurm/run.sh bash -c \
  'sc=(null linear nonlinear physical); i=$SLURM_ARRAY_TASK_ID; python scripts/validate_selection_mitigation.py run --scenario ${sc[$((i/20))]} --first $((200+i%20)) --count 1 --methods rf,nn'
sbatch --account=<account> --gpus=a100_1g.5gb:1 --array=0-79 --cpus-per-task=2 --mem=16G --time=01:45:00 slurm/run.sh bash -c \
  'sc=(null linear nonlinear physical); i=$SLURM_ARRAY_TASK_ID; python scripts/validate_selection_mitigation.py run --scenario ${sc[$((i/20))]} --first $((200+i%20)) --count 1 --methods sysnet'
sbatch --account=<account> --cpus-per-task=16 --mem=32G --time=02:00:00 slurm/run.sh python scripts/validate_selection_mitigation.py run --scenario linear --first 0 --count 10
python scripts/validate_selection_mitigation.py collect
```
