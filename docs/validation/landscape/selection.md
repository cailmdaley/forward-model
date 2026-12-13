# Clustering-systematics selection: the field

[`selection`](../../tools/selection.md) against the codes the field uses to model and to remove photometric clustering systematics, on the same Narval nodes (16 cores of an AMD EPYC Zen 2 CPU node) at the same problem sizes, steady state after compilation.
No public code forward-models a physically derived selection with a spatially varying $n(z)$ through to the expected two-point data vector; the comparison is therefore stage by stage.
For the expected spectrum of a selected sample, `selection.expected_cls` agrees with NaMaster's mode-coupling matrix to $2\times10^{-5}$ or better, is 1.0 to 5.6 times faster for one tracer at `nside` 256 to 2048, and 19 to 110 times faster for a 20-shell variable-depth sample, whose shell pairs NaMaster needs one workspace each for; its memory is 0.9 to 1.4 times NaMaster's.
For per-object photometric noise it is 7.5 times faster than `photerr` and closer to DR9's own galaxy depths (8% low, against 24% and 68% high for `photerr`'s GAaP and aperture models).
For making a contaminated catalogue, it is level with `sys_mapping` (12% slower, from the position sampler) and 1.7 times faster than `regressis`'s mock thinning.
VARIABLE_NZ_SENTENCE
MITIGATION_SENTENCE
Every row is in `results/landscape/selection.json`.

![Expected-spectrum cost, mitigation closure and the variable-n(z) effect](../../figures/landscape_selection.png)

*(a) Wall time and (b) peak memory of the expected pseudo-spectrum of a selected sample against `nside` (`lmax = 2 nside`, window `lmax = 3 nside - 1`), for one tracer and for 20 shells: `narcissus` against NaMaster's coupling matrix (for 20 shells, 3 of the 210 shell-pair workspaces timed and scaled). (c) Worst bias of the cleaned spectrum at $\ell < 100$, in units of the per-bandpower statistical error, for each mitigation code and each injected contamination. (d) Fractional change of the angular galaxy spectrum from a spatially varying mean redshift, CARDiAC against `narcissus`.*

## Expected spectrum of a selected sample

Problem: the DR9 south footprint and a linear template selection (8 DR9 maps), the pseudo-spectrum $\langle\tilde C_\ell\rangle$ to `lmax = 2 nside` from a galaxy spectrum to `3 nside - 1`; for 20 shells, a lens sample whose selection differs from shell to shell. `narcissus` evaluates the coupling as a product of correlation functions on Gauss–Legendre nodes; NaMaster (pymaster 3.0.1, built with GSL 2.7, FFTW 3.3.10 and CFITSIO 4.5.0) builds the Wigner-3j coupling matrix per pair of windows and multiplies.

BENCH_TABLE

Agreement between the two, one tracer: $1.6\times10^{-5}$ (`nside` 256), $2.6\times10^{-6}$ (512), $4.8\times10^{-7}$ (1024), $1.8\times10^{-7}$ (2048), maximum relative difference over $2 \le \ell \le 2\,$`nside`.
Where NaMaster wins: memory, by up to 1.4 times at `nside` 256–512 for 20 shells (the window cross-spectra of all shell pairs are held at once), and for many spectra sharing one window, where its coupling matrix, once built, is applied in $O(\ell_{\max}^2)$ like ours; a coupling matrix is also what an estimator needs to decouple, which is analysis and stays NaMaster's.

## Photometric noise

| Code | DR9 $\sigma_{\rm gal}/\sigma_{\rm point}$, model/data (16–84%) | $10^6$ galaxies × 3 bands | Per-object seeing | Differentiable |
|---|---|---:|---|---|
| `selection.flux_error` / `observe_fluxes` | 0.918 (0.903–0.932); 1.00 with the fitted noise radius | 0.092 s | yes | yes |
| `photerr` 1.6.0, `auto` aperture | 1.68 (1.57–1.78) | 0.685 s | no (one PSF per band) | no |
| `photerr` 1.6.0, GAaP | 1.24 (1.19–1.28) | — | no | no |

The data column is DR9's ratio of point-source to galaxy (0.45″ exponential) depth, per pixel, against each code's extended-source scaling at the pixel's seeing. `photerr` models aperture photometry, which is noisier than DR9's model fits; that is a difference of survey, not a bug.

## Contaminated catalogues

CONTAMINATE_TABLE

## Mitigation closure

MITIGATION_TABLE

## Variable-depth spectra

CARDIAC_TABLE

## Capability

| Code | Run here | What it does and does not do |
|---|---|---|
CAPABILITY_TABLE
