# Intrinsic alignments, baryons and source effects against the field's codes

`narcissus` builds intrinsic alignments and baryonic feedback into the same lightcone that produces its lensing. This page sets it beside the codes that do each job elsewhere: CCL with FAST-PT for intrinsic-alignment spectra; GLASS, BornRaytrace and UFalcon for intrinsic alignments on shells; BCemu, CAMB's HMcode-2020, cloelib and BaryonForge for feedback.
All were installed and run on the same 8-core Narval node, except BaryonForge, which could not be installed beside the rest of the stack, and the survey mock sets (Euclid Flagship, MICE, DES Buzzard, CosmoGridV1), which are catalogues rather than codes; for those the capability row comes from their papers.
Every row, with its command, is in `results/landscape/ia-baryons.json`.

## Intrinsic alignments

| Code | Models on the lightcone | Accuracy | Time, 40 shells × 4 bins, `nside` 1024 | Peak memory | Differentiable |
|---|---|---|---|---|---|
| `narcissus` | NLA, density-weighted NLA, TATT; $z$ and luminosity scaling; per shell or per bin; off-grid at galaxies | NLA amplitude $1.7\times10^{-4}$ from CCL; GI and II spectra of NLA within 0.8% and TATT within 1.7% of CCL (one bin 9%, see below) | 2.0 s (NLA); TATT draw 8.5 s | 9.8 GiB | in the alignment parameters, $n(z)$ and the fields |
| GLASS 2026.5 | NLA (private `_kappa_ia_nla`) | amplitude $1.2\times10^{-5}$ from CCL once given a growth factor, which its CAMB adapter lacks | 8.7 s | 7.6 GiB | no |
| BornRaytrace | NLA | amplitude $1.9\times10^{-4}$ (its lensing module fails to import on SciPy 1.18 without patching) | 10.7 s | 7.6 GiB | no |
| UFalcon 2.0.0 | NLA, weights integrated across shells | amplitude $1.9\times10^{-4}$ | 12.6 s, 77% in its quadrature | 7.6 GiB | no |
| CosmoGridV1 (not run) | NLA through UFalcon on N-body shells | | | | no |
| Euclid Flagship, MICE (not run) | per-galaxy alignments of centrals and satellites from halo shapes (Hoffmann et al. 2022) | | | | no |
| DES Buzzard (not run) | none in the released shapes | | | | |

**Wins.** `narcissus` is the only one of these with TATT on a lightcone, and with gradients; it is 4.4–6.3 times faster for NLA maps; as extra rows in its streaming Born pass, NLA adds 1.3 s to lensing alone (7.40 s against 6.14 s).
**Losses.** It uses 2.2 GiB more peak memory, which we attribute (not measured separately) to drawing the shell stack in JAX next to its random-number temporary; this could be closed by drawing in place but matters only when the stack is materialised, which the streaming route avoids. It evaluates $C_1(z)$ at each shell's effective redshift where UFalcon integrates it across the shell; at the 100 Mpc shells here the GI spectra still agree with CCL to 0.5%, so this was not changed. It has no halo-model alignment of satellites, which Flagship and MICE have and which needs haloes this lightcone does not contain.
**TATT in one bin.** For $A_1 = 1$, $b_{\rm TA} = 1$, $A_2 = 1$, the lowest bin's II spectrum is 9% above CCL; there one-loop TATT violates $P_{II}P_{\delta\delta} \geq P_{\delta I}^2$ and the residual spectra are clipped to be positive. A Gaussian field cannot represent that model there; the DES-like parameters are unaffected.

## Baryonic feedback

| Code | Models | Against 15 hydrodynamical simulations ($z = 0$, $0.05 < k < 10\,h\,{\rm Mpc}^{-1}$) | Time, 50 $z$ × 200 $k$ | Differentiable |
|---|---|---|---|---|
| `narcissus` | BCemu2025 in JAX, $A_{\rm mod}$, any $S(k,z)$ on any $P(k)$, shell filter | BCemu fit 0.10%–0.69% rms; $A_{\rm mod}$ 2.4%–4.6% | 0.95 ms (2.1 ms with gradient) | yes |
| BCemu 2.0.6 (NumPy backend) | BCemu2025, BCemu2021 | same model; `narcissus` reproduces it to $4\times10^{-16}$ | 45 ms | Flax and Torch backends |
| CAMB 2.0.5 HMcode-2020 | one parameter, $\log T_{\rm AGN}$ | 0.63%–0.89% rms on BAHAMAS without fitting | 0.97 s (full $P(k)$) | no |
| cloelib (in `narcissus.cosmology.theory`) | HMcode-2020 in JAX | within $2.2\times10^{-3}$ of CAMB's response | 4.3 ms (full $P(k)$) | yes |
| BaryonForge 1.0.0 (not run) | baryonification of N-body maps and snapshots around haloes | | | no |

**Wins.** The JAX BCemu is exact and 47 times faster than BCemu's NumPy backend, and its gradients let a seven-parameter fit to one simulation converge in 2–24 s; the suppression carried through 65 shells reproduces CCL's convergence-spectrum suppression to $5\times10^{-4}$.
**Losses.** `narcissus` cannot move matter around haloes as BaryonForge does: lognormal shells have no haloes. Feedback enters through the spectra, which is exact for two-point statistics and approximate beyond. BCemu fits at one redshift are degenerate: two equally good fits to FLAMINGO at $z = 0$ give convergence suppressions differing by 1.5% at $\ell = 2000$.

## Reduced shear, magnification bias and source clustering

No code we found forms the number-weighted source shear with all three effects on a lightcone, so `sources` is checked against direct evaluation and its two-point signatures are reported on mocks ([tool page](../../tools/sources.md)): in a per-pixel mean shear map at $\ell \approx 665$, reduced shear raises $C_\ell^{EE}$ by 0.2%, source clustering ($b = 1$) lowers it by 2.3% in a $z = 0.4$ bin, and magnification bias ($\alpha = 2$) is below 0.05%; with pairs weighted by source counts, magnification bias reaches 0.05% of $\xi_+$ at 37 arcmin, ten times its per-pixel value.

![Wall time and peak memory of NLA map building, and the cost of each feedback model](../../figures/landscape_ia_baryons.png)

*Left: wall time and peak memory to build NLA intrinsic-shear maps for 40 shells and 4 bins at `nside` 1024 in each code. Right: time to evaluate a feedback suppression (or, for CAMB and cloelib, the full power spectrum with feedback) on 50 redshifts and 200 wavenumbers.*

Produced by `scripts/validate_alignments.py`, `scripts/bench_alignments.py`, `scripts/validate_baryons.py` and `scripts/validate_sources.py`, then `python scripts/plot_landscape_ia_baryons.py`.
Problems met in the other codes are listed in [ia-baryons-upstream](ia-baryons-upstream.md).
