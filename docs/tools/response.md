# `response`: shear response split into shear and selection

## What it does

A shear estimate divides a mean ellipticity by its response to shear, $R = {\rm d}\langle e\rangle/{\rm d}g$.
The response has two parts: shear changes the measured shape of every galaxy, and it changes which galaxies pass the cuts.
The second part exists even for a perfect shape measurement, because a cut on size, signal to noise or ellipticity favours some orientations over others.

`response_split` measures both from the same galaxies simulated with shear $-\Delta g/2$, $0$ and $+\Delta g/2$.
With $\langle\cdot\rangle_w$ a mean weighted by $w$, and $w_-, w_0, w_+$ the weights in the three simulations (zero for galaxies that are not selected),

- total: $(\langle e_+\rangle_{w_+} - \langle e_-\rangle_{w_-})/\Delta g$,
- shear: $\langle e_+ - e_-\rangle_{w_0}/\Delta g$,
- selection: $(\langle e_0\rangle_{w_+} - \langle e_0\rangle_{w_-})/\Delta g$ (Sheldon & Huff 2017, arXiv:1702.02601).

The three are measured independently, so the residual, total minus the other two, is a check: it vanishes to first order in $\Delta g$ when the bookkeeping is complete.
Errors come from a delete-one-patch jackknife.

## Use it

```python
import numpy as np
from narcissus.measure.response import response_split

# arms: MatchedTable for shear -0.02, 0, +0.02 of the same truth catalogue, matched with
# include_measured_columns=("e1", "snr")
e = np.stack([arm["e1"] for arm in arms])                           # (3, N), NaN where not measured
selected = np.stack([arm["detected"] & (arm["snr"] > 10) for arm in arms])
split = response_split(e, selected, dg=0.04, patch=tile)            # or weights in place of the booleans
split.total, split.shear, split.selection, split.residual           # errors: np.sqrt(np.diag(split.cov))

# difference between two simulations with the same galaxies and patches, e.g. with and without blending
d = blended.samples - isolated.samples
err = np.sqrt((len(d) - 1) ** 2 / len(d) * np.diag(np.cov(d.T)))
```

Keep the shapes of galaxies that fail the cuts.
The selection part needs the unsheared shape of every galaxy that passes in a sheared simulation, and what is missing goes to the residual.
[`blending.accumulate_arm`](blending.md) takes the selection part, measured for both components, as `r_sel`.

Galaxies come in blends, and a companion at the same redshift is sheared together with the galaxy while one at another redshift is not.
[`TruthCatalog.with_added_shear`](contracts.md) places companions for both cases.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| Selection part for Gaussian ellipticities of width $\sigma$ cut at $\lvert e\rvert < c$, nine cuts | $-t/(e^t - 1)$ with $t = c^2/2\sigma^2$ | within 1.7σ; errors 0.0007 to 0.003 on values from −0.91 to −0.05 |
| Same with a Gaussian weight of width $s$ | $-\sigma^2/(\sigma^2 + s^2)$ | within 1.7σ; errors 0.0001 to 0.0008 |
| Jackknife errors, 200 independent samples | unit-variance pulls | standard deviation 0.92 ± 0.05 |
| Image simulation of 40,000 single galaxies, cuts on S/N, resolution and ellipticity | total = shear + selection | 0.865 ± 0.017 = 1.019 ± 0.004 − 0.156 ± 0.016, residual 0.0016 ± 0.0015 |
| Same, dropping the shapes of galaxies that fail the cuts | — | residual −0.067 ± 0.010 |

The image simulations draw exponential galaxies in 0.7 arcsec seeing, half of which pass the cuts, and measure them with GalSim's REGAUSS.
They are repeated with a companion 1.5 to 4 arcsec from every galaxy and 0.25 to 2 times its flux.
The table gives the change of each part relative to the galaxies alone, with and without the [neighbour mask](neighbours.md):

| Companion | Mask | Total | Shear | Selection |
|---|---|---:|---:|---:|
| sheared with the galaxy | none | −0.324 ± 0.022 | −0.115 ± 0.009 | −0.186 ± 0.019 |
| not sheared | none | −0.299 ± 0.017 | −0.281 ± 0.006 | −0.011 ± 0.016 |
| sheared with the galaxy | neighbour mask | −0.087 ± 0.015 | −0.065 ± 0.006 | −0.021 ± 0.014 |
| not sheared | neighbour mask | −0.056 ± 0.015 | −0.056 ± 0.004 | −0.003 ± 0.015 |

The totals for the two kinds of companion agree within the errors, but for different reasons, which only the split shows.
An unsheared companion dilutes the shape response.
A sheared one dilutes it less than half as much, but moves with the shear, which changes the selection.
The mask removes 73% of the change for sheared companions and 81% for unsheared ones.

Numbers in `results/response_validation.json`, from (`sep` from PyPI)

```bash
sbatch --account=<account> --cpus-per-task=16 --mem=24G --time=00:40:00 slurm/run.sh python scripts/validate_response.py
```

![Selection response against its closed form, and the change of response from a companion](../figures/response_validation.png)

*Left: selection response of a cut on ellipticity against the closed form. Right: change of the total, shear and selection response when every galaxy gets a companion.*

## Limits

- **One component at a time.** The input is the ellipticity along the applied shear; run the other component for the second diagonal element. Off-diagonal elements are not formed.
- **Finite shear step.** The split is exact to first order in $\Delta g$.
- **Shapes that exist in one simulation only** go to the residual. With unmasked, sheared companions it is −0.021 ± 0.008, where the blend is at times measured in only some of the simulations (a reading of the result, not a separate test).
- **The blend numbers are an illustration.** Every galaxy has a close companion, and REGAUSS is not calibrated. They are not a prediction of the bias of a survey.
- Not differentiable.
