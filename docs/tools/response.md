# `response`: shear response split into shear and selection

To estimate shear, you divide a mean ellipticity by its response to shear, $R = {\rm d}\langle e\rangle/{\rm d}g$.
The response has two parts: shear changes every galaxy's measured shape, and it changes which galaxies pass the cuts.
`response_split` measures both parts from the same galaxies simulated with shear $-\Delta g/2$, $0$, and $+\Delta g/2$, following Sheldon & Huff (2017, arXiv:1702.02601) for the selection part.
It measures the total, shear, and selection parts independently, so their residual is a check: it vanishes to first order in $\Delta g$ when the bookkeeping is complete.
It estimates errors with a delete-one-patch jackknife.

## Usage

```python
import numpy as np
from narcissus.measure.response import response_split

# arms: MatchedTable for shear -0.02, 0, +0.02 of the same truth catalogue
e = np.stack([arm["e1"] for arm in arms])                           # (3, N), NaN where not measured
selected = np.stack([arm["detected"] & (arm["snr"] > 10) for arm in arms])
split = response_split(e, selected, dg=0.04, patch=tile)            # or weights in place of the booleans
split.total, split.shear, split.selection, split.residual           # errors: np.sqrt(np.diag(split.cov))
```

Keep the shapes of galaxies that fail the cuts.
The selection part needs the unsheared shape of every galaxy that passes in a sheared simulation, and `response_split` assigns whatever is missing to the residual.
[`blending`](blending.md) takes the selection part as `r_sel`.

## Validation

| What | Reference | Agreement |
|---|---|---|
| Selection part for Gaussian ellipticities of width $\sigma$ cut at $\lvert e\rvert < c$, nine cuts | closed form $-t/(e^t - 1)$, $t = c^2/2\sigma^2$ | within 1.7σ |
| Jackknife errors, 200 independent samples | unit-variance pulls | standard deviation 0.92 ± 0.05 |
| Image simulation of 40,000 single galaxies with S/N, resolution and ellipticity cuts | total = shear + selection | 0.865 ± 0.017 = 1.019 ± 0.004 − 0.156 ± 0.016, residual 0.0016 ± 0.0015 |
| Same, dropping the shapes of galaxies that fail the cuts | — | residual −0.067 ± 0.010 |

To show why the split matters, we repeated the image simulation with a companion 1.5 to 4 arcsec from every galaxy.
Without a mask, a companion sheared with the galaxy and an unsheared one change the total response by the same amount within errors (−0.324 ± 0.022 and −0.299 ± 0.017), but for different reasons.
The unsheared companion dilutes the shape response (shear part −0.281 ± 0.006).
The sheared companion moves with the shear and changes the selection (−0.186 ± 0.019).
The [neighbor mask](neighbours.md) removes 73% of the change for sheared companions and 81% for unsheared ones.
We computed the numbers with `validation/validate_response.py`.

![Selection response against its closed form, and the change of response from a companion](../figures/response_validation.png)

*The selection response of an ellipticity cut follows its closed form (left), and a companion changes the shear and selection parts differently depending on whether it is sheared (right).*

## Limitations

- One shear component at a time: `response_split` doesn't compute off-diagonal response elements.
- The split is exact to first order in $\Delta g$.
- `response_split` assigns shapes that exist in only one simulation to the residual.
- The blend numbers are an illustration, not a prediction of a survey's bias: every galaxy has a close companion, and the shape measurement (GalSim REGAUSS) isn't calibrated.
- Not differentiable.
