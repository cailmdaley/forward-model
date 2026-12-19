# `neighbours`: neighbor masks and undeblended companions

Most galaxies in a deep ground-based image have another source within a few arcseconds.
The detection code either separates that neighbor or doesn't, and `narcissus.measure.neighbours` handles both cases.
If the detection code separated the neighbor, `uberseg_labels` builds the "uberseg" neighbor mask (Jarvis et al. 2016, arXiv:1507.05603).
It assigns each pixel to the nearest segment, which keeps the neighbor's light out of a shape measurement.
If it didn't, `companion_census` uses the truth and its [match](measure.md) to list the *undeblended* companions of every detected object: companions whose light enters the measurement with no entry in the catalog.
`expected_companions` returns the count for random positions, the baseline for a clustering excess.

## Usage

```python
from narcissus.measure import match, neighbours

labels = neighbours.uberseg_labels(segmap)              # whole image, once
mask = labels[stamp] != label                           # True on pixels that belong to a neighbour

matched = match(truth, measured, match_radius_arcsec=1.0)
census = neighbours.companion_census(truth, matched, band="r", max_sep_arcsec=2.0, min_flux_ratio=0.1)
hidden = census.primary[~census.deblended]              # truth rows with an undeblended companion

lam = neighbours.expected_companions(flux, flux_all, area_arcsec2, max_sep_arcsec=2.0, min_flux_ratio=0.1)
```

The detection code places a blend of two equal-flux sources midway between them.
Give `match` a radius of at least half the separation below which the detection code merges pairs.

## Validation

| What | Reference | Agreement |
|---|---|---|
| Neighbor mask, 200 stamps of 48×48 pixels in a crowded field | exhaustive search for the nearest segmented pixel | identical on all 459,049 pixels with a unique answer |
| Pairs within 3 arcsec among 200,000 sources | astropy `search_around_sky` | the same 43,863 pairs |
| Fraction of unclustered sources with a brighter companion within 3 arcsec, four flux quartiles | `expected_companions` | 31.7, 24.1, 15.1, 5.4% against 31.7, 23.8, 15.1, 5.3% |
| Undeblended companions in a crowded field | the friends-of-friends `MERGED` flag of `match` | with a 0.5 arcsec linking length the flag misses 80% of them; with 2 arcsec it misses 0.1%, but 25% of the objects it flags have none |

On simulated pairs in 0.7 arcsec seeing, SEP (the SExtractor algorithms as a library) separates half of the companions at 1.3 arcsec when the two fluxes are within a factor of 2.2.
In a field of 100 sources per arcmin², 14% of detected objects have a hidden companion with at least a tenth of their flux within 2 arcsec.
We computed the numbers with `validation/validate_neighbours.py`.

![Neighbor mask of one source, deblended fraction against separation, and companions of random sources](../figures/neighbours_validation.png)

*The neighbor mask of one crowded source (left), the fraction of companions SEP separates against separation (middle), and companion counts of unclustered sources against `expected_companions` (right).*

## Limitations

- The mask removes detected neighbors only. Neighbor light that spreads into the source's own pixels stays, and [`response`](response.md) measures what's left.
- Detected objects aren't a random sample: in the crowded field, the detection code finds sources with a brighter companion 21% of the time and other sources 74% of the time. Compare a clustered field with the same sources at random positions, run through the same detection.
- The census needs the truth: a simulation, injected sources, or a deeper catalog.
- We didn't run the official MEDS (Multi-Epoch Data Structure) implementation of uberseg; the reference is a direct search that we wrote from the definition.
- Not differentiable.
