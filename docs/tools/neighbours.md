# `neighbours`: neighbour masks and undeblended companions

Most galaxies in a deep ground-based image have another source within a few arcseconds, and `narcissus.measure.neighbours` handles both outcomes.
When the detection code separated the neighbour, `uberseg_labels` builds the "uberseg" neighbour mask (Jarvis et al. 2016, arXiv:1507.05603), which gives each pixel to the nearest segment and so keeps the neighbour's light out of a shape measurement.
When it did not, `companion_census` uses the truth and its [match](measure.md) to list the *undeblended* companions of every detected object, whose light is in the measurement without the catalogue saying so; `expected_companions` gives the count for random positions, the baseline for a clustering excess.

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

Two blended sources of equal flux are detected midway between them, so give `match` a radius of at least half the separation below which the detection code merges pairs.

## Validation

| What | Reference | Agreement |
|---|---|---|
| Neighbour mask, 200 stamps of 48×48 pixels in a crowded field | exhaustive search for the nearest segmented pixel | identical on all 459,049 pixels with a unique answer |
| Pairs within 3 arcsec among 200,000 sources | astropy `search_around_sky` | the same 43,863 pairs |
| Fraction of unclustered sources with a brighter companion within 3 arcsec, four flux quartiles | `expected_companions` | 31.7, 24.1, 15.1, 5.4% against 31.7, 23.8, 15.1, 5.3% |
| Undeblended companions in a crowded field | the friends-of-friends `MERGED` flag of `match` | a 0.5 arcsec linking length misses 80% of them; 2 arcsec misses 0.1%, but 25% of the objects it flags have none |

On simulated pairs in 0.7 arcsec seeing, SEP (the SExtractor algorithms as a library) separates half of the companions at 1.3 arcsec when the two fluxes are within a factor of 2.2.
In a field of 100 sources per arcmin², 14% of detected objects hide a companion with at least a tenth of their flux within 2 arcsec.
Numbers from `scripts/validate_neighbours.py`.

![Neighbour mask of one source, deblended fraction against separation, and companions of random sources](../figures/neighbours_validation.png)

*The neighbour mask of one crowded source (left), the fraction of companions SEP separates against separation (middle), and companion counts of unclustered sources against `expected_companions` (right).*

## Limits

- The mask removes detected neighbours only; light that spreads into the source's own pixels stays, and [`response`](response.md) measures what is left.
- Detected objects are not a random sample: in the crowded field, sources with a brighter companion are detected 21% of the time and the others 74%. Compare a clustered field with the same sources at random positions, put through the same detection.
- The census needs the truth: a simulation, injected sources, or a deeper catalogue.
- The official MEDS implementation of uberseg was not run; the reference is a direct search written from the definition.
- Not differentiable.
