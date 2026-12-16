# `neighbours`: neighbour masks and undeblended companions

## What it does

Most galaxies in a deep ground-based image have another source within a few arcseconds.
`narcissus.measure.neighbours` handles the two cases that follow.

- **The detection code separated the neighbour.** `uberseg_labels` gives each pixel of a segmentation map to the source whose segment is nearest. The pixels not given to a source are its neighbour mask, known as "uberseg" (Jarvis et al. 2016, arXiv:1507.05603), which keeps the neighbour's light out of a shape measurement.
- **The detection code did not.** `companion_census` takes the true objects and their [match](measure.md) to the detections, and lists the true companions of every detected object with their separation, flux ratio and whether they were detected separately. The ones that were not are *undeblended*: their light is in the primary's measurement and the measured catalogue does not say so. `expected_companions` gives the number of companions that sources placed at random would have, the baseline for a clustering excess.

On simulated pairs in 0.7 arcsec seeing, SEP (the SExtractor algorithms as a library) separates half of the companions at 1.3 arcsec when the two fluxes are within a factor of 2.2, and at 1.9 arcsec when the companion is 5 to 10 times fainter.
In a field of 100 sources per arcmin², 14% of detected objects hide a companion with at least a tenth of their flux within 2 arcsec.

## Use it

```python
from narcissus.measure import match, neighbours

labels = neighbours.uberseg_labels(segmap)              # whole image, once
mask = labels[stamp] != label                           # True on pixels that belong to a neighbour

matched = match(truth, measured, match_radius_arcsec=1.0)
census = neighbours.companion_census(truth, matched, band="r", max_sep_arcsec=2.0, min_flux_ratio=0.1)
hidden = census.primary[~census.deblended]              # truth rows with an undeblended companion

lam = neighbours.expected_companions(flux, flux_all, area_arcsec2, max_sep_arcsec=2.0, min_flux_ratio=0.1)
p_any = 1 - np.exp(-lam)                                # chance of at least one companion, random positions
```

`run_sextractor(..., segmap_path=...)` writes a segmentation map.
The `MERGED` flag of `match` also marks blends, for friends-of-friends groups with more true objects than detections.
The census differs in naming the companion, so a cut on its flux and separation is possible.
Two blended sources of equal flux are detected midway between them, so give `match` a radius of at least half the separation below which the detection code merges pairs.

## Checked against

| What | Reference | Agreement |
|---|---|---|
| Neighbour mask, 200 stamps of 48×48 pixels in a crowded field | exhaustive search for the nearest segmented pixel | identical on all 459,049 pixels with a unique answer; 1,751 are equally far from the source and a neighbour |
| Pairs within 3 arcsec among 200,000 sources | astropy `search_around_sky` | the same 43,863 pairs; separations within $2\times10^{-11}$ arcsec |
| Fraction of unclustered sources with a brighter companion within 3 arcsec, in four flux quartiles | `expected_companions` | 31.7, 24.1, 15.1, 5.4% against 31.7, 23.8, 15.1, 5.3%; largest deviation 1.3σ |
| Undeblended companions of 20,000 isolated pairs | `MERGED` flag, linking length 4.2 arcsec | the same pairs |
| Undeblended companions in a crowded field, within 2 arcsec and above a flux ratio of 0.1 | `MERGED` flag | a 0.5 arcsec linking length misses 80% of them; 2 arcsec misses 0.1%, but 25% of the objects it flags have no such companion |

Numbers in `results/neighbours_validation.json`, from (`sep` from PyPI)

```bash
sbatch --account=<account> --cpus-per-task=2 --mem=16G --time=00:20:00 slurm/run.sh python scripts/validate_neighbours.py
```

![Neighbour mask of one source, deblended fraction against separation, and companions of random sources](../figures/neighbours_validation.png)

*Left: the neighbour mask (shaded) of the central source of a crowded stamp, with the segments outlined. Middle: fraction of companions SEP detects separately, for three flux ratios. Right: fraction of unclustered sources with a brighter companion within 3 arcsec, against the expectation.*

## Limits

- **The mask is as good as the segmentation.** It removes detected neighbours only, and the light of a neighbour that spreads into the source's own pixels stays. [`response`](response.md) measures what is left.
- **Detected objects are not a random sample.** In the crowded field, sources with a brighter companion are detected 21% of the time and the others 74%. Detected objects therefore have fewer companions (20.4%) than `expected_companions` gives for their fluxes (26.1%), while all sources agree with it (27.3% against 27.2%). Compare the census of a clustered field with that of the same sources at random positions, put through the same detection.
- **It needs the truth**: a simulation, injected sources, or a deeper and sharper catalogue converted to a `TruthCatalog`. Companions below that catalogue's limit are missed.
- The official MEDS implementation of uberseg was not run; the reference above is a direct search written from the definition.
- Not differentiable.
