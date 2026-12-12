# narcissus documentation

Start with the design, then read the page of the tool you need. Every tool page has the same four parts: what it does, how to call it, what it was checked against, and its limits.

## Design

- [Design](design.md): the toolbox, the data that flows between tools, and what differentiability is for.

## Tools

From cosmology to catalogue, in the order the data flows:

1. [`theory`](tools/theory.md): shell power spectra.
2. [`lognormal`](tools/lognormal.md): matter shells.
3. [`lensing`](tools/lensing.md): convergence and shear.
4. [`cmb`](tools/cmb.md): the observed CMB-lensing map.
5. [`condition`](tools/condition.md): realisations constrained by data.
6. [`catalog`](tools/catalog.md): shear at galaxy positions.
7. [`pixel`](tools/pixel.md): images.

Underneath them: [`sht`](tools/sht.md) (harmonic transforms) and [`contracts`](tools/contracts.md) (table formats).

## Validation

- [Against GLASS](validation/glass.md): map-for-map and ensemble agreement of the lightcone.
- [Speed](validation/speed.md) and [scaling](validation/scaling.md): wall time and memory up to `nside = 8192`.
- [Massive neutrinos](validation/neutrinos.md): why lensing shells need total matter, and what it costs to get it wrong.

## Working here

- [Development](development.md): environment, running tests and validation on a cluster, adding a tool.
