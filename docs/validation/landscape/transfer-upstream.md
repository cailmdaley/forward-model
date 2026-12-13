# Upstream candidates found while building the transfer-function emulator

Nothing here has been filed. Each item says what was observed and how to reproduce it.

## DES Y6 Balrog public catalogues: the `rotation` column is half the applied position-angle change

In `fiducial_injected_*.hdf5` and `fiducial_matched_measured_*.hdf5`, rotating the deep-field ellipticity `bdf_g` by the catalogue's `rotation` (degrees) does not reproduce the orientation of the measured metadetect shapes: for 76,627 bright, resolved detections ($T/T_{\rm PSF} > 1.5$, $|g| > 0.2$ in truth and measurement), the measured position angle differs from the deep-field one by `2 * rotation` (93% within 10°), and by `rotation` no better than random (11%, the uniform expectation). Either the column records half the rotation angle or the rendering rotates by twice the recorded value. Anyone pairing Balrog truth shapes with measured shapes needs the factor of two. Reproduce: `scripts/validate_transfer.py` (comment in `_table`), first 300,000 rows of `fiducial_matched_measured_noshear.hdf5`.

## photerr 1.6.0: per-object depths (`m5Template`) still require `tvisRef`

`photerr.ErrorModel(..., m5Template="m5_{band}")` raises `TypeError: unsupported operand type(s) for /: 'float' and 'NoneType'` in `_calculate_m5` unless `tvisRef` is also given, although per-object single-visit depths make the exposure-time scaling unused. Passing any `tvisRef` (here `90.0`) works around it.

## healsparse 1.16.0: `make_uniform_randoms_fast` needs a legacy `RandomState`

Passing a `numpy.random.Generator` as `rng` fails with `AttributeError: 'numpy.random._generator.Generator' object has no attribute 'randint'` (`healSparseRandoms.py`, line 45). The docstring does not say which generator type is expected; `np.random.RandomState` works.
