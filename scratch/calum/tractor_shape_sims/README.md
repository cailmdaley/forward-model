# Tractor shape image simulations

Which part of a galaxy's light sets the Legacy Surveys DR10 Tractor ellipticity, as a function of
angular size against the PSF, S/N and structure, for the LSx size–alignment result
(felt: `intrinsic_alignments/size-alignment-paper/tractor-shape-image-sims`).

- `tsims/truth.py`: Sérsic components whose isophote shape can change with semi-major axis a
  (bulge+disc, twisted discs, ellipticity gradients), rendered independently of the Tractor.
- `tsims/render.py`: truth × DR10 PsfEx PSF on the DECam pixel grid.
- `tsims/fit.py`: legacypipe DR10.0.1's own detection, blobs and `one_blob` model selection.
- `tsims/experiment.py`: per configuration, the noiseless ring-response kernel and paired-noise realisations.
- `run.py`: the grid. Runs inside `legacysurvey/legacypipe:DR10.0.1` (apptainer) on nibi.
- `sample_inputs.py`: the LSx subsample used to place the grid (runs in the intrinsic_alignments venv).
