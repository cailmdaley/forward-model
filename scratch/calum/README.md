# Calum's image-level code staged for `narcissus`

Staged on branch `calum-code-staging` (13 Dec 2026) so `narcissus` agents on Nibi, Narval, Fir, or macOS can read all five requested image-level codebases without hitting owner-only directories. Nothing on `main` was modified.

## Directory map

| Directory | Source on Nibi | Target in `narcissus` | What is inside |
|---|---|---|---|
| `megacam_fp_psf/` | `/project/6001537/cmurray/megacam_fp_psf/` | `narcissus.surveys` + `psf` | Exposure & site metadata fetchers (`meta/get_headers.py`, `meta/get_cadc.py`, `meta/get_mkwc.py`) for the 16,872 UNIONS r-band exposures, CADC TAP table, and Maunakea DIMM/MASS seeing; plus MegaCam focal-plane PSF models (`fp2.py`–`fp6.py`, `optfit.py`, `optcoef.py`, `modecoef.py`, `scoregp.py`, `hdr.py`, `layout.py`, `chromtwins.py`, `realcolour.py`, `bf*.py`). |
| `psf_improved/` | `/project/6001537/cmurray/psf_improved/` | `psf` | ShapePipe/PSFEx/Piff refit and moment-space correction waterfall (`refit.py`, `stack.py`, `score_exp.py`, `score_stack.py`, `size_by_mag.py`), campaign orchestration (`river/`), `m2_twin/` (including vendored `genshear`), `psfdetect/`, `sampleA/`, `twin/`, `truepsf/`, and `regions/`. |
| `psf_atmosphere/` | `/project/6001537/cmurray/psf_atmosphere/` | `psf` | Atmospheric coherence and GP PSF interpolation models (`gp.py`–`gp9.py`, `predict_gp8.py`, `score_gp.py`, `score_gp9.py`, `coh.py`, `ana_coh.py`, `ana_cross.py`, `dcr.py`, `depth.py`, `twin.py`, `twin_v4s.py`, `vs_river.py`, `export_preds.py`). |
| `psf_ideal_sims/` | `/project/6001537/cmurray/psf_ideal_sims/` | `psf` (true PSF) | Physical PSF simulation: Kolmogorov/von Kármán phase screens, MegaCam optics, chromatic SEDs, 140 twinned exposures (`sim.py`, `inputs.py`, `spectra.py`, `optfit.py`, `piff_fit.py`, `psfex_fit.py`, `score.py`, `gal_mcal.py`, `mcal_psferr.py`, `cramer_rao.py`). |
| `metadetect_unions/` | `/scratch/cmurray/mdet/wt/research/metadetect/` | `narcissus.measure` | UNIONS r-band metadetection runs on 317 deg² (`run_tile.py`, `cellcoadd.py`, `build_cat.py`, `compare.py`, `trails.py`, `alpha_epsf.py`, `sim.py`, `sim_epoch.py`, `sim_m.py`, `shims/`, `jobs/`). |
| `des_y6_image_patch/` | `/project/6001537/cmurray/des_y6_redo/image_patch/` | `narcissus.measure` | DES Y6 Community Pipeline + Piff + pizza-cutter + metadetect image-patch pipeline (`fetch_tile_cp.py`, `prep_tile_cp.py`, `run_piff_tile.py`, `run_pizza_cutter.py`, `config/*.yaml`, `*.sbatch`, `verify/`). |
| `tractor_shape_sims/` | `calumhrmurray/tractor-shape-sims` (`e395f1e`) | `narcissus.measure` | Tractor photometry/shape simulation package (`tsims/`: `experiment.py`, `fit.py`, `prodkernel.py`, `realgal.py`, `render.py`, `truth.py`) plus analysis and Slurm scripts (`run.py`, `run_prod.py`, `run_real.py`, `analyse*.py`, `boundary*.py`, `purity*.py`, `rex*.py`, `shear*.py`). |

## Larger data and metadata tables (on Nibi)

Binary/CSV tables that do not belong in git are mirrored with group-readable (`def-mjhudson`, `g+rX`) permissions at:

```
/project/6001537/cmurray/shared_narcissus_data/
├── megacam_fp_psf/
│   ├── meta/          # cadc_headers.csv (4.9M), cadc_meta.csv (1.1M), mkwc.npz (2.7M)
│   └── out/           # fp6.npz, exp_state.npz, optfit.npz, optcoef.npz, modecoef.npz, hdr.npz, scoregp.npz, size_budget.json, ...
├── psf_atmosphere/
│   └── out/           # expmeta.npz, ana_coh.npz, ana_cross.npz, dcr.npz, depth.npz
└── psf_ideal_sims/
    └── out/           # cramer_rao.npz, optcells.npy, optfit.npz, optfit_v3.npz, optfit_v4.npz
```

Note: `calumhrmurray/tractor-shape-sims` remains a private GitHub repository; all of its tracked source code at `HEAD` (`e395f1e`) is included here in `tractor_shape_sims/`.
