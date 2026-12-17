# Benchmarks and references

`narcissus` is measured against the established code for each job it does.
This page covers the core lightcone, where the reference is [GLASS](https://github.com/glass-dev/glass), and lists the comparison that each other component's page reports.

## The lightcone against GLASS

The task is one lensing realisation: draw correlated lognormal matter shells, sum them into a Born convergence, and convert that to shear.

**Agreement.**
Given the same Gaussian harmonic coefficients, the two codes produce the same matter shells to $10^{-13}$ relative RMS and the same convergence and shear to $6 \times 10^{-12}$, at `nside` 256 and 1024.
Over independent ensembles, their convergence and shear power spectra agree to 0.07%, within sample variance.

**Speed and memory.**
From a random seed to a full-sky HEALPix shear map in double precision, `narcissus` is 6.6 to 8.0 times faster than GLASS in about the same memory.
When the output is the shear harmonic coefficients in single precision, which is what [painting shear at galaxy positions](tools/catalog.md) needs, and the shells are streamed one at a time, it is 11 to 14 times faster in 26% to 46% of GLASS's memory.

| `nside` | GLASS | `narcissus`, shear map, `float64` | `narcissus`, streamed shear $a_{\ell m}$, `float32` |
|---:|---:|---:|---:|
| 1024 | 2.35 s, 1.34 GiB | 0.297 s, 1.36 GiB | 0.206 s, 0.61 GiB |
| 2048 | 10.46 s, 4.85 GiB | 1.311 s, 4.34 GiB | 0.773 s, 1.47 GiB |
| 4096 | 50.71 s, 18.77 GiB | 7.70 s, 16.29 GiB | 4.17 s, 4.93 GiB |

![Wall time per realisation against nside for GLASS and two narcissus modes](figures/benchmark_time.png)

*Wall time per realisation; the labels give the speed-up over GLASS.*

![Peak memory per realisation against nside for GLASS and two narcissus modes](figures/benchmark_memory.png)

*Peak memory per realisation; the labels give the fraction of GLASS's.*

**Conditions.**
Five correlated shells on $z \in [0, 1.5]$ with `lmax = 2 nside`, the input spectra solved beforehand.
One 32-core AMD EPYC 7532 node per resolution, with every code in the same job; `glass 2026.5`, `healpy 1.19.0`, `jax 0.12.1`, `ducc0 0.42.0`.
Times are seconds per realisation after one compilation, including drawing the random numbers; memory is the peak resident set of a fresh process.
GLASS runs its default configuration.
The numbers come from `scripts/bench_speed.sh` and `scripts/validate_glass.py`, and the figures from `scripts/plot_benchmarks.py`.

**Where the gain comes from, and where there is none.**
`narcissus` synthesises the shells on a Gauss-Legendre grid, where the transform to shear is exact in one pass, and runs the stages between transforms multi-threaded.
The first realisation also pays for compilation: 0.8 s, 1.8 s and 8.2 s at `nside` 1024, 2048 and 4096.
In double precision with every shell held in memory there is no memory saving over GLASS; the saving comes from single precision and streaming.
A reverse-mode gradient with respect to every latent variable takes about twice a forward pass (0.50 s, 2.6 s and 15.0 s), which GLASS does not offer.

## Other components

Each component's page reports what it was checked against.
The main comparisons:

| Component | Reference | Result |
|---|---|---|
| [Angular power spectra](tools/spectra.md) | LSST DESC N5K non-Limber challenge | $\Delta\chi^2 = 0.54$ (target: below 1) in 43 ms per data vector on one CPU core |
| [Particle-mesh lightcones](tools/nbody.md) | `jax-fli`, `pmwd`, DISCO-DJ | A full-sky lightcone from $512^3$ particles in 24 s on one A100 GPU; 22 times faster than `jax-fli` where both run |
| [Ray tracing](tools/raytrace.md) | Dorian | Matches Dorian's exact mode to $10^{-4}$ in power at 4.4 times its speed |
| [Clustered galaxies](tools/clustering.md) | GLASS, FLASK, CoLoRe | $10^8$ galaxies at `nside` 4096 in 13.7 s on 32 CPU threads, against 81.1 s for GLASS |
| [Intrinsic alignments](tools/alignments.md) | CCL with FAST-PT | Alignment spectra within 0.8% (NLA) and 1.7% (DES Y3-like TATT) |
| [Survey-property maps](tools/skymaps.md) | `decasu` | Identical maps from 990 CCDs at `nside` 32768, in 19 s on one core against 1,970 s on eight |
| [Clustering systematics](tools/selection.md) | NaMaster, CARDiAC | Expected spectra within $2 \times 10^{-5}$ of NaMaster's mode coupling |
| [Transfer-function emulator](tools/transfer.md) | DES Y6 Balrog, `edelweiss` | Reproduces the metadetect shear response: 0.8435 against $0.8431 \pm 0.0008$ |
| [3×2pt analysis, end to end](studies/closure.md) | 64 UNIONS-scale mocks | All seven parameters recovered within $0.13\sigma$ |

## Acknowledgements

`narcissus` would not be possible without the hard work of the many scientists and developers who wrote the packages it builds on, is benchmarked against, and takes inspiration from:
[JAX](https://github.com/jax-ml/jax), [ducc](https://github.com/mreineck/ducc), [JAXbind](https://github.com/NIFTy-PPL/JAXbind), [SHTns](https://bitbucket.org/nschaeff/shtns), [healpy](https://github.com/healpy/healpy), [s2fft](https://github.com/astro-informatics/s2fft), [jax-healpy](https://github.com/CMBSciPol/jax-healpy), [torch-harmonics](https://github.com/NVIDIA/torch-harmonics), [GLASS](https://github.com/glass-dev/glass), [FLASK](https://github.com/hsxavier/flask), [CoLoRe](https://github.com/damonge/CoLoRe), [CAMB](https://github.com/cmbant/CAMB), [CCL](https://github.com/LSSTDESC/CCL), [jax-cosmo](https://github.com/DifferentiableUniverseInitiative/jax_cosmo), [LimberJack.jl](https://github.com/JaimeRZP/LimberJack.jl), [N5K](https://github.com/LSSTDESC/N5K), [FAST-PT](https://github.com/jablazek/FAST-PT), [cosmopower-jax](https://github.com/dpiras/cosmopower-jax), [NaMaster](https://github.com/LSSTDESC/NaMaster), [JaxPM](https://github.com/DifferentiableUniverseInitiative/JaxPM), [pmwd](https://github.com/eelregit/pmwd), [DISCO-DJ](https://github.com/cosmo-sims/DISCO-DJ), [jax-fli](https://github.com/DifferentiableUniverseInitiative/jax-fli), [FastPM](https://github.com/fastpm/fastpm), [BornRaytrace](https://github.com/NiallJeffrey/BornRaytrace), [lenspyx](https://github.com/carronj/lenspyx), [plancklens](https://github.com/carronj/plancklens), [pixell](https://github.com/simonsobs/pixell), [BCemu](https://github.com/sambit-giri/BCemu), [BaryonForge](https://github.com/DhayaaAnbajagane/BaryonForge), [decasu](https://github.com/erykoff/decasu), [HealSparse](https://github.com/LSSTDESC/healsparse), [dustmaps](https://github.com/gregreen/dustmaps), [photerr](https://github.com/jfcrenshaw/photerr), [regressis](https://github.com/echaussidon/regressis), [CARDiAC](https://github.com/abaleato/CARDiAC), [SkyPy](https://github.com/skypyproject/skypy), [diffsky](https://github.com/ArgonneCPAC/diffsky), [dsps](https://github.com/ArgonneCPAC/dsps), [pop-cosmos](https://github.com/Cosmo-Pop/pop-cosmos), [pzflow](https://github.com/jfcrenshaw/pzflow), [XGBoost](https://github.com/dmlc/xgboost), [GalSim](https://github.com/GalSim-developers/GalSim), [JAX-GalSim](https://github.com/GalSim-developers/JAX-GalSim), [Piff](https://github.com/rmjarvis/Piff), [PSFEx](https://github.com/astromatic/psfex), [SExtractor](https://github.com/astromatic/sextractor), [SWarp](https://github.com/astromatic/swarp), [ShapePipe](https://github.com/CosmoStat/shapepipe), [metadetect](https://github.com/esheldon/metadetect), [The Tractor](https://github.com/dstndstn/tractor), [TreeCorr](https://github.com/rmjarvis/TreeCorr), [yet_another_wizz](https://github.com/jlvdb/yet_another_wizz), [FOLPS-nu](https://github.com/henoriega/FOLPS-nu), [pypower](https://github.com/cosmodesi/pypower), [Corrfunc](https://github.com/manodeep/Corrfunc), [Equinox](https://github.com/patrick-kidger/equinox), [FlowJAX](https://github.com/danielward27/flowjax), [NumPyro](https://github.com/pyro-ppl/numpyro), Dorian, UFalcon, pylevin, GalSBI and `sompz`.
