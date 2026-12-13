# Against the field

Each stage of the toolbox measured against the established codes that do the same job: accuracy against a common reference, wall time and peak memory on the same hardware and problem, and what each code can and cannot do.
Every page reports where `narcissus` loses beside where it wins, and the numbers behind it are in `results/landscape/`.

| Stage | Codes compared | Headline | Page |
|---|---|---|---|
| Matter shells from particles | JaxPM, `pmwd`, DISCO-DJ, `jax-fli`, FastPM, GLASS | `narcissus` paints a full-sky 20-shell lightcone to $z = 1.42$ at `nside` 2048 from $512^3$ particles in 24 s on one A100, 22 times faster than `jax-fli` where both run, and differentiates the largest box on one GPU; DISCO-DJ's integrator is more accurate at 10 steps and `pmwd`'s gradient is 1.5 times faster at $256^3$. | [Particle lightcones](landscape/beyond-lognormal.md) |
| Lognormal lightcones and harmonic transforms | GLASS, a `healpy` pipeline, FLASK, CoLoRe, `jax-fli`; `ducc0`, `healpy`, `jax-healpy`, SHTns, `s2fft`, `torch-harmonics`; `lenspyx`, `pixell` | From a random seed to a full-sky shear map, `narcissus` is 6.6 to 8.0 times faster than GLASS at `nside` 1024 to 4096 (11 to 14 times, in 26% to 46% of the memory, when stopping at shear harmonic coefficients and streaming the shells); SHTns ties or beats `ducc0` on Gauss-Legendre grids and is 2.1 times faster on an A100. | [Lightcone engines and transforms](landscape/engine.md) |
| Tomographic angular power spectra | CCL, jax-cosmo, LimberJack.jl, pylevin, the N5K challenge entries (FKEM, Levin, MATTER) | On the LSST DESC N5K non-Limber challenge, `narcissus` is the most accurate code ($\Delta\chi^2 = 0.54$, under the target of 1) and the fastest at every accuracy (43 ms per data vector on one core, 4.3 ms on a GPU slice); it uses more memory (1.1 to 1.7 GB) than CCL or the FKEM entry and takes 2 to 8 s to compile. | [Angular power spectra](landscape/spectra.md) |
