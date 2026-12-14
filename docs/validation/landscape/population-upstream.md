# Upstream issues found in population codes

Issues observed while benchmarking external galaxy-population codes on the common UNIONS DR6 problem ($r < 24.5$, $0 < z < 6$, five UNIONS bands: CFHT MegaCam $u, r$, HSC $g, z$, Pan-STARRS $i$). Recorded for reference only; nothing has been filed upstream.

## GalSBI (`galsbi 0.3.0`)

- **Superlinear wall time with sky area.** Running the Fischbacher et al. (2024) intrinsic model on 1 CPU thread took 17.9 s for 1.02 deg² (87,612 galaxies, 4.9k gal/s), 70 s for 3 deg² (3.7k gal/s), and 430 s for 10.07 deg² (865,849 galaxies, 2.0k gal/s) — a 24× wall-time increase for a 10× area increase. The code is single-threaded and writes per-band `.cat` files on each call, with throughput degrading by 2.4× between 1 and 10 deg².
- **Bright-end absolute-magnitude warning.** Default `lum_fct_m_max = -4` emits a warning that galaxies fainter than $M = -2$ are truncated (affecting $z < 0.01$, negligible for survey volumes).

## SkyPy (`skypy 0.5.5`)

- **Undefined $u$-band flux above $z = 4$.** The `kcorrect` v4 galaxy templates shipped for `speclite` convolution have no wavelength coverage below 91 Å, so redshifting past $z = 4$ into CFHT MegaCam $u$ ($\sim 3200$–$4000$ Å observed) produces infinite magnitudes unless the user manually zero-pads the templates below 91 Å.
- **Unbounded high-redshift extrapolation of Herbel+17 luminosity functions.** Applying the default linear $M^*(z)$ and exponential $\phi^*(z)$ Herbel et al. (2017) relations out to $z = 6$ produces a median redshift of $z = 2.16$ with 29% of $r < 24.5$ galaxies at $z > 4$ (compared to $z_{\rm med} = 0.75$ in GalSBI, $1.0$ in Diffsky, and $0.97$ in pop-cosmos) and over-predicts $22 < r < 24$ number counts by 2.54× against UNIONS DR6.

## Diffsky + DSPS (`diffsky 0.4.0`, `dsps 0.4.8`)

- **JIT recompilation on every new halo count.** `mc_lc_data_phot` / `mc_lc_phot` compiles JAX kernels specialized to the exact drawn halo count rather than padding to fixed block sizes. Changing the area from 1 deg² to 10 deg² triggers 1,433 s (24 min) of XLA compilation even with a persistent compilation cache, compared to 114 s at 1 deg².
- **Low-redshift halo-mass truncation.** In the $0.01 < z < 0.3$ slice, `log10(M_p / M_sun) >= 9.5` leaves a margin of only $2.6 \times 10^{-5}$ dex between the floor and the least-massive $r < 24.5$ galaxy, so dwarf galaxies at $z < 0.3$ are truncated by the halo-mass floor.
- **Impractical CPU execution.** On 4 CPU cores, a 0.01 deg² lightcone exceeded a 2-hour wall-time limit (6–140 halos/s on CPU versus $\sim 3.5 \times 10^4$ halos/s on an A100 GPU).

## pop-cosmos (`Thorp+25`, `catalogueModelT25.pt`)

- **No absolute number density and fixed COSMOS filter set.** The trained diffusion model is a normalised density over SPS parameters with no sky-area normalisation (generating 7,814 $r < 24.5$ galaxies per $10^5$ draws) and evaluates photometry only through its trained COSMOS Photulator emulators (MegaCam $u$ plus HSC $g, r, i, z$), so arbitrary survey bandpasses cannot be evaluated without retraining the emulator.
