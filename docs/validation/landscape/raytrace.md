# Full-sky lensing codes, head to head

Every code below gets the same input: the first 16 matter shells (150 $h^{-1}$Mpc each, to 2400 $h^{-1}$Mpc) of Takahashi et al. (2017) realisation r000, averaged to `nside` 2048, lensing one source plane at $z = 1.033$.
Each runs in a fresh process on one Narval node with 32 threads; times are steady state after compilation (`jax.jit`) where a code compiles.
Accuracy is the convergence power against the published ray-traced map of the same realisation and against `narcissus` ray tracing, band-averaged.

| Code | What it computes | Wall time | Peak memory | $C_\ell / C_\ell^{\rm narcissus\ RT}$, $\ell \in [100, 1000)$ / $[2000, 3000)$ | Gradients |
|---|---|---:|---:|---|---|
| `narcissus` `raytrace` | multi-plane ray tracing, exact off-grid fields | 63.9 s | 25.6 GB | (reference) | yes, through ray positions |
| Dorian (`dorian-raytrace-mpi` 0.2.1), `nufft` | multi-plane ray tracing, exact off-grid fields | 280.9 s | 23.3 GB | 0.9999 / 1.0000; residual power $3 \times 10^{-4}$ / $5 \times 10^{-3}$ | no |
| Dorian, `bilinear` | same, bilinear interpolation of HEALPix maps | 566.1 s | 26.4 GB | 0.986 / 0.797 | no |
| `narcissus` `born_weights`, plane centres | Born sum | 0.081 s | 9.2 GB | 0.9999 / 1.0000 | yes |
| `narcissus` `born_weights`, 16-node cells (default) | Born sum, kernel integrated over each shell | 0.084 s | 9.2 GB | 0.9970 / 0.9971 | yes |
| jax-fli (git HEAD, Dec 2026), `midpoint` | Born sum | 0.072 s | 9.2 GB | 0.9999 / 1.0000 | yes |
| jax-fli, `gauss_legendre` | Born sum, 16-node cells | 0.077 s | 9.2 GB | 0.9970 / 0.9971 | yes |
| UFalcon 2.0.0 | Born sum, exact shell integral | 1.83 s | 3.9 GB | 0.9970 / 0.9971 | no |
| BornRaytrace (git HEAD) | Born sum, plane centres | 1.89 s | 9.5 GB | 0.9999 / 1.0000 | no |
| GLASS 2026.5 `MultiPlaneConvergence` | Born recurrence, plane centres | 4.40 s | 5.0 GB | 0.9997 / 0.9999 | no |

Peak memory includes the 3.2 GB of input shells (6.4 GB transiently for JAX codes, which copy them into device arrays).
The published Takahashi shells are stored in the image frame (the density each observed ray met; [validation](../raytrace.md)), so full ray tracing through them, by `narcissus` or Dorian, applies the remapping twice. That does not affect this comparison, which feeds every code the same input; for absolute Born-versus-ray-tracing numbers see the true-frame tests on the validation page.

**Gradients** (`scripts/bench_raytrace.py --code narcissus_rt_grad`): the gradient of $\sum \kappa^2$ with respect to every shell pixel through the ray tracer takes 20.3 s and 12.9 GB at `nside` 512 and 69.4 s and 40.8 GB at `nside` 1024 (forward: 5.0 s, 3.6 GB and 14.7 s, 7.0 GB); through the Born sum it takes 0.32 s and 0.78 s.

![Wall time of each code and its convergence power relative to narcissus ray tracing](../../figures/raytrace_landscape.png)

*Left: wall time for the same problem. Right: convergence power of every other code over `narcissus` ray tracing in three multipole bands (bottom: the same, magnified; points are offset sideways so codes that agree stay visible). Born codes fall into two families (plane-centre weights at 1, cell-integrated weights 0.3% low on these thick shells); Dorian's exact mode agrees with `narcissus`, its bilinear mode loses 20% of the power by $\ell = 2500$.*

## Wins and losses

- **Ray tracing: 4.4× faster than Dorian's exact mode, 10% more memory.** Both evaluate the plane fields exactly with `ducc0.sht.synthesis_general`. `narcissus` analyses each plane with three transforms (pixel weights, one iteration) where Dorian uses healpy's three-iteration `map2alm` (seven), and it runs the per-ray algebra in one compiled step where Dorian loops in NumPy. Net of the input shells each code holds, `narcissus` peaks at about 380 bytes per ray and Dorian at about 270. The extra goes to the ray state, 136 bytes against Dorian's 96: two planes of unit 3-vectors plus a transported frame vector, against two $(\theta, \phi)$ pairs. It also goes to the compiled step holding the next plane's position and distortion matrix (56 bytes) while the previous ones are still read. Fusing the tidal-matrix algebra, recording outputs in `float32` and updating the ray state in place (donated buffers, ordered so outputs overwrite their own inputs) brought the peak from 30.3 to 25.6 GB; the rest is the price of pole-free geometry and is not closed.
- **Ray tracing: correct where Dorian is not.** Dorian scales east-west deflections by $\sin\theta$ and scrambles rays that cross $\phi = 0$; `narcissus` agrees with Dorian to 0.66% rms of $\sigma_\kappa$ at the equator and is isotropic, Dorian is not. jax-fli's ray tracing calls Dorian, so it inherits both.
- **Ray tracing: differentiable.** No other full-sky ray tracer gives gradients.
- **Born sums: tied with jax-fli.** Both compile to one weighted sum over shells (0.08 s here); UFalcon, BornRaytrace and GLASS take 1.8–4.4 s in NumPy. UFalcon's in-place accumulation has the smallest footprint (3.9 GB against 9.2 GB), set by the input copy into JAX.
- **Born weights agree across codes.** Plane-centre weights (`narcissus`, jax-fli `midpoint`, BornRaytrace) agree to the printed precision; cell-integrated weights (`narcissus` default, jax-fli `gauss_legendre`, UFalcon's exact integral) agree to the printed precision; GLASS's recurrence sits $3 \times 10^{-4}$ below the plane-centre family, which we attribute (not verified) to its distance and window quadrature on the CAMB background.
- **Not run.** `lenstools` 1.2: its source distribution failed at the build-requirements step under Python 3.12 and, being a flat-sky ray tracer, it cannot take full-sky shells, so it was not pursued. Strong-lensing simulators (deepLenstronomy and similar) do not address this problem.

## Reproduce

```bash
sbatch --account=<account> --cpus-per-task=32 --mem=120G --time=03:00:00 \
       --export=ALL,PKGS=<dir with pkgs/, pkgs_dorian_mpi/, pkgs_jaxfli/> slurm/run.sh bash scripts/bench_raytrace.sh
```

The competitor packages are installed with `pip install --no-deps --target` (Dorian 0.2.1 alone in `pkgs_dorian_mpi/`; jax-fli with JaxPM and jax-cosmo from the git branches its `pyproject.toml` pins). Rows are in `results/landscape/raytrace.json`.
