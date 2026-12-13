# Born approximation against ray tracing

The Born sum in [`lensing`](../tools/lensing.md) adds up matter shells along straight lines of sight.
Fed the matter shells of the Takahashi et al. (2017) full-sky simulation, it reproduces the simulation's ray-traced convergence power to better than $10^{-3}$ at every multipole up to $\ell = 6000$ and every source redshift from 0.2 to 2, a shift worth __DCHI2_TOMO__ in the $\chi^2$ of a Euclid-like ten-bin cosmic-shear data vector.
Its errors show up in higher-order statistics instead: on 2-arcmin maps of sources at $z \geq 1.5$, the Born skewness is high by __SKEW__ Stage-IV standard deviations.
The ray tracer that now sits in [`raytrace`](../tools/raytrace.md) removes them, and, along the way, these comparisons show that the published Takahashi maps include lens-lens coupling but not the Born correction.

## The simulation and what is compared

- **Simulation.** Takahashi et al. (2017) realisation r000 at `nside` 4096 (0.86 arcmin pixels): the published projected overdensity $\Sigma/\bar\Sigma - 1$ of 42 shells, each 150 $h^{-1}$Mpc thick, out to $z = 7.1$, and the published convergence, shear and rotation from multi-plane ray tracing through the same shells (GRayTrix) for source planes at the shell boundaries. WMAP9 cosmology: $\Omega_m = 0.279$, $h = 0.7$, $\sigma_8 = 0.82$, $n_s = 0.97$.
- **Born, plane centres.** `lensing.born_weights(..., quadrature=False)`: each shell's matter at its central distance, as the ray tracing places it. This isolates the Born approximation.
- **Born, 16-node cells.** The `lensing` default, which integrates the lensing kernel across each shell. It differs from the thin-plane reference by the shell-thickness effect Takahashi et al. (2017, Appendix B) correct for, which is not a Born error.
- **Ray traced.** `raytrace.raytrace` through the same 25 shells, `lmax = 8192`.
- **Lens-lens only.** `raytrace.raytrace(..., deflect_rays=False)`: the distortion matrix is propagated through the planes, but every plane is evaluated along the undeflected direction.
- **Stage-IV errors.** One tomographic bin of a Euclid-like survey: $f_{\rm sky} = 0.36$, $n_{\rm eff} = 3$ arcmin$^{-2}$, $\sigma_e = 0.26$ per component. Power-spectrum shifts are quoted as $\Delta\chi^2$ over 24 logarithmic bands with Gaussian errors; one-point statistics use the scatter between 192 equal-area sky patches, scaled to $f_{\rm sky}$.

__BODY__
