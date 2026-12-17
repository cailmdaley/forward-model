# `halo_alignments`: central and satellite alignments from haloes

Inside a halo, galaxies align in ways a tidal model of the smooth matter (NLA, TATT in [`alignments`](alignments.md)) does not describe: a central follows the shape of its halo and satellites point at the halo's centre.
`halo_alignments` is a JAX port of the halo-based model of Gatti (2026, arXiv:2609.37254; `mgatti29/LSS_forward_model`, `halo_ia.py`, MIT).
Each galaxy carries a unit spin-2 template $u$ and gets

$$\gamma^I = A\left(\frac{1+z}{1+z_p}\right)^{\eta}(1 + b\,\delta)\,u,\qquad z_p = 0.67,$$

with separate $(A, \eta, b)$ for centrals ($u_c$ = projected halo ellipticity) and satellites ($u_s$ = radial orientation towards the host).
Gatti's four-parameter model fixes $\eta = b = 0$ and populates haloes by abundance matching, controlled by the central completeness $f_c$ and the satellite fraction $f_{\rm sat}$.
Positive amplitudes are radial alignment, the sign of NLA with $A_{\rm IA} > 0$, and shears are in the convention of [`lensing`](lensing.md), which is Gatti's.

narcissus haloes have no shapes, so `tidal_central_unit` supplies a **substitute central template**: the halo's major axis is drawn around the stretching axis of the local tidal field, $u_c = e\,\hat t\,e^{i\Psi}$ with $\hat t = -\gamma[\delta]/|\gamma[\delta]|$ and $\Psi$ wrapped Cauchy of mean resultant length $\rho$, so $\langle u_c\mid\hat t\rangle = e\rho\,\hat t$. It is not part of Gatti's model and has not been tested against simulated halo shapes.

## Usage

```python
from narcissus.galaxies import halo_alignments as ha

# a halo catalogue with shape tensors (Gatti's setting)
e1, e2 = ha.project_inertia_tensor(ra, dec, inertia)
p_cen, n_sat, log10_m_min, hosted = ha.occupation(log10_mass, n_sources, f_sat=0.6, f_c=0.7)
src = ha.draw_halo_sources(key, ra, dec, z, chi, e1, e2, p_cen, n_sat, r200, c200)
g1, g2 = ha.halo_intrinsic_shear(src.z, src.central, src.unit_e1, src.unit_e2, a_c=1.71, a_s=0.025, eta_c=-1.0)

# a clustering.sample_halo_galaxies catalogue: tidal centrals, radial satellites
uc = ha.tidal_central_unit(tid1, tid2, ellipticity=0.25, alignment=0.5, key=key)
us = ha.satellite_radial_unit(cat.ra, cat.dec, cat.host_ra, cat.host_dec)
u1, u2 = jnp.where(cat.central, uc[0], us[0]), jnp.where(cat.central, uc[1], us[1])
g1, g2 = ha.halo_intrinsic_shear(cat.z, cat.central, u1, u2, a_c=a_c, a_s=0.025)
```

`(tid1, tid2)` is each shell's $\gamma[\delta]$ at the galaxies: `alignments.intrinsic_shear_at` of `jax.vmap(lensing.kappa_alm_to_shear_alm)(delta_alm)`.
The shear goes to `catalog.paint_sources(..., intrinsic_shear=(g1, g2))`.
`occupation` is differentiable through its threshold (implicit function), `projected_nfw_radius` and `place_satellites` in all continuous inputs, and the shear in the amplitudes and templates; the draws themselves are discrete.

## Validation

Against Gatti's `halo_ia.py` on identical inputs (200 000 synthetic haloes, $10^{12}$–$10^{15}\,M_\odot$, random triaxial shapes):

- Projected halo ellipticities agree to $4.6\times10^{-16}$; occupation probabilities, mean satellite counts and thresholds to $10^{-15}$, with virtual haloes below the mass cut and in the capped regime (hosted fractions 0.169 and 0.467 in both codes).
- The projected-NFW radius is exact here (its CDF matches $u$ to $3\times10^{-13}$); Gatti's default table is off by up to $5.7\times10^{-6}\,R_{200}$.
- Given the same hosts, counts and deviates, satellite positions agree to $4\times10^{-10}$ arcsec and templates to $8\times10^{-10}$; IA marks to $6\times10^{-8}$ (Gatti stores float32).
- Full random draws of one shell agree: 83 914 and 36 031 centrals and satellites against Gatti's 84 065 and 35 912 (84 000 and 36 000 expected), KS $p$ = 0.31 on $R/R_{200}$ and 0.99 on the satellite position angle relative to the halo axis.
- Lensing shear is tangential around a mass where the radial template has the opposite sign, so $A_s > 0$ is radial alignment; gradients match finite differences to $10^{-5}$ or better (`tests/test_halo_alignments.py`).
- One shell of $10^6$ haloes (projection, occupation, draw, marks) takes 0.9–1.1 s against Gatti's 1.4–1.5 s with 2 threads on a loaded 8-core machine, after a 10 s first call that compiles; peak memory 1.1 GB against 0.65 GB.

Numbers from `scripts/validate_halo_alignments.py` and `scripts/bench_halo_alignments.py`.
The effect on peaks and the convergence PDF, against NLA and TATT, is in [Intrinsic alignments beyond two points](../studies/ia-higher-order.md).

![Projected-NFW radius error of Gatti's tables, and satellite radii and position angles from both codes](../figures/halo_alignments_validation.png)

*Left: Gatti's tabulated NFW inverse against the exact one. Middle and right: satellite offsets and position angles relative to the host's major axis from the two codes' independent draws.*

## Limits

- The tidal central template is uncalibrated: $e$ and $\rho$ need a halo catalogue with shape tensors (Gatti's TNG300 fit, or Flagship) on the same lightcone; only $A_c e\rho$ sets the central GI.
- A new halo count recompiles `occupation` (about 0.2 s); satellite batches are padded to powers of two so `place_satellites` compiles once per size class.
- diffHOD-IA (`snehjp2/diffHOD-IA`, arXiv:2602.04977) is not a dependency: it is a single 1339-line script, its orientations are 3D Dimroth-Watson draws in a periodic box, and its straight-through relaxed draws are biased at finite temperature.
