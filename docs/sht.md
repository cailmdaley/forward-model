# Spherical Harmonic Transforms & Scale Cuts (`fwdmodel.sht`)

`fwdmodel.sht` wraps `ducc0` spherical harmonic transforms via `jaxbind` as pure, JIT- and autodiff-compatible JAX functions across full-sky HEALPix RING (`alm2map`, `map2alm`), arbitrary iso-latitude ring subsets (`alm2map_rings`, `healpix_ring_subset`), exact 1-pass Gauss–Legendre 2D grids (`alm2map_gl`, `map2alm_gl`), and off-grid `(ra, dec)` positions (`synthesis_points`). Full-sky, GL, ring-subset, and off-grid accuracy and scaling benchmarks live in [VALIDATION.md](../VALIDATION.md), [speed.md](speed.md), [scaling.md](scaling.md), and [paint.md](paint.md).

## Harmonic Cosine Taper (`sht.cosine_taper`)

`sht.cosine_taper(alm, l_min, l_cut, l_width, *, lmax=None)` applies the smooth raised-cosine harmonic scale cut (`jax-fli` Eq. 12) for ringing-free field-level likelihoods:

$$
W_\ell =
\begin{cases}
0 & \ell < \ell_{\min}\ \text{or}\ \ell \ge \ell_{\rm cut}, \\
1 & \ell_{\min} \le \ell \le \ell_{\rm cut} - \ell_{\rm width}, \\
\frac{1}{2}\!\left[1 + \cos\!\left(\pi \frac{\ell - (\ell_{\rm cut} - \ell_{\rm width})}{\ell_{\rm width}}\right)\right] & \ell_{\rm cut} - \ell_{\rm width} < \ell < \ell_{\rm cut}.
\end{cases}
$$

When `l_width == 0`, `cosine_taper` reduces to the hard top-hat $\ell_{\min} \le \ell \le \ell_{\rm cut}$. It preserves `alm.dtype` (`complex64`/`complex128`) and arbitrary leading batch dimensions.

### Validation (`tests/test_sht.py::test_cosine_taper_values_smoothness_and_gradients`)

Checked against the analytic raised-cosine expression, a hard-cutoff Gibbs-ringing control, and `float64` JVP/VJP/central-FD derivatives:

- **Analytic window parity:** matches the closed-form raised cosine to `< 1e-14` relative (`< 1e-15` abs), vanishes identically outside $[\ell_{\min}, \ell_{\rm cut})$, equals `1` on $[\ell_{\min}, \ell_{\rm cut} - \ell_{\rm width}]$, is strictly monotonic across the transition band, and satisfies the $C^1$ discrete second-difference bound $\pi^2 / (2 \ell_{\rm width}^2)$.
- **Gibbs-ringing suppression (`nside=64, lmax=128, l_min=2, l_cut=96, l_width=32` on a north-pole point spike):** cuts far-field ($\theta > 15^\circ$) ringing RMS by **7.52×** (`3.35e-4` vs `4.45e-5`), southern-hemisphere ($\theta > 90^\circ$) RMS by **7.67×** (`1.71e-4` vs `2.23e-5`), and peak sidelobe amplitude ($\theta > 15^\circ$) by **12.46×** (`2.27e-3` vs `1.83e-4`).
- **Differentiability (`float64`, `lmax=64`):**
  - With respect to `alm`: JVP vs VJP transpose relative error **`2.00e-16`**, central FD relative error **`4.39e-15`**.
  - With respect to `(l_cut, l_width)` (`l_width > 0`): JVP vs VJP transpose relative error **`4.18e-16`**, central FD (`step=5e-5`) relative error **`4.38e-11`**.

![Cosine taper window and Gibbs ringing suppression](plots/cosine_taper_validation.png)
