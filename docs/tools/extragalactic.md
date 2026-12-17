# `extragalactic`: CIB, radio sources, and tSZ at millimeter wavelengths

`extragalactic` paints the extragalactic millimeter-wave foregrounds of a halo catalog at a chosen observed frequency, as temperature maps you can add to a lensed CMB:

- the cosmic infrared background (CIB) of the Shang et al. (2012) halo model, with the parameters of the Websky simulation (Stein et al. 2020): a central infrared galaxy in every halo, a Poisson number of satellites with subhalo masses from the Jiang & van den Bosch (2014) subhalo mass function and radii from an NFW profile, luminosities log-normal in mass, and a modified-blackbody spectrum;
- the radio galaxies of Sehgal et al. (2010): Poisson numbers of FR-I and FR-II sources in halos above $10^{13}\,M_\odot$, a broken power-law luminosity function at 151 MHz, and core-plus-lobe spectra;
- the thermal Sunyaev-Zel'dovich (tSZ) temperature of a Compton-$y$ map, such as [`baryonify.paint_shell`](baryonify.md) paints, through the nonrelativistic spectral function.

We reimplemented in JAX the CIB and radio models of XGPaint.jl (Zack Li et al.), the Julia code that made Websky's maps.
`cib_sources` and `radio_sources` make the discrete draws (satellite counts, positions, and source counts) once, on the host.
`cib_flux` and `radio_flux` are JAX functions of the model parameters and of the drawn latents, so the painted maps are differentiable in every continuous parameter, including the radio luminosity function, whose draws `radio_sources` keeps as uniform latents.

## Usage

```python
from narcissus.fields import extragalactic as eg

src = eg.cib_sources(key, cosmo, theta, phi, z, M)                  # host, once per catalog
pix = eg.point_pixels(nside, src.theta, src.phi)
I = eg.paint_points(nside, pix, eg.cib_flux(eg.CIB_PARAMS, src, 150.0))   # Jy/sr, differentiable
T_cib = eg.intensity_to_temperature(I, 150.0)                       # K

rad = eg.radio_sources(key, cosmo, theta, phi, z, M)
T_rad = eg.intensity_to_temperature(
    eg.paint_points(nside, eg.point_pixels(nside, rad.theta, rad.phi), eg.radio_flux(eg.RADIO_PARAMS, rad, 150.0)), 150.0)

T_tsz = eg.y_to_temperature(y_map, 150.0)                           # y from baryonify.paint_shell
```

Units are comoving Mpc, $M_\odot$ without $h$, GHz, Jy, Jy/sr, and K.
Halo masses are $M_{200m}$, as the model was calibrated on.
Pass the sum of the three maps as `foreground` to [`cmb.observe_cmb_maps`](cmb.md), after masking sources brighter than your flux cut.

## Validation

We ran XGPaint.jl 0.4.0 on a 1-in-400 subsample of the Websky halo catalog (2.16 million halos) at `nside` 1024, and compared with `extragalactic` on the same halos.

- Fed XGPaint's own draws, the CIB fluxes and maps at 143, 150, and 545 GHz agree to $2.5\times10^{-7}$, and the radio maps to $4\times10^{-8}$; no pixel index differs.
  The residual is XGPaint's older values of the Planck and Boltzmann constants.
- With independent draws, the satellite counts agree with each other and with the expectation (9.825, 9.822, and 9.820 million), as do the subhalo-mass and radius quantiles (to better than 0.5%).
  The mean CIB intensity agrees to $2\times10^{-4}$ at 143 GHz and $8\times10^{-4}$ at 545 GHz.
- Over 8 independent draws, the bandpowers for $100 \le \ell \le 1500$ relative to XGPaint's single draw are $0.986 \pm 0.007$ (CIB, 143 GHz), $0.963 \pm 0.016$ (CIB, 545 GHz), and $0.94 \pm 0.025$ (radio below 5 mJy, 150 GHz).
  XGPaint's one draw scatters as much as ours, so these ratios are consistent with 1.
- Reverse-mode gradients of a weighted sum of the 150 GHz temperature maps with respect to 6 CIB and 7 radio parameters match central finite differences to $4\times10^{-8}$.
- Drawing the CIB sources takes 9.8 s on 2 threads against XGPaint's 8.6 s; the peak memory of the comparison is 3.9 GB.

WEBSKY_PLACEHOLDER

We computed these numbers with `scripts/validate_extragalactic.py` (sections `xgpaint`, `grad`, `websky`, `tsz`, `websky_cl`, and `plot`) and `scripts/xgpaint_reference.jl` for the XGPaint side.

![Spectra against XGPaint.jl on the same halos, radio source counts, and full-sky spectra against Websky](../figures/extragalactic_validation.png)

## Limitations

- `paint_points` puts each source at the center of its pixel, as XGPaint and Websky do, so maps carry the pixel window and no sub-pixel positions.
- Sources are point-like; `extragalactic` has no extended CIB or radio profiles.
- The CIB model is Websky's fit to Planck 2013 spectra; we haven't refit it to newer CIB measurements.
- Halos from [`sample_halo_galaxies`](clustering.md) trace the matter only linearly and have no one-halo correlation with the lensing field; use an N-body halo lightcone for that.
- We validated at `nside` 1024 against XGPaint and at `nside` 2048 against Websky, on CPU; the Websky maps exist at `nside` 4096 and 8192.
