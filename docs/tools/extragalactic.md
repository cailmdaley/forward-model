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
- With independent draws, the satellite counts (9.825 against 9.822 million, 9.820 expected), the subhalo-mass and radius quantiles (to 0.5%), and the mean CIB intensities (to 0.1%) agree.
- The mean bandpower for $100 \le \ell \le 1500$ of 8 narcissus draws over that of 4 XGPaint draws is $1.000 \pm 0.006$ (CIB, 143 GHz), $1.000 \pm 0.016$ (CIB, 545 GHz), and $1.04 \pm 0.04$ (radio below 5 mJy, 150 GHz).
- Reverse-mode gradients of a weighted sum of the 150 GHz temperature maps with respect to 6 CIB and 7 radio parameters match central finite differences to $4\times10^{-8}$.
- Drawing the CIB sources takes 9.8 s on 2 threads against XGPaint's 8.6 s; the peak memory of the comparison is 3.9 GB.

We then painted the full Websky catalog (863 million halos, 3.93 billion satellites, 357 million radio sources) at `nside` 2048, in 3.4 hours on 2 threads and under 4 GB, and compared with the public Websky v0.4 maps.

- The CIB normalization `L0` is XGPaint's luminosity unit divided by 47.3, which we fit to the Websky mean intensities; the means then agree to 1.8%, 0.1%, and 1.6% at 143, 353, and 545 GHz.
  Bandpower ratios fall with frequency and multipole, from 1.02 ($100 \le \ell < 500$) to 0.96 ($3000 \le \ell < 6000$) at 143 GHz and from 0.95 to 0.88 at 545 GHz.
  Since narcissus and XGPaint agree on the same halos, this residual lies between XGPaint's model and the Websky v0.4 maps, not in the port.
- The radio mean intensity at 143 GHz agrees to 0.6%.
  A handful of Jy sources set the full spectrum, which is 3.9 times Websky's realization; with pixels above 100 mJy zeroed in both maps the ratio is 0.90, and below 5 mJy it's $1.00 \pm 0.01$ at every multipole.
- The tSZ map from `baryonify.paint_shell` with `S19_PARAMS` on halos above $M_{200m} = 1.3\times10^{13}\,M_\odot$ (`nside` 1024) has 0.20 to 0.30 of Websky's $C_\ell$.
  The gas model accounts for all of it: the painted map matches its own analytic one-halo spectrum to 5% for $\ell \le 1000$; Websky matches the one-halo spectrum of its Battaglia et al. (2012) pressure to 13% there; and the S19 one-halo power is 0.24 to 0.13 of the B12 power for the same halos (`scripts/battaglia_websky.py`).

We computed these numbers with `scripts/validate_extragalactic.py` (sections `xgpaint`, `xgpaint_seeds`, `grad`, `websky`, `tsz`, `websky_cl`, and `plot`) and `scripts/xgpaint_reference.jl` for the XGPaint side.

![Spectra against XGPaint.jl on the same halos, radio source counts, and full-sky spectra against Websky](../figures/extragalactic_validation.png)

*Left: narcissus against XGPaint on 1/400 of the Websky halos. Middle: 150 GHz radio source counts. Right: full-sky spectra over Websky's; the tSZ ratio reflects the S19 gas against Websky's B12 pressure.*

## Limitations

- `paint_points` puts each source at the center of its pixel, as XGPaint and Websky do, so maps carry the pixel window and no sub-pixel positions.
- Sources are point-like; `extragalactic` has no extended CIB or radio profiles.
- The CIB model is Websky's fit to Planck 2013 spectra, with `L0` fit to the Websky maps; we haven't refit it to newer CIB measurements.
- Painting is exact but drawing is on the host: the full Websky catalog takes 3.4 hours on 2 CPU threads, about 2.7e5 CIB sources per second.
- Halos from [`sample_halo_galaxies`](clustering.md) trace the matter only linearly and have no one-halo correlation with the lensing field; use an N-body halo lightcone for that.
- We validated at `nside` 1024 against XGPaint and at `nside` 2048 against Websky, on CPU; the Websky maps exist at `nside` 4096 and 8192.
