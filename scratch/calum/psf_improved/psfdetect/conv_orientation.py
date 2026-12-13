"""Check the .conv row convention: write an e2 > 0 kernel with write_conv (rows in increasing y), filter a point source
with SExtractor (CHECKIMAGE FILTERED) and measure the filtered point's shape. Same sign = rows read as increasing y.
  python conv_orientation.py WORKDIR SEXFILE PARAMFILE
"""
import sys, subprocess, numpy as np, galsim
from astropy.io import fits
from shapepipe.modules.psfex_interp_package import detect_kernel as dk

w, sex, par = sys.argv[1:4]
ker = galsim.Gaussian(fwhm=3.0).shear(g1=0.15, g2=0.3).drawImage(nx=9, ny=9, scale=1.0, method='sb').array
ker = ker.astype(float); ker[0, 0] += 0.02 * ker.sum()   # mark the first row/col for the record
dk.write_conv(f'{w}/orient.conv', ker / ker.sum())
rs = np.random.RandomState(1)
im = rs.normal(0, 1, (201, 201)).astype(np.float32); im[100, 100] += 5000
fits.PrimaryHDU(im).writeto(f'{w}/orient.fits', overwrite=True)
subprocess.run(['source-extractor', f'{w}/orient.fits', '-c', sex, '-PARAMETERS_NAME', par, '-FILTER_NAME', f'{w}/orient.conv',
                '-CATALOG_NAME', f'{w}/orient.cat', '-WEIGHT_TYPE', 'NONE', '-CHECKIMAGE_TYPE', 'FILTERED',
                '-CHECKIMAGE_NAME', f'{w}/orient_filt.fits', '-VERBOSE_TYPE', 'QUIET'], check=True)
f = fits.getdata(f'{w}/orient_filt.fits')[90:111, 90:111].astype(float)
m = galsim.hsm.FindAdaptiveMom(galsim.Image(f - np.median(f), scale=1.0))
k = galsim.hsm.FindAdaptiveMom(galsim.Image(ker, scale=1.0))
print('kernel g', k.observed_shape.g1, k.observed_shape.g2, '; filtered point g', m.observed_shape.g1, m.observed_shape.g2)
print('ORIENTATION', 'OK (rows = increasing y)' if np.sign(m.observed_shape.g2) == np.sign(k.observed_shape.g2) else 'FLIPPED')
