"""Minimal standalone reproducer for GalSim drawImage(nx=even, center=pos) off-by-one.

In GalSim <= 2.6.2, `_setup_image` shifts an image created from `(nx, ny)` using
`floor(center.x + 0.5 - image.true_center.x)`, whereas `_get_new_bounds` used
`floor(center.x + 0.5) - b.center.x`. For even `nx`, `true_center.x = nx/2 + 0.5`
while `center.x = nx/2 + 1`, so the two shifts disagree by 1 pixel whenever the
fractional part of `center.x` is below 0.5, placing the rendered object +1 px high.

Fixed upstream in GalSim PR #1323 (issue #1322), released in GalSim 2.6.3.
"""

from __future__ import annotations

import galsim
import numpy as np


def flux_centroid_x(im: galsim.Image) -> float:
    x, _ = im.get_pixel_centers()
    flux = im.array
    return float(np.sum(x * flux) / np.sum(flux))


def main() -> None:
    print(f"galsim={galsim.__version__}")
    g = galsim.Gaussian(sigma=2.0, flux=1.0)
    print(f"{'n':>4s} {'x_req':>8s} {'bounds_x':>12s} {'true_cen_x':>11s} {'x_cen':>10s} {'err_px':>10s}")
    for n in (32, 33):
        for x_req in (110.3, 110.6):
            im = g.drawImage(
                nx=n,
                ny=n,
                scale=1.0,
                center=galsim.PositionD(x_req, 200.0),
                method="no_pixel",
            )
            x_cen = flux_centroid_x(im)
            err = x_cen - x_req
            bx = f"[{im.xmin}, {im.xmax}]"
            print(
                f"{n:4d} {x_req:8.3f} {bx:>12s} {im.true_center.x:11.3f} "
                f"{x_cen:10.6f} {err:+10.6f}"
            )


if __name__ == "__main__":
    main()
