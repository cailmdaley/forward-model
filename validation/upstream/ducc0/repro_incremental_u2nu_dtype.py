"""Minimal standalone reproducer for ducc0.nufft.experimental.incremental_u2nu coordinate dtype restriction.

`ducc0.nufft.u2nu` supports mixed precision: a `complex64` uniform grid with `float64`
coordinates. By contrast, `ducc0.nufft.experimental.incremental_u2nu` instantiates only
`Nufft<float, float, float>` and `Nufft<double, double, double>` in `python/nufft_pymod.cc`,
so calling `get_points` with `float64` coordinates on a `complex64` grid raises `RuntimeError`.

Forcing `float32` coordinates loses phase accuracy at high frequency (`N = 16384`, corresponding
to `lmax = 8192` on a doubled Fourier sphere), where `2*pi * 8192 ~ 5.1e4 rad` suffers
float32 rounding errors of `~1e-3`, two orders of magnitude worse than `epsilon = 1e-5`.
"""

from __future__ import annotations

import ducc0
import numpy as np


def main() -> None:
    print(f"ducc0={ducc0.__version__}")
    rng = np.random.default_rng(42)

    # 1D high-frequency mode at k = 8192 (same phase sensitivity as lmax = 8192 on a sphere)
    n_grid = 16385  # frequencies in [-8192, +8192]
    grid_c64 = np.zeros((n_grid,), dtype=np.complex64)
    grid_c64[n_grid - 1] = 1.0 + 0.0j  # k = +8192 (shifted convention, fft_order=False)

    n_pts = 10_000
    coord_f64 = rng.uniform(-np.pi, np.pi, size=(n_pts, 1)).astype(np.float64)
    coord_f32 = coord_f64.astype(np.float32)

    # Exact reference: exp(+i * k * x) with k = +8192
    k_val = (n_grid - 1) // 2
    exact = np.exp(1j * k_val * coord_f64[:, 0])

    # 1. Non-incremental ducc0.nufft.u2nu accepts complex64 grid + float64 coordinates
    out_u2nu_f64 = ducc0.nufft.u2nu(
        grid=grid_c64, coord=coord_f64, forward=False, epsilon=1e-5, nthreads=1
    )
    err_u2nu_f64 = float(np.max(np.abs(out_u2nu_f64 - exact)))
    print(f"u2nu(complex64 grid, float64 coord):            max |err| = {err_u2nu_f64:.3e}")

    # 2. incremental_u2nu on complex64 grid with float64 coordinates -> raises RuntimeError
    inc = ducc0.nufft.experimental.incremental_u2nu(
        npoints_estimate=n_pts,
        grid=grid_c64,
        forward=False,
        epsilon=1e-5,
        nthreads=1,
    )
    try:
        inc.get_points(coord=coord_f64)
        print("incremental_u2nu(complex64 grid, float64 coord): SUCCEEDED")
    except Exception as exc:
        print(f"incremental_u2nu(complex64 grid, float64 coord): RAISES {type(exc).__name__}: {exc}")

    # 3. incremental_u2nu forced to float32 coordinates -> phase accuracy loss at k = 8192
    out_inc_f32 = inc.get_points(coord=coord_f32)
    err_inc_f32 = float(np.max(np.abs(out_inc_f32 - exact)))
    rms_inc_f32 = float(np.sqrt(np.mean(np.abs(out_inc_f32 - exact) ** 2)))
    print(
        f"incremental_u2nu(complex64 grid, float32 coord): "
        f"max |err| = {err_inc_f32:.3e}, rms = {rms_inc_f32:.3e} "
        f"(degradation vs float64 coord: {err_inc_f32 / err_u2nu_f64:.1f}x)"
    )


if __name__ == "__main__":
    main()
