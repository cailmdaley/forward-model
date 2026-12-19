"""Chunked against single-call painting at UNIONS scale.

Paints the same 24 million galaxies at `lmax = 8192` once in a single call and once in
8M-row blocks, compares every output column, and counts the Legendre passes
(`ConvolverPlan.getPlane` calls) the chunked path makes. Writes
`validation/results/bench_catalog_parity.jsonl`, one line per precision.
"""

from __future__ import annotations

import json
from pathlib import Path

import ducc0
import jax
import jax.numpy as jnp
import numpy as np

from narcissus.fields import lensing, sht
from narcissus.galaxies import catalog

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parent.parent
LMAX, NPTS, BLOCK, NTHREADS = 8192, 24_000_000, 8_000_000, 16


def _counting_plan(calls: list):
    orig = ducc0.totalconvolve.ConvolverPlan

    class CountingPlan:
        def __init__(self, *args, **kwargs):
            self._inner = orig(*args, **kwargs)

        def getPlane(self, *args, **kwargs):
            calls.append(args[2] if len(args) > 2 else kwargs.get("mbeam"))
            return self._inner.getPlane(*args, **kwargs)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    return orig, CountingPlan


def check(dtype: str, eps: float) -> dict:
    cdtype, rdtype = (np.complex128, np.float64) if dtype == "float64" else (np.complex64, np.float32)
    rng = np.random.default_rng(12345)
    nalm = sht.nalm(LMAX)
    kappa_alm = (rng.standard_normal(nalm) + 1j * rng.standard_normal(nalm)).astype(cdtype) * rdtype(1e-6)
    kappa_alm[: LMAX + 1] = kappa_alm[: LMAX + 1].real
    kappa_alm[0] = 0.0
    kappa_alm = jnp.asarray(kappa_alm)
    shear_alm = lensing.kappa_alm_to_shear_alm(kappa_alm, lmax=LMAX)
    ra = rng.uniform(0.0, 360.0, size=NPTS)
    dec = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0, size=NPTS)))
    e_mod = rng.uniform(0.0, 0.5, size=NPTS).astype(rdtype)
    weight = np.ones(NPTS, dtype=rdtype)
    rotation_angle = rng.uniform(0.0, 2.0 * np.pi, size=NPTS).astype(rdtype)
    kw = dict(kappa_alm=kappa_alm, shear_alm=shear_alm, rotation_angle=rotation_angle,
              reduced_shear=True, lmax=LMAX, epsilon=eps, nthreads=NTHREADS)

    full = catalog.paint_sources(ra, dec, e_mod, weight, **kw)
    calls: list = []
    orig, counting = _counting_plan(calls)
    ducc0.totalconvolve.ConvolverPlan = counting
    chunked = catalog.paint_sources(ra, dec, e_mod, weight, block_size=BLOCK, **kw)
    ducc0.totalconvolve.ConvolverPlan = orig

    out = {"check": f"{dtype}_eps{eps:g}", "lmax": LMAX, "npts": NPTS, "block_size": BLOCK,
           "getPlane_calls": calls}
    for name, col in [("kappa", "kappa_true"), ("g1", "g1_true"), ("g2", "g2_true"), ("e1", "e1"), ("e2", "e2")]:
        a = np.asarray(getattr(full, col), dtype=np.float64)
        b = np.asarray(getattr(chunked, col), dtype=np.float64)
        d = np.abs(b - a)
        out[f"max_abs_{name}"] = float(d.max())
        out[f"rel_rms_{name}"] = float(np.sqrt(np.mean(d**2) / np.mean(a**2)))
        out[f"rel_max_{name}"] = float(d.max() / np.max(np.abs(a)))
        out[f"rms_{name}"] = float(np.sqrt(np.mean(a**2)))
    return out


def main():
    lines = [check("float64", 1e-10), check("float64", 1e-12), check("float32", 1e-5)]
    path = ROOT / "validation" / "results" / "bench_catalog_parity.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    for r in lines:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
