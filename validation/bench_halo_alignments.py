"""Time and memory of one shell of halo IA: `galaxies.halo_alignments` against Gatti's `halo_ia.py`.

One shell of 1e6 synthetic haloes (as in `validate_halo_alignments.py`):
shape projection, occupation for 6e5 sources with f_sat = 0.3, the draw of
centrals and satellites, and the IA marks. Gatti's timing includes R200 and
the concentration of satellite hosts, which narcissus takes as inputs
(computed once outside the timed loop). Each code runs in its own process
(`--code gatti` or `--code narcissus`); narcissus reports the first call
(with JIT compilation) and the best of three later calls. Peak RSS is the
process maximum. Run with 2 threads:

    OMP_NUM_THREADS=2 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=2" \
        python validation/bench_halo_alignments.py --code narcissus
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.environ.get("LSS_FORWARD_MODEL", "/mnt/cail/tmp/narcissus-builds/halo-ia/ref/LSS_forward_model"))
from astropy.cosmology import FlatLambdaCDM  # noqa: E402

COSMO = FlatLambdaCDM(H0=68.1, Om0=0.306, Ob0=0.0486)
SIGMA8, NS = 0.807, 0.967

N_HALO, TARGET, F_SAT = 1_000_000, 6e5, 0.3


def synthetic_haloes(n, seed):
    """Isotropic positions, log-uniform masses in 1e12-1e15 Msun, random triaxial shape tensors (as in the validation)."""
    rng = np.random.default_rng(seed)
    ra = rng.uniform(0, 360, n)
    dec = np.degrees(np.arcsin(rng.uniform(-1, 1, n)))
    z = rng.uniform(0.3, 0.5, n)
    log10_mass = rng.uniform(12, 15, n)
    axes = np.sort(np.exp(rng.normal(0, 0.3, (n, 3))), axis=1)[:, ::-1] ** 2
    rot, _ = np.linalg.qr(rng.normal(size=(n, 3, 3)))
    tensor = np.einsum("nij,nj,nkj->nik", rot, axes, rot)
    return ra, dec, z, log10_mass, np.column_stack(
        [tensor[:, 0, 0], tensor[:, 1, 1], tensor[:, 2, 2], tensor[:, 0, 1], tensor[:, 0, 2], tensor[:, 1, 2]]
    )


IA = dict(A_c=1.71, eta_c=-1.0, b_c=0.0, A_s=0.025, eta_s=0.0, b_s=0.0)


def run_gatti(ra, dec, z, lgm, packed, r200, c200, chi):
    from LSS_forward_model import halo_ia as G

    def once():
        eps, valid = G.project_inertia_tensor(ra, dec, packed)
        halos = dict(M=10**lgm, z=z, ra=ra, dec=dec, host_e1=eps.real, host_e2=eps.imag, shape_valid=valid)
        batch = G.populate_IA_halo_shell(halos, TARGET, {"population": dict(f_sat=F_SAT, sigma_logM=0.2, alpha=1.0, f_c=1.0)},
                                         {"cosmo_astropy": COSMO}, {"sigma_8": SIGMA8, "n_s": NS}, np.random.default_rng(1))
        scale = (1 + batch["redshift"]) / 1.67
        amp = np.where(batch["is_central"], IA["A_c"] * scale ** IA["eta_c"], IA["A_s"] * scale ** IA["eta_s"])
        return amp * (batch["e1"] + 1j * batch["e2"])

    return once


def run_narcissus(ra, dec, z, lgm, packed, r200, c200, chi):
    import jax

    jax.config.update("jax_enable_x64", True)
    from narcissus.galaxies import halo_alignments as H

    keys = iter(jax.random.split(jax.random.key(1), 10))

    def once():
        e1, e2 = H.project_inertia_tensor(ra, dec, packed)
        pc, ns, _, _ = H.occupation(lgm, TARGET, F_SAT)
        src = H.draw_halo_sources(next(keys), ra, dec, z, chi, e1, e2, pc, ns, r200, c200)
        g1, g2 = H.halo_intrinsic_shear(src.z, src.central, src.unit_e1, src.unit_e2, a_c=IA["A_c"], a_s=IA["A_s"],
                                        eta_c=IA["eta_c"], eta_s=IA["eta_s"])
        return np.asarray(g1) + 1j * np.asarray(g2)

    return once


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--code", choices=["gatti", "narcissus"], required=True)
    code = p.parse_args().code
    from LSS_forward_model import halo_ia as G

    ra, dec, z, lgm, packed = synthetic_haloes(N_HALO, 1)
    r200 = G.radius_200c(10**lgm, z, COSMO)
    c200 = G.concentration_200c(10**lgm, z, COSMO, sigma8=SIGMA8, ns=NS)
    chi = COSMO.comoving_distance(z).value
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    once = (run_gatti if code == "gatti" else run_narcissus)(ra, dec, z, lgm, packed, r200, c200, chi)
    times = []
    for _ in range(4):
        t0 = time.perf_counter()
        marks = once()
        times.append(time.perf_counter() - t0)
    out = dict(
        code=code, n_halo=N_HALO, n_galaxies=int(marks.size), first_s=times[0], best_s=min(times[1:]),
        peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, rss_before_mb=rss0,
        threads=os.environ.get("OMP_NUM_THREADS"),
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
