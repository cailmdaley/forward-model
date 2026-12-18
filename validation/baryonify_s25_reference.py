"""BaryonForge Schneider25 reference for `validation/validate_baryonify_s25_ksz.py`.

Runs in BaryonForge's own environment (numpy 1, CCL, numba, healpy):

    bfvenv/bin/python validation/baryonify_s25_reference.py <workdir> [datadir]

`<workdir>/setup.npz` is written by `validate_baryonify_s25_ksz.py --setup`.
`[datadir]` defaults to `<workdir>` and holds `shell.fits.fz` and `halos.npy`.
Writes `<workdir>/reference_s25.npz`.
"""

import json
import os
import resource
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")

import BaryonForge as bfg
import numpy as np
import pyccl as ccl
from astropy.io import fits
from BaryonForge.Profiles import Schneider25 as S25
from BaryonForge.Profiles.misc import ComovingToPhysical, Zeros
from BaryonForge.utils.constants import Mpc_to_m, m_to_cm, sigma_T_cgs

work = sys.argv[1]
data_dir = sys.argv[2] if len(sys.argv) > 2 else work
S = np.load(f"{work}/setup.npz")
params = json.loads(str(S["params"]))
cdict = json.loads(str(S["cosmo"]))
n_jobs = 2

cosmo = ccl.Cosmology(
    Omega_c=cdict["Omega_m"] - cdict["Omega_b"],
    Omega_b=cdict["Omega_b"],
    h=cdict["h"],
    sigma8=cdict["sigma8"],
    n_s=cdict["n_s"],
    transfer_function="eisenstein_hu",
    matter_power_spectrum="linear",
)


def xi_mm(r, a):
    iz = np.argmin(np.abs(S["xi_z"] - (1 / a - 1)))
    return np.interp(np.log(r), np.log(S["xi_r"]), S["xi"][iz])


z, M, c, r = S["z"], S["M"], S["c"], S["r"]
grid = dict(
    z_min=z[0],
    z_max=z[-1],
    N_samples_z=z.size,
    z_linear_sampling=True,
    M_min=M[0],
    M_max=M[-1],
    N_samples_Mass=M.size,
    R_min=r[0],
    R_max=r[-1],
    N_samples_R=r.size,
    other_params={"cdelta": c},
    verbose=False,
)
par = dict(params, proj_cutoff=float(S["proj_cutoff"]))
out = {}

settings = {
    "default": ({}, {}),
    "converged": (dict(n_per_decade_proj=100), dict(r_steps=5000)),
}
models = {}
for name, (hyp, prs) in settings.items():
    hyp = dict(hyp, xi_mm=xi_mm)
    DMO = S25.DarkMatterOnly(**par, **hyp)
    DMB = S25.DarkMatterBaryon(**par, **hyp)
    model = bfg.Profiles.Baryonification2D(DMO, DMB, cosmo, epsilon_max=float(S["epsilon_max"]))
    t = time.time()
    model.setup_interpolator(**grid)
    out[f"t_table_disp_{name}"] = time.time() - t
    out[f"disp_{name}"] = np.moveaxis(model.raw_input_d, 2, -1)
    models[name] = model

    hgas = S25.HotGas(**par, **hyp)
    dmb1h = S25.DarkMatterBaryon(twohalo=Zeros(), **par, **hyp)
    pressure = bfg.Profiles.Pressure(gas=hgas, darkmatterbaryon=dmb1h, **prs, **par, **hyp)
    pressure = pressure * (1 - bfg.Profiles.NonThermalFrac(**par, **hyp))
    tsz = ComovingToPhysical(bfg.Profiles.ThermalSZ(thermalpressure=pressure, **par, **hyp), factor=-3)
    ne = bfg.Profiles.GasNumberDensity(
        gas=S25.HotGas(**par, **hyp), mean_molecular_weight=1 / (1 - 0.24 / 2), **par, **hyp
    )
    ne = ComovingToPhysical(ne, factor=-3)
    for field, prof, unit in (("y", tsz, 1.0), ("tau", ne, Mpc_to_m * m_to_cm * sigma_T_cgs)):
        tab = bfg.utils.ParamTabulatedProfile(prof, cosmo)
        t = time.time()
        tab.setup_interpolator(**grid)
        out[f"t_table_{field}_{name}"] = time.time() - t
        out[f"{field}_{name}"] = np.moveaxis(tab.raw_input_2D, 2, -1) * unit
        models[f"{field}_{name}"] = tab
    print(name, {k: float(v) for k, v in out.items() if k.startswith("t_") and k.endswith(name)}, flush=True)

counts = fits.open(f"{data_dir}/shell.fits.fz")[1].data.astype(np.float64)
halos = np.load(f"{data_dir}/halos.npy")
cat = bfg.utils.HaloLightConeCatalog(
    halos["ra"].astype(np.float64),
    halos["dec"].astype(np.float64),
    halos["M"].astype(np.float64),
    halos["z"].astype(np.float64),
    cosmo=cdict,
    cdelta=S["halo_c"],
)
shell = bfg.utils.LightconeShell(map=counts, cosmo=cdict)
for name in settings:
    t = time.time()
    out[f"map_{name}"] = bfg.Runners.BaryonifyShell(
        cat, shell, epsilon_max=float(S["epsilon_max"]), model=models[name], verbose=False, n_jobs=n_jobs
    ).process()
    out[f"t_map_{name}"] = time.time() - t
    print("baryonify", name, out[f"t_map_{name}"], flush=True)

for field, unit in (("y", 1.0), ("tau", Mpc_to_m * m_to_cm * sigma_T_cgs)):
    t = time.time()
    out[f"{field}_map"] = bfg.Runners.PaintProfilesShell(
        cat, shell, epsilon_max=float(S["epsilon_max"]), model=models[f"{field}_converged"], verbose=False, n_jobs=n_jobs
    ).process() * unit
    out[f"t_{field}_map"] = time.time() - t
    print("paint", field, out[f"t_{field}_map"], flush=True)

out["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
np.savez(f"{work}/reference_s25.npz", **out)
print("done, peak_rss_gb:", out["peak_rss_gb"], flush=True)
