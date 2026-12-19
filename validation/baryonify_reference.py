"""BaryonForge reference for `validation/validate_baryonify.py`: tables, a baryonified shell and a painted y map.

Runs in its own environment (BaryonForge pins numpy 1, CCL, numba, healpy):

    uv venv bfvenv && uv pip install -p bfvenv -e BaryonForge astropy camb
    bfvenv/bin/python validation/baryonify_reference.py <workdir>

`<workdir>` holds `shell.fits.fz` and `halos.npy` (the shell and halo lightcone of
BaryonForge's example notebooks 04 and 05) and `setup.npz`, written by
`validate_baryonify.py --setup`, with the halo concentrations, the table grids and
narcissus's linear correlation function (so both codes share the two-halo term).
Writes `reference.npz` to `<workdir>`.
"""

import json
import sys
import time

import BaryonForge as bfg
import numpy as np
import pyccl as ccl
from astropy.io import fits
from BaryonForge.Profiles import Schneider19 as S19
from BaryonForge.Profiles.misc import ComovingToPhysical
from BaryonForge.utils.constants import Mpc_to_m, m_to_cm, sigma_T_cgs

work = sys.argv[1]
S = np.load(f"{work}/setup.npz")
params = json.loads(str(S["params"]))
cdict = json.loads(str(S["cosmo"]))
n_jobs = 2

cosmo = ccl.Cosmology(Omega_c=cdict["Omega_m"] - cdict["Omega_b"], Omega_b=cdict["Omega_b"], h=cdict["h"],
                      sigma8=cdict["sigma8"], n_s=cdict["n_s"], transfer_function="eisenstein_hu",
                      matter_power_spectrum="linear")


def xi_mm(r, a):
    iz = np.argmin(np.abs(S["xi_z"] - (1 / a - 1)))
    return np.interp(np.log(r), np.log(S["xi_r"]), S["xi"][iz])


z, M, c, r = S["z"], S["M"], S["c"], S["r"]
grid = dict(z_min=z[0], z_max=z[-1], N_samples_z=z.size, z_linear_sampling=True, M_min=M[0], M_max=M[-1],
            N_samples_Mass=M.size, R_min=r[0], R_max=r[-1], N_samples_R=r.size, other_params={"cdelta": c},
            verbose=False)  # serial: worker processes cannot unpickle xi_mm
par = dict(params, proj_cutoff=float(S["proj_cutoff"]))
out = {}

# BaryonForge's default precision, and converged: relaxation to 1e-8, 100 line-of-sight nodes per decade,
# 5000 radii in the hydrostatic pressure integral
settings = {"default": ({}, {}, {}), "converged": (dict(n_per_decade_proj=100), dict(max_iter=500, reltol=1e-8),
                                                   dict(r_steps=5000))}
models = {}
for name, (hyp, clm, prs) in settings.items():
    hyp = dict(hyp, xi_mm=xi_mm)
    DMO = S19.DarkMatterOnly(**par, **hyp)
    DMB = S19.DarkMatterBaryon(collisionlessmatter=S19.CollisionlessMatter(**clm, **par, **hyp), **par, **hyp)
    model = bfg.Profiles.Baryonification2D(DMO, DMB, cosmo, epsilon_max=float(S["epsilon_max"]))
    t = time.time()
    model.setup_interpolator(**grid)
    out[f"t_table_disp_{name}"] = time.time() - t
    out[f"disp_{name}"] = np.moveaxis(model.raw_input_d, 2, -1)  # (nz, nM, nc, nr)
    models[name] = model

    gas = S19.Gas(**par, **hyp)
    dmb1h = S19.DarkMatterBaryon(collisionlessmatter=S19.CollisionlessMatter(**clm, **par, **hyp), **par, **hyp)
    pressure = bfg.Profiles.Pressure(gas=gas, darkmatterbaryon=dmb1h - S19.TwoHalo(**par, **hyp), **prs, **par, **hyp)
    pressure = pressure * (1 - bfg.Profiles.NonThermalFrac(**par, **hyp))
    tsz = ComovingToPhysical(bfg.Profiles.ThermalSZ(thermalpressure=pressure, **par, **hyp), factor=-3)
    ne = bfg.Profiles.GasNumberDensity(gas=S19.Gas(**par, **hyp), mean_molecular_weight=1 / (1 - 0.24 / 2), **par, **hyp)
    ne = ComovingToPhysical(ne, factor=-3)
    for field, prof, unit in (("y", tsz, 1.0), ("tau", ne, Mpc_to_m * m_to_cm * sigma_T_cgs)):
        tab = bfg.utils.ParamTabulatedProfile(prof, cosmo)
        t = time.time()
        tab.setup_interpolator(**grid)
        out[f"t_table_{field}_{name}"] = time.time() - t
        out[f"{field}_{name}"] = np.moveaxis(tab.raw_input_2D, 2, -1) * unit
        models[f"{field}_{name}"] = tab
    print(name, {k: v for k, v in out.items() if k.startswith("t_")}, flush=True)

counts = fits.open(f"{work}/shell.fits.fz")[1].data.astype(np.float64)
halos = np.load(f"{work}/halos.npy")
cat = bfg.utils.HaloLightConeCatalog(halos["ra"].astype(np.float64), halos["dec"].astype(np.float64),
                                     halos["M"].astype(np.float64), halos["z"].astype(np.float64),
                                     cosmo=cdict, cdelta=S["halo_c"])
shell = bfg.utils.LightconeShell(map=counts, cosmo=cdict)
for name in settings:
    t = time.time()
    out[f"map_{name}"] = bfg.Runners.BaryonifyShell(cat, shell, epsilon_max=float(S["epsilon_max"]),
                                                    model=models[name], verbose=False, n_jobs=n_jobs).process()
    out[f"t_map_{name}"] = time.time() - t
    print("baryonify", name, out[f"t_map_{name}"], flush=True)
t = time.time()
out["y_map"] = bfg.Runners.PaintProfilesShell(cat, shell, epsilon_max=float(S["epsilon_max"]),
                                              model=models["y_converged"], verbose=False, n_jobs=n_jobs).process()
out["t_y_map"] = time.time() - t
print("paint", out["t_y_map"], flush=True)
np.savez(f"{work}/reference.npz", **out)
