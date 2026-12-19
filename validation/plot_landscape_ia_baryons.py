"""Assemble the intrinsic-alignment and baryon landscape table and its figure.

Reads `validation/results/alignments_validation.json`, `validation/results/bench_alignments.json`,
`validation/results/baryons_validation.json` and `validation/results/sources_validation.json`; writes
`validation/results/landscape/ia-baryons.json` (rows: stage, code, version, problem, metric,
value, units, hardware, command, note) and `docs/figures/landscape_ia_baryons.png`.
No numerical work; runs anywhere.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

R = Path("validation/results")
HW = "Narval CPU node, 8 cores (AMD EPYC 7532)"
VAL_IA = "sbatch --cpus-per-task=8 --mem=48G validation/slurm/run.sh python validation/validate_alignments.py"
BENCH_IA = "sbatch --cpus-per-task=8 --mem=48G validation/slurm/run.sh python validation/bench_alignments.py"
VAL_B = "sbatch --cpus-per-task=8 --mem=32G validation/slurm/run.sh python validation/validate_baryons.py"
VAL_S = "sbatch --cpus-per-task=8 --mem=64G validation/slurm/run.sh python validation/validate_sources.py"
VERSIONS = {"narcissus": "ia-baryons branch", "CCL": "pyccl 3.3.6 + FAST-PT 4.1.1", "GLASS": "2026.5",
            "BornRaytrace": "git main (2024)", "UFalcon": "2.0.0", "BCemu": "2.0.6 (BCemu2025)",
            "CAMB": "2.0.5 (HMcode-2020)", "cloelib": "0.11.2.dev21 (cmbx)", "BaryonForge": "1.0.0"}

ia = json.loads((R / "alignments_validation.json").read_text())
bench = json.loads((R / "bench_alignments.json").read_text())
bar = json.loads((R / "baryons_validation.json").read_text())
src = json.loads((R / "sources_validation.json").read_text())
rows = []


def row(stage, code, problem, metric, value, units, command, note=""):
    rows.append(dict(stage=stage, code=code, version=VERSIONS.get(code.split(" ")[0], ""), problem=problem,
                     metric=metric, value=value, units=units, hardware=HW, command=command, note=note))


# intrinsic alignments: accuracy against CCL
prob = "3 Gaussian source bins (z = 0.4, 0.75, 1.1), 65 shells of 100 Mpc, lmax 1500"
for case, entries in ia["cases"].items():
    for kind in ("GI", "II"):
        vals = [e["expected_over_ccl_100_1500"] for k, e in entries.items() if k.startswith(kind) and k[3] == k[4]]
        row("intrinsic alignments", "narcissus", f"{case}; {prob}", f"C_ell^{kind} shells / CCL, ell 100-1500, auto-bins",
            [round(v, 4) for v in vals], "ratio", VAL_IA)
        mocks = [e["mock_over_expected_100_700"] for k, e in entries.items() if k.startswith(kind) and k[3] == k[4]]
        row("intrinsic alignments", "narcissus", f"{case}; 10 lognormal mocks, lmax 768",
            f"C_ell^{kind} mocks / shell expectation, ell 100-700", [round(v, 4) for v in mocks], "ratio", VAL_IA)
for code, e in ia["nla_amplitude_vs_ccl"].items():
    if isinstance(e, dict):
        row("intrinsic alignments", code.split(" ")[0], "NLA amplitude F(z) at 65 shell redshifts", "max |F/F_CCL - 1|",
            e["max_rel_dev"], "fraction", VAL_IA)

# intrinsic alignments: speed and memory
prob_b = bench["problem"]
def wall(key):
    w = bench[key]["wall_s"]
    return w["total_s"] if isinstance(w, dict) else w


for key, code in (("bench_narcissus", "narcissus"), ("bench_glass", "GLASS"), ("bench_bornraytrace", "BornRaytrace"),
                  ("bench_ufalcon", "UFalcon")):
    e = bench[key]
    note = ("NLA weights by nested quadrature, {:.1f} s each for {} (bin, shell) pairs, timed on 8 and scaled".format(
        e["wall_s"]["weight_s_each"], 4 * 40) if code == "UFalcon" else "")
    row("intrinsic alignments", code, f"NLA intrinsic-shear maps from shell maps; {prob_b}", "wall time", wall(key), "s", BENCH_IA, note)
    row("intrinsic alignments", code, f"NLA intrinsic-shear maps from shell maps; {prob_b}", "peak RSS", e["peak_rss_gb"], "GiB", BENCH_IA)
st = bench["bench_stream_marginal"]["wall_s"]
row("intrinsic alignments", "narcissus", f"streaming Born pass, {prob_b}", "wall time, lensing only / lensing + NLA rows",
    [st["lensing_only"], st["lensing_plus_ia"]], "s", BENCH_IA)
row("intrinsic alignments", "narcissus", f"TATT draw from shell alm; {prob_b}", "wall time", bench["bench_tatt"]["wall_s"], "s", BENCH_IA)

CAP = {
    "narcissus": "NLA and TATT (one-loop spectra exact per shell); z and per-galaxy luminosity scaling; per-shell or per-bin fields; off-grid evaluation at galaxies; differentiable in A1, A1delta, A2, eta and the fields",
    "GLASS": "NLA as effective convergence per shell (private glass.galaxies._kappa_ia_nla); needs cosmo.growth_factor, which its CAMB adapter lacks; not differentiable; no TATT",
    "BornRaytrace": "NLA F(z) per shell (bornraytrace.intrinsic_alignments.F_nla); lensing module needs SciPy < 1.14 (scipy.integrate.trapz); no TATT",
    "UFalcon": "NLA weights integrated over each shell and n(z) (Continuous_intrinsic_alignment); no TATT; not differentiable",
    "CosmoGridV1": "not run; uses UFalcon's NLA weights on N-body shells (Kacprzak et al. 2023)",
    "Euclid Flagship / MICE": "not run; per-galaxy semi-analytic alignments of central and satellite galaxies in haloes (Hoffmann et al. 2022)",
    "DES Buzzard": "not run; no intrinsic alignments in the released shapes",
}
for code, note in CAP.items():
    row("intrinsic alignments", code, "capability", "models", None, "", "", note)

# baryons
row("baryons", "narcissus", "BCemu2025 in JAX vs BCemu NumPy backend, 200 random parameter sets", "max |S - S_BCemu|",
    bar["port_vs_bcemu_numpy"]["max_abs_dev"], "absolute", VAL_B)
for name, d in bar["hydro"].items():
    for zk, e in d.items():
        p = f"{name} z={e['z']:.2f}, 0.05 < k < 10 h/Mpc"
        row("baryons", "narcissus", p, "rms S residual, BCemu fit (7 free parameters, gradient-based)", e["bcemu_rms"], "absolute", VAL_B)
        row("baryons", "narcissus", p, "rms S residual, A_mod fit (1 parameter)", e["a_mod_rms"], "absolute", VAL_B)
        if "hmcode_camb_rms" in e:
            row("baryons", "CAMB", p, "rms S residual, HMcode-2020 at the simulation's T_AGN (no fit)", e["hmcode_camb_rms"], "absolute", VAL_B)
for k, v in bar["cloelib_hmcode_vs_camb_max_abs_S"].items():
    row("baryons", "cloelib", f"HMcode-2020 feedback response {k}, z = 0 and 1, 0.01 < k < 10 /Mpc", "max |S - S_CAMB|", v, "absolute", VAL_B)
for k, v in bar["through_shells"].items():
    if k != "setup":
        row("baryons", "narcissus", f"kappa spectrum suppression, source {k}, ell 20-3000", "max |ratio - ratio_CCL|",
            v["max_abs_spectra_minus_ccl"], "absolute", VAL_B)
for k, v in bar["timing_s"].items():
    code = "narcissus" if k.startswith("narcissus") else ("BCemu" if k.startswith("bcemu") else ("CAMB" if k.startswith("camb") else "cloelib"))
    row("baryons", code, k, "wall time", v, "s", VAL_B)
CAPB = {
    "narcissus": "BCemu2025 (8 parameters), A_mod, HMcode-2020 via cloelib, any S(k,z) wrapped onto P(k); spectra route and harmonic filter for existing shells; differentiable",
    "BCemu": "BCemu2025 neural emulator (NumPy, Torch or Flax backends) and BCemu2021 kriging; S(k,z) only",
    "CAMB": "HMcode-2020 with log T_AGN; not differentiable",
    "BaryonForge": "not run (pins pyccl 2.8 and NumPy 1, incompatible with the stack); field-level baryonification of N-body maps and snapshots around a halo catalogue",
}
for code, note in CAPB.items():
    row("baryons", code, "capability", "models", None, "", "", note)

# higher-order source effects
for name, e in src["cases"].items():
    m = np.array(e["dE_over_E_mean"])
    row("source effects", "narcissus", f"{name}; 10 lognormal mocks, lmax 768, 3 bins", "Delta C_ell^EE / C_ell^EE at ell ~ 500 (bins)",
        [round(float(x), 5) for x in m[:, -3]], "fraction", VAL_S)

out = R / "landscape" / "ia-baryons.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(rows, indent=1))
print(f"{len(rows)} rows -> {out}")

plt.style.use("docs/assets/narcissus.mplstyle")
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
ax = axes[0]
codes = ["narcissus", "GLASS", "BornRaytrace", "UFalcon"]
keys = ["bench_narcissus", "bench_glass", "bench_bornraytrace", "bench_ufalcon"]
t = [wall(k) for k in keys]
m = [bench[k]["peak_rss_gb"] for k in keys]
x = np.arange(len(codes))
ax.bar(x - 0.2, t, 0.4, label="wall time [s]")
ax.bar(x + 0.2, m, 0.4, label="peak memory [GiB]")
ax.set_xticks(x)
ax.set_xticklabels(codes)
ax.set_yscale("log")
ax.set_ylim(1.0, 22.0)
ax.set_title(f"NLA intrinsic-shear maps: {bench['problem']}", fontsize=7)
ax.legend(fontsize=7, loc="upper left")
ax = axes[1]
labels = list(bar["timing_s"])
ax.barh(np.arange(len(labels)), [bar["timing_s"][k] for k in labels])
ax.set_yticks(np.arange(len(labels)))
ax.set_yticklabels([k.replace("_", " ") for k in labels], fontsize=6)
ax.set_xscale("log")
ax.set_xlabel("wall time [s]")
ax.set_title("baryonic suppression on 50 z x 200 k", fontsize=8)
fig.tight_layout()
fig.savefig("docs/figures/landscape_ia_baryons.png", dpi=150)
