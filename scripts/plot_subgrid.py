"""Figure and summary numbers for the sub-grid comparison (`scripts/validate_subgrid.py`).

Reads `compare/<name>.json` under `NBODY_WORK` and `results/subgrid_emulator_box.json`;
writes `results/subgrid_validation.json` and `docs/figures/nbody_subgrid.png`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(os.environ["NBODY_WORK"])
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

MODELS = {
    "pm-n128-L250": "PM",
    "pgd-n128-L250": "PM + PGD, free band",
    "pgd-small-n128-L250": "PM + PGD, $k_l \\geq 0.3\\,h$/Mpc",
    "emulator-n128-L250": "emulator",
}
SURVEY = "UNIONS-like"  # z_s = 0.64, within the 11 simulated shells
SHELL = "2"  # z = 0.13
SCALES = ("2arcmin", "5arcmin", "10arcmin")


def load(name: str) -> dict | None:
    f = WORK / "compare" / f"{name}.json"
    return json.loads(f.read_text()) if f.exists() else None


def main() -> None:
    refs = {r: load(n) for r, n in (("r000", "truth-painted"), ("r001", "truth-painted-r001"))}
    refs = {r: d["records"][0] for r, d in refs.items() if d is not None}
    any_ref = next(iter(refs.values()))
    base = load("truth-painted")
    edges = np.asarray(base["ell_edges"])
    ell = np.sqrt(edges[:-1] * edges[1:])
    nu = np.asarray(base["peak_nu"])
    nu_c = 0.5 * (nu[1:] + nu[:-1])
    models = {m: load(m) for m in MODELS}
    models = {m: d for m, d in models.items() if d is not None}

    summary = {"ell": ell.tolist(), "models": {}}
    for m, d in models.items():
        recs = d["records"]
        entry = {"label": MODELS[m], "timing": d.get("timing"), "against": {}}
        for r, ref in refs.items():
            e = {}
            for survey in (SURVEY,):
                pk = np.mean([x["kappa"][survey]["5arcmin"]["all"]["peaks"] for x in recs], axis=0)
                pk_ref = np.asarray(ref["kappa"][survey]["5arcmin"]["all"]["peaks"])
                cl = np.mean([x["kappa"][survey]["cl"] for x in recs], axis=0) / np.asarray(ref["kappa"][survey]["cl"])
                e[survey] = dict(
                    cl_ratio_at={str(L): float(np.interp(L, ell, cl)) for L in (227, 455, 911, 1447)},
                    s3_ratio={k: float(np.mean([x["kappa"][survey][k]["all"]["s3"] for x in recs]) / ref["kappa"][survey][k]["all"]["s3"])
                              for k in SCALES},
                    high_peaks_ratio_5arcmin=float(pk[nu_c >= 3].sum() / pk_ref[nu_c >= 3].sum()),
                )
            e["shell_cl_ratio_at"] = {
                s: {str(L): float(np.interp(L, ell, np.mean([x["shell_cl"][s] for x in recs], axis=0) / np.asarray(ref["shell_cl"][s])))
                    for L in (227, 455, 911, 1447)}
                for s in ("2", "5", "9")
            }
            entry["against"][r] = e
        summary["models"][m] = entry
    box = ROOT / "results" / "subgrid_emulator_box.json"
    emubox = json.loads(box.read_text()) if box.exists() else None
    if emubox is not None:
        k = np.asarray(emubox["k_mpc"])
        summary["emulator_box"] = {
            z: {c: {f"{kk:g}": float(np.interp(kk, k / emubox.get("h", 0.6711), np.asarray(emubox[z][c]) / np.asarray(emubox[z]["mead2020"])))
                    for kk in (0.1, 0.3, 0.5, 1.0)}
                for c in ("emulator", "pm2", "lpt", "takahashi")}
            for z in ("z0", "z0.5", "z1")
        }
    fit = WORK / "fit" / "pgd.json"
    if fit.exists():
        summary["pgd_fit"] = json.loads(fit.read_text())
    (ROOT / "results" / "subgrid_validation.json").write_text(json.dumps(summary, indent=1))

    fig, axes = plt.subplots(1, 5, figsize=(20.0, 3.7))
    colours = {"pm-n128-L250": "C0", "pgd-n128-L250": "C1", "pgd-small-n128-L250": "C3", "emulator-n128-L250": "C2"}
    ref = refs.get("r001", any_ref)

    ax = axes[0]
    if emubox is not None:
        k = np.asarray(emubox["k_mpc"]) / 0.6711
        for c, col, lab in (("emulator", "C2", "emulator"), ("pm2", "C0", "PM, mesh 2x"), ("takahashi", "0.5", "halofit (T12)")):
            for z, ls in (("z0", "-"), ("z1", ":")):
                ax.plot(k, np.asarray(emubox[z][c]) / np.asarray(emubox[z]["mead2020"]), color=col, ls=ls,
                        label=lab if z == "z0" else None)
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlim(0.03, 1.6)
        ax.set_ylim(0.75, 1.1)
        ax.set_xlabel(r"$k$ [$h$/Mpc]")
        ax.set_ylabel(r"$P(k)$ / HMcode-2020")
        ax.set_title("(a) box, $z = 0$ (solid), 1 (dotted)", fontsize=10)
        ax.legend(fontsize=7, loc="lower left")

    ax = axes[1]
    for m, d in models.items():
        cl = np.mean([x["shell_cl"][SHELL] for x in d["records"]], axis=0) / np.asarray(ref["shell_cl"][SHELL])
        ax.plot(ell, cl, color=colours[m], label=MODELS[m])
        cl9 = np.mean([x["shell_cl"]["9"] for x in d["records"]], axis=0) / np.asarray(ref["shell_cl"]["9"])
        ax.plot(ell, cl9, color=colours[m], ls=":")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(50, 2000)
    ax.set_ylim(0.4, 1.3)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel("shell $C_\\ell$ / reference")
    ax.set_title("(b) shell at $z = 0.13$ (solid), 0.48 (dotted)", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[2]
    for m, d in models.items():
        cl = np.mean([x["kappa"][SURVEY]["cl"] for x in d["records"]], axis=0) / np.asarray(ref["kappa"][SURVEY]["cl"])
        ax.plot(ell, cl, color=colours[m])
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(100, 2000)
    ax.set_ylim(0.6, 1.3)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$C_\ell^{\kappa\kappa}$ / reference")
    ax.set_title("(c) convergence, $z_s = 0.64$", fontsize=10)

    ax = axes[3]
    scales = np.array([2.0, 5.0, 10.0])
    for m, d in models.items():
        s3 = [np.mean([x["kappa"][SURVEY][k]["all"]["s3"] for x in d["records"]]) / ref["kappa"][SURVEY][k]["all"]["s3"] for k in SCALES]
        ax.plot(scales, s3, color=colours[m], marker="o")
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("smoothing [arcmin]")
    ax.set_ylabel("convergence skewness / reference")
    ax.set_title("(d) skewness", fontsize=10)

    ax = axes[4]
    pk_ref = np.asarray(ref["kappa"][SURVEY]["5arcmin"]["all"]["peaks"])
    for m, d in models.items():
        pk = np.mean([x["kappa"][SURVEY]["5arcmin"]["all"]["peaks"] for x in d["records"]], axis=0)
        good = (pk_ref > 20) & (nu_c > -1)
        ax.plot(nu_c[good], pk[good] / pk_ref[good], color=colours[m])
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel(r"peak height $\nu$ (5 arcmin)")
    ax.set_ylabel("peak counts / reference")
    ax.set_title("(e) peaks", fontsize=10)
    fig.tight_layout()
    out = ROOT / "docs" / "figures" / "nbody_subgrid.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
