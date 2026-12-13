"""Landscape table and figure for clustered galaxy sampling, from `results/bench_galaxies.jsonl`.

Writes `results/landscape/galaxies.json` (one row per code, problem and metric) and
`docs/figures/galaxies_landscape.png` (wall time and peak memory against the number of
galaxies drawn).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

VERSIONS = {
    "narcissus": "galaxies branch",
    "narcissus-exact": "galaxies branch",
    "narcissus-gpu": "galaxies branch",
    "glass": "2026.5",
    "flask": "git 5245d15",
    "colore": "git 7dc1ac8",
}
LABELS = {
    "narcissus": "narcissus (CPU)",
    "narcissus-exact": "narcissus, exact positions (CPU)",
    "narcissus-gpu": "narcissus (GPU)",
    "glass": "GLASS",
    "flask": "FLASK",
    "colore": "CoLoRe",
}


def main():
    runs = [json.loads(l) for l in (ROOT / "results" / "bench_galaxies.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for r in runs:
        problem = f"full sky, {r['shells']} shells, nside {r['nside']}, {r['ngal_total']:.0e} galaxies (positions + true z)"
        if r["code"] == "colore":
            problem = f"full sky to z = 1.5, {r['colore_ngrid']}^3 grid, {r['ngal_total']:.0e} galaxies"
        cmd = (f"python scripts/bench_galaxies.py --code {r['code']} --nside {r['nside']} --ngal-total {r['ngal_total']:.0e} "
               f"--shells {r['shells']} --nthreads {r['nthreads']}")
        common = dict(stage="galaxies", code=r["code"], version=VERSIONS[r["code"]], problem=problem,
                      hardware=r.get("hardware", ""), command=cmd)
        rows.append(dict(common, metric="wall time", value=r["seconds"], units="s", note=r.get("note", "")))
        rows.append(dict(common, metric="peak memory", value=r["peak_rss_gb"], units="GB",
                         note="host resident set" + (f"; GPU peak {r['gpu_peak_gb']:.2f} GB" if r.get("gpu_peak_gb") else "")))
        if r.get("stages", {}).get("sampling_and_catalogue_s"):
            rows.append(dict(common, metric="sampling stage wall time", value=r["stages"]["sampling_and_catalogue_s"], units="s",
                             note="FLASK Poisson sampling and catalogue assembly, excluding field generation"))
    out = ROOT / "results" / "landscape"
    out.mkdir(parents=True, exist_ok=True)
    (out / "galaxies.json").write_text(json.dumps(rows, indent=2) + "\n")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, code in enumerate(LABELS):
        sel = sorted((r for r in runs if r["code"] == code and r["nthreads"] == max(x["nthreads"] for x in runs if x["code"] == code)),
                     key=lambda r: r["ngal_total"])
        if not sel:
            continue
        n = [r["ngal_total"] for r in sel]
        axes[0].plot(n, [r["seconds"] for r in sel], "o-", color=f"C{i}", label=LABELS[code])
        axes[1].plot(n, [r["peak_rss_gb"] for r in sel], "o-", color=f"C{i}", label=LABELS[code])
    for ax, lab in zip(axes, ("wall time [s]", "peak host memory [GB]")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("galaxies drawn")
        ax.set_ylabel(lab)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "galaxies_landscape.png", dpi=150)


if __name__ == "__main__":
    main()
