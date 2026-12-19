"""Assemble validation/results/landscape/population.json and plot docs/figures/population_landscape.png.

Reads the benchmark JSONs produced by ``validation/bench_population.py`` and
``validation/bench_population_competitors.py`` together with the UNIONS DR6 fidelity
comparison from ``validation/validate_population.py --part compare``.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = Path(os.environ.get("SCRATCH", "/scratch/cdaley"))
COMP = SCRATCH / "narcissus-campaign" / "population" / "competitors"
WORK = SCRATCH / "narcissus-campaign" / "population" / "work"
OUT_JSON = ROOT / "validation" / "results" / "landscape" / "population.json"
OUT_FIG = ROOT / "docs" / "figures" / "population_landscape.png"

BENCH_FILES = [
    COMP / "narcissus_1deg2.json",
    COMP / "narcissus_10deg2.json",
    COMP / "narcissus_1deg2_gpu.json",
    COMP / "narcissus_10deg2_gpu.json",
    COMP / "galsbi_1deg2.json",
    COMP / "galsbi_10deg2.json",
    COMP / "skypy_1deg2.json",
    COMP / "skypy_10deg2.json",
    COMP / "dsps_gpu" / "dsps_1deg2.json",
    COMP / "dsps_gpu" / "dsps_10deg2.json",
    COMP / "photerr_1deg2.json",
    COMP / "pzflow_1deg2.json",
    COMP / "popcosmos_1deg2.json",
    COMP / "popcosmos_10deg2.json",
]


def _load_metric(path: Path, metric: str) -> float:
    for row in json.loads(path.read_text()):
        if row["metric"] == metric:
            return float(row["value"])
    raise KeyError(f"{metric} not in {path}")


def main() -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in BENCH_FILES:
        rows.extend(json.loads(path.read_text()))

    compare = json.loads((WORK / "compare.json").read_text())
    code_map = {
        "narcissus (tuned)": ("narcissus", "narcissus.galaxies.population 0.1.0 (UNIONS-tuned)"),
        "narcissus (initial)": ("narcissus-initial", "narcissus.galaxies.population 0.1.0 (GalSBI-based initial)"),
        "GalSBI": ("galsbi", "galsbi 0.3.0"),
        "SkyPy": ("skypy", "skypy 0.5.5"),
        "Diffsky": ("dsps", "diffsky 0.4.0, dsps 0.4.8"),
        "pop-cosmos": ("popcosmos", "pop-cosmos Thorp+25"),
    }
    for label, metrics in compare.items():
        code, version = code_map[label]
        for k, v in metrics.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                units = "ratio" if "ratio" in k else "total_variation"
                rows.append({
                    "stage": "population",
                    "code": code,
                    "version": version,
                    "problem": "UNIONS DR6 ugriz extended galaxies, 18 < r < 24.5, matched GAaP noise",
                    "metric": k,
                    "value": float(v),
                    "units": units,
                    "hardware": "Narval CPU (4 cores)",
                    "command": "python validation/validate_population.py --part compare",
                    "note": f"fidelity against 190.1 deg^2 UNIONS DR6 ({label})",
                })

    OUT_JSON.write_text(json.dumps(rows, indent=1))
    print(f"Wrote {len(rows)} rows to {OUT_JSON}", flush=True)

    plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Steady-state throughput (galaxies/s with r < 24.5, 10 deg^2)
    speed_entries = [
        ("narcissus (A100 GPU)", COMP / "narcissus_10deg2_gpu.json", "#008c99"),
        ("SkyPy (4 CPUs)", COMP / "skypy_10deg2.json", "#5b6470"),
        ("narcissus (4 CPUs)", COMP / "narcissus_10deg2.json", "#d2691e"),
        ("Diffsky+DSPS (A100 GPU)", COMP / "dsps_gpu" / "dsps_10deg2.json", "#3f4a9a"),
        ("GalSBI (CPU, 1 thread)", COMP / "galsbi_10deg2.json", "#9a3466"),
        ("pop-cosmos (4 CPUs)", COMP / "popcosmos_10deg2.json", "#b0850a"),
    ]
    labels = [e[0] for e in speed_entries]
    rates = [_load_metric(e[1], "galaxies_per_second") for e in speed_entries]
    walls = [_load_metric(e[1], "wall_time") for e in speed_entries]
    colours = [e[2] for e in speed_entries]

    y = np.arange(len(labels))
    bars = ax1.barh(y, rates, color=colours, height=0.62)
    ax1.set_xscale("log")
    ax1.set_yticks(y, labels)
    ax1.invert_yaxis()
    ax1.set_xlabel(r"Throughput [selected galaxies s$^{-1}$, $r < 24.5$, 10 deg$^2$]")
    ax1.set_title("Steady-state generation speed")
    ax1.set_xlim(15, 2.5e6)
    for bar, rate, wall in zip(bars, rates, walls):
        rate_str = f"{rate/1e3:.1f}k/s" if rate >= 1000 else f"{rate:.0f}/s"
        ax1.text(
            rate * 1.25, bar.get_y() + bar.get_height() / 2,
            f"{rate_str} ({wall:.1f} s)", va="center", ha="left", fontsize=8.5,
        )

    # Panel B: Fidelity against UNIONS DR6 (Total Variation distance, lower is better)
    fid_models = [
        ("narcissus (tuned)", "#008c99"),
        ("GalSBI", "#9a3466"),
        ("SkyPy", "#5b6470"),
        ("Diffsky", "#3f4a9a"),
        ("pop-cosmos", "#b0850a"),
    ]
    fid_metrics = [
        ("ext_r_gr_total_variation", r"$(r, g-r)$"),
        ("ext_gr_ug_total_variation", r"$(g-r, u-g)$"),
        ("ext_gr_ri_total_variation", r"$(g-r, r-i)$"),
        ("ext_ri_iz_total_variation", r"$(r-i, i-z)$"),
    ]
    x = np.arange(len(fid_metrics))
    width = 0.155
    for j, (mname, col) in enumerate(fid_models):
        vals = [compare[mname][mkey] for mkey, _ in fid_metrics]
        offset = (j - (len(fid_models) - 1) / 2) * width
        ax2.bar(x + offset, vals, width=width * 0.92, label=mname, color=col)
    ax2.set_xticks(x, [lab for _, lab in fid_metrics])
    ax2.set_ylabel("Total variation distance to UNIONS DR6 (lower is better)")
    ax2.set_title("Photometric colour fidelity (18 < r < 24.5)")
    ax2.set_ylim(0.0, 0.48)
    ax2.legend(ncol=2, loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(OUT_FIG)
    plt.close(fig)
    print(f"Saved {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
