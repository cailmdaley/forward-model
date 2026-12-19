"""Landscape figure for `narcissus.observe.selection` from `validation/results/landscape/selection.json` and the validation results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
plt.style.use(ROOT / "docs" / "assets" / "narcissus.mplstyle")


def main() -> None:
    rows = json.loads((ROOT / "validation" / "results" / "landscape" / "selection.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.3))

    # (a, b) expected pseudo-spectrum: wall time and memory against nside.
    for code, label, ls in [("narcissus.observe.selection.expected_cls", "narcissus", "-"), ("NaMaster (pymaster) MCM", "NaMaster MCM", "--")]:
        for nshell, marker in [(1, "o"), (20, "s")]:
            for ax, metric in [(axes[0], "wall time"), (axes[1], "peak memory")]:
                pts = sorted(
                    (int(r["problem"].split(",")[0].split()[1]), r["value"]) for r in rows
                    if r["code"] == code and r["metric"] == metric and f", {nshell} shell" in r["problem"]
                )
                if pts:
                    x, y = zip(*pts)
                    ax.plot(x, np.asarray(y) / (1024 if metric == "peak memory" else 1), ls=ls, marker=marker,
                            label=f"{label}, {nshell} shell{'s' if nshell > 1 else ''}")
    axes[0].set_ylabel("wall time [s]")
    axes[1].set_ylabel("peak memory [GiB]")
    for ax in axes[:2]:
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("HEALPix nside (lmax = 2 nside)")
        ax.legend(fontsize=7)

    # (c) mitigation closure: mean fractional bias of the cleaned spectrum at l < 100, with its error.
    mit = json.loads((ROOT / "validation" / "results" / "selection_mitigation.json").read_text())
    scenarios = list(mit)
    methods = ["namaster", "isd", "enet", "rf", "nn", "sysnet", "truth"]
    labels = ["NaMaster", "ISD", "ENet", "RF", "MLP", "SYSNet", "truth"]
    width = 0.8 / len(scenarios)
    for j, sc in enumerate(scenarios):
        vals = np.array([100 * mit[sc]["methods"][m]["frac_bias_ell_lt_100"] for m in methods])
        errs = np.array([100 * mit[sc]["methods"][m]["frac_bias_ell_lt_100_err"] for m in methods])
        axes[2].bar(np.arange(len(methods)) + j * width, vals, width, yerr=errs, label=sc)
    axes[2].set_yscale("symlog", linthresh=5)
    ticks = [-20, -10, -5, 0, 5, 20, 100, 300]
    axes[2].set_yticks(ticks, [str(t) for t in ticks])
    axes[2].axhline(0, color="k", lw=0.5)
    axes[2].set_xticks(np.arange(len(methods)) + 0.4 - width / 2, labels, rotation=30)
    axes[2].set_ylabel(r"bias of cleaned $C_\ell$, $\ell < 100$ [%]")
    axes[2].legend(fontsize=7, title="contamination", title_fontsize=7, loc="upper right")

    # (d) variable n(z) against CARDiAC.
    car = json.loads((ROOT / "validation" / "results" / "selection_vs_cardiac.json").read_text())
    axes[3].plot(car["ells"], 100 * np.asarray(car["cardiac_delta_over_c"]), "o-", label="CARDiAC (Limber)")
    axes[3].plot(car["ells"], 100 * np.asarray(car["narcissus_delta_over_c"]), "s--", label="narcissus expected_cls")
    axes[3].set_xscale("log")
    axes[3].set_xlabel(r"multipole $\ell$")
    axes[3].set_ylabel(r"$\Delta C_\ell / C_\ell$ from varying $n(z)$ [%]")
    axes[3].legend(fontsize=7)
    for ax, tag in zip(axes, "abcd"):
        ax.set_title(f"({tag})", loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "landscape_selection.png", dpi=130)


if __name__ == "__main__":
    main()
