"""Plot scaling and chunking benchmark results from paint_bench*.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "docs" / "figures"


def load_rows() -> list[dict]:
    rows = []
    for name in ("bench_catalog.jsonl", "bench_catalog_extra.jsonl"):
        p = RESULTS_DIR / name
        if p.exists():
            for line in p.read_text().splitlines():
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def main():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = load_rows()

    def find(lmax, npts, dtype, block_size=None, nbins=1, reduced_shear=True):
        for r in rows:
            if (
                r["lmax"] == lmax
                and r["npts"] == npts
                and r["dtype"] == dtype
                and r["block_size"] == block_size
                and r["nbins"] == nbins
                and r["reduced_shear"] == reduced_shear
            ):
                return r
        return None

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))

    # Panel 1: Wall time vs N (unchunked, reduced_shear=True, 16 threads)
    ax = axes[0]
    ns = [1_000_000, 10_000_000, 100_000_000]
    for lmax, dtype, style, label in [
        (2048, "float64", "o-", r"$\ell_{\max}=2048$ (f64, $\epsilon=10^{-10}$)"),
        (8192, "float64", "s-", r"$\ell_{\max}=8192$ (f64, $\epsilon=10^{-10}$)"),
        (8192, "float32", "^--", r"$\ell_{\max}=8192$ (f32, $\epsilon=10^{-5}$)"),
    ]:
        pts, ts = [], []
        for n in ns:
            r = find(lmax, n, dtype, block_size=None, nbins=1, reduced_shear=True)
            if r is not None:
                pts.append(n)
                ts.append(r["wall_s"])
        if pts:
            ax.loglog(pts, ts, style, lw=2, ms=6, label=label)
    ax.set_xlabel("Number of galaxies $N$")
    ax.set_ylabel("Wall time (s, 16 threads)")
    ax.set_title("Single-bin painting (kappa + gamma, unchunked)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    # Panel 2: Peak RSS vs N
    ax = axes[1]
    for lmax, dtype, style, label in [
        (2048, "float64", "o-", r"$\ell_{\max}=2048$ (f64)"),
        (8192, "float64", "s-", r"$\ell_{\max}=8192$ (f64)"),
        (8192, "float32", "^--", r"$\ell_{\max}=8192$ (f32)"),
    ]:
        pts, mems = [], []
        for n in ns:
            r = find(lmax, n, dtype, block_size=None, nbins=1, reduced_shear=True)
            if r is not None:
                pts.append(n)
                mems.append(r["peak_rss_gb"])
        if pts:
            ax.semilogx(pts, mems, style, lw=2, ms=6, label=label)
    ax.set_xlabel("Number of galaxies $N$")
    ax.set_ylabel("Peak RSS VmHWM (GB)")
    ax.set_title("Peak memory (16 threads, single bin)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=False, fontsize=8)

    # Panel 3: Chunk-size Pareto frontier at lmax=8192, N=1e8, float32
    ax = axes[2]
    bs_list = [8_000_000, 16_000_000, 32_000_000, None]
    labels = ["8M\n(13 calls)", "16M\n(7 calls)", "32M\n(4 calls)", "None\n(1 call)"]
    wall_vals, mem_vals, lbl_vals = [], [], []
    for bs, lb in zip(bs_list, labels, strict=True):
        r = find(8192, 100_000_000, "float32", block_size=bs, nbins=1, reduced_shear=True)
        if r is not None:
            wall_vals.append(r["wall_s"])
            mem_vals.append(r["peak_rss_gb"])
            lbl_vals.append(lb)
    ax.plot(mem_vals, wall_vals, "o-", lw=2, ms=7, color="C3")
    offsets = [(8, -14), (8, -6), (8, 4), (-52, 8)]
    for m, t, lb, off in zip(mem_vals, wall_vals, lbl_vals, offsets, strict=True):
        ax.annotate(lb, (m, t), textcoords="offset points", xytext=off, fontsize=8)
    ax.set_xlim(min(mem_vals) - 0.25, max(mem_vals) + 0.35)
    ax.set_ylim(0, max(wall_vals) * 1.12)
    ax.set_xlabel("Peak RSS VmHWM (GB)")
    ax.set_ylabel("Wall time (s, 16 threads)")
    ax.set_title(r"Chunking trade-off ($\ell_{\max}=8192$, $N=10^8$, f32)", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "paint_scaling.png", dpi=160)
    plt.close(fig)
    print("Saved docs/figures/paint_scaling.png")


if __name__ == "__main__":
    main()
