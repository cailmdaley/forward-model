"""Plot painting wall time, memory and chunking from validation/results/bench_catalog.jsonl."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "validation" / "results"
PLOTS_DIR = ROOT / "docs" / "figures"
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))


def load_rows() -> list[dict]:
    rows = []
    for name in ("bench_catalog.jsonl",):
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
            ax.loglog(pts, ts, style, ms=6, label=label)
    ax.set_xlabel("Number of galaxies $N$")
    ax.set_ylabel("Wall time (s, 16 threads)")
    ax.set_title("Wall time, one bin, unchunked")
    ax.legend(frameon=False)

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
            ax.semilogx(pts, mems, style, ms=6, label=label)
    ax.set_xlabel("Number of galaxies $N$")
    ax.set_ylabel("Peak RSS VmHWM (GB)")
    ax.set_title("Peak memory, one bin")
    ax.legend(frameon=False)

    # Panel 3: Chunk-size trade-off at lmax=8192, N=1e8 (f32 and f64)
    ax = axes[2]
    bs_list = [8_000_000, 16_000_000, 32_000_000, None]
    short_labels = ["8M", "16M", "32M", "None"]
    all_m, all_t = [], []
    for dtype, style, color, leg_label, offsets in [
        (
            "float32",
            "o-",
            "C3",
            r"f32 ($\epsilon=10^{-5}$)",
            [(6, 5), (-22, -13), (6, -10), (-32, -13)],
        ),
        (
            "float64",
            "s--",
            "C1",
            r"f64 ($\epsilon=10^{-10}$)",
            [(-22, 6), (6, -11), (6, 4), (-32, -13)],
        ),
    ]:
        wall_vals, mem_vals, lbl_vals, off_vals = [], [], [], []
        for bs, lb, off in zip(bs_list, short_labels, offsets, strict=True):
            r = find(8192, 100_000_000, dtype, block_size=bs, nbins=1, reduced_shear=True)
            if r is not None:
                wall_vals.append(r["wall_s"])
                mem_vals.append(r["peak_rss_gb"])
                lbl_vals.append(lb)
                off_vals.append(off)
        ax.plot(mem_vals, wall_vals, style, ms=6, color=color, label=leg_label)
        for m, t, lb, off in zip(mem_vals, wall_vals, lbl_vals, off_vals, strict=True):
            ax.annotate(lb, (m, t), textcoords="offset points", xytext=off, color=color)
        all_m.extend(mem_vals)
        all_t.extend(wall_vals)
    ax.set_xlim(min(all_m) - 1.0, max(all_m) + 1.5)
    ax.set_ylim(0, max(all_t) * 1.18)
    ax.set_xlabel("Peak RSS VmHWM (GB)")
    ax.set_ylabel("Wall time (s, 16 threads)")
    ax.set_title(r"Chunking, $\ell_{\max}=8192$, $N=10^8$")
    ax.legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "paint_scaling.png")
    plt.close(fig)
    print("Saved docs/figures/paint_scaling.png")


if __name__ == "__main__":
    main()
