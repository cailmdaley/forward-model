"""Consolidate scaling benchmark JSONL files and generate plots for docs/scaling.md."""

from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/project/def-waerbeke/cdaley/forward-model-scale")
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_all() -> dict:
    # Load in chronological order so follow-up / final runs supersede earlier buggy ones
    # (specifically hp_map2alm_s0_pix3 at nside 2048/4096 and fixed ckpt_stream/f32 grad runs)
    order = [
        RESULTS_DIR / "scale_base.jsonl",
        RESULTS_DIR / "scale_8192.jsonl",
        RESULTS_DIR / "scale_grad_hi.jsonl",
        RESULTS_DIR / "scale_followup_base.jsonl",
        RESULTS_DIR / "scale_followup_8192.jsonl",
        RESULTS_DIR / "scale_final_base.jsonl",
        RESULTS_DIR / "scale_final_8192.jsonl",
    ]
    raw = {}
    overhead = {}
    stages = {}
    grad = {}

    for fn in order:
        if not fn.exists():
            continue
        for line in fn.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("status", "ok") != "ok":
                continue
            b = r.get("bench")
            if b == "raw":
                raw[(r["nside"], r["lmax"], r["nthreads"], r["op"])] = r
            elif b == "jaxbind_overhead":
                overhead[(r["nside"], r["lmax"], r["nthreads"])] = r
            elif b == "stages":
                stages[(r["code"], r["nside"], r["lmax"], r["nthreads"])] = r
            elif b == "grad":
                grad[(r["mode"], r["nside"], r["lmax"], r["nshells"], r["nthreads"])] = r

    return {"raw": raw, "overhead": overhead, "stages": stages, "grad": grad}


def make_plot_sht_and_threads(data: dict) -> None:
    raw = data["raw"]
    stages = data["stages"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Left panel: Raw SHT times at 64 threads vs nside (lmax = 2*nside)
    nsides = [1024, 2048, 4096, 8192]
    x = np.arange(len(nsides))

    series = [
        ("healpy alm2map (s=0)", "hp_alm2map_s0", "#1f77b4", "--", "o"),
        ("ducc0 synthesis (s=0)", "ducc_syn_s0", "#1f77b4", "-", "s"),
        ("narcissus/jaxbind alm2map (s=0)", "jax_alm2map_s0", "#1f77b4", ":", "^"),
        ("healpy alm2map_spin (s=2)", "hp_alm2map_s2", "#d62728", "--", "o"),
        ("ducc0 synthesis (s=2)", "ducc_syn_s2", "#d62728", "-", "s"),
        ("healpy map2alm unif (s=0, iter=3)", "hp_map2alm_s0_unif3", "#2ca02c", "--", "o"),
        ("narcissus map2alm unif (s=0, niter=3)", "jax_map2alm_s0_unif3", "#2ca02c", "-", "^"),
    ]
    for label, op, color, ls, marker in series:
        ys = [raw[(ns, 2 * ns, 64, op)]["mean_s"] for ns in nsides]
        ax1.plot(nsides, ys, label=label, color=color, ls=ls, marker=marker, lw=1.9, ms=6)

    # Also plot healpy pixwin iter=0 (GLASS default) for nside <= 4096
    ns_pix = [1024, 2048, 4096]
    ys_pix = [raw[(ns, 2 * ns, 64, "hp_map2alm_s0_pix3")]["mean_s"] for ns in ns_pix]
    ax1.plot(ns_pix, ys_pix, label="healpy map2alm pix-wt (s=0, iter=0)", color="#9467bd", ls="-.", marker="D", lw=1.9, ms=6)

    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(nsides)
    ax1.set_xticklabels([str(n) for n in nsides])
    ax1.set_xlabel("HEALPix $N_{\\mathrm{side}}$ ($\\ell_{\\max} = 2 N_{\\mathrm{side}}$)", fontsize=11)
    ax1.set_ylabel("Wall time per transform [s] (64 threads, Rome)", fontsize=11)
    ax1.set_title("Isolated SHTs: healpy (libsharp2) vs ducc0 vs jaxbind", fontsize=11.5)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=8.2, loc="upper left", frameon=True, framealpha=0.92)

    # Right panel: Thread scaling of 5-shell realization (GLASS vs narcissus)
    threads = [8, 32, 64]
    colors = {1024: "#1f77b4", 2048: "#ff7f0e", 4096: "#2ca02c", 8192: "#d62728"}
    for ns in nsides:
        lmax = 2 * ns
        g_t = [stages[("glass", ns, lmax, nt)]["e2e_s"] for nt in threads]
        f_t = [stages[("narcissus", ns, lmax, nt)]["e2e_s"] for nt in threads]
        ax2.plot(threads, g_t, color=colors[ns], ls="--", marker="o", lw=1.9, ms=6,
                 label=f"GLASS $N_{{side}}={ns}$")
        ax2.plot(threads, f_t, color=colors[ns], ls="-", marker="s", lw=2.1, ms=6,
                 label=f"narcissus $N_{{side}}={ns}$")
        # Annotate 64-thread speedup to the right of x=64
        sp = g_t[-1] / f_t[-1]
        ax2.annotate(f"{sp:.2f}×", xy=(64, f_t[-1]), xytext=(68, f_t[-1]),
                     va="center", color=colors[ns], fontsize=8.8, fontweight="bold")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(threads)
    ax2.set_xticklabels([str(t) for t in threads])
    ax2.set_xlim(7, 92)
    ax2.set_xlabel("Threads (AMD EPYC 7532 Rome)", fontsize=11)
    ax2.set_ylabel("5-shell realization wall time [s]", fontsize=11)
    ax2.set_title("End-to-End Realization Thread Scaling (5 shells, $n_{\\mathrm{corr}}=3$)", fontsize=11.5)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=7.8, ncol=2, loc="lower left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = PLOTS_DIR / "scaling_sht_and_threads.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def make_plot_stage_breakdown(data: dict) -> None:
    stages = data["stages"]
    configs = [
        (1024, 2048, "1024\n($\\ell_{\\max}=2048$)"),
        (2048, 4096, "2048\n($\\ell_{\\max}=4096$)"),
        (4096, 8192, "4096\n($\\ell_{\\max}=8192$)"),
        (8192, 8192, "8192\n($\\ell_{\\max}=8192$)"),
        (8192, 16384, "8192\n($\\ell_{\\max}=16384$)"),
    ]
    stage_keys = [
        ("alm_gen_corr_s", "alm gen + corr (non-SHT)", "#4c72b0"),
        ("lognormal_s", "lognormal expm1 (non-SHT)", "#dd8452"),
        ("born_s", "Born recurrence (non-SHT)", "#55a868"),
        ("synthesis_s", "5× spin-0 synthesis (SHT)", "#c44e52"),
        ("kappa_to_shear_s", "$\\kappa \\to \\gamma$ (SHT)", "#8172b3"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), dpi=180)
    x = np.arange(len(configs))
    w = 0.36

    # Left: Fractional stacked bars at 64 threads
    for idx_c, code in enumerate(["glass", "narcissus"]):
        offset = -w / 2 if code == "glass" else w / 2
        bottom = np.zeros(len(configs))
        totals = np.array([
            sum(stages[(code, ns, lmax, 64)][k] for k, _, _ in stage_keys)
            for ns, lmax, _ in configs
        ])
        for k, label, color in stage_keys:
            vals = np.array([stages[(code, ns, lmax, 64)][k] for ns, lmax, _ in configs]) / totals * 100.0
            ax1.bar(
                x + offset, vals, w, bottom=bottom, color=color,
                edgecolor="white" if code == "glass" else "black",
                linewidth=0.6 if code == "glass" else 0.9,
                hatch="//" if code == "glass" else "",
                label=label if idx_c == 1 else None,
            )
            bottom += vals
        # Label G / F above bars
        for xi in x:
            ax1.text(xi + offset, 101.5, "G" if code == "glass" else "F",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([c[2] for c in configs], fontsize=9.2)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Share of realization time [%] (64 threads)", fontsize=11)
    ax1.set_title("Where the Time Goes: G = GLASS (hatched) vs F = narcissus (solid)", fontsize=11, pad=44)
    ax1.grid(True, axis="y", alpha=0.25)
    ax1.legend(fontsize=8.0, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=True, framealpha=0.95)

    # Right: Absolute wall time (e2e) at 64 threads, SHT vs Non-SHT
    g_sht, g_non, f_sht, f_non = [], [], [], []
    for ns, lmax, _ in configs:
        rg = stages[("glass", ns, lmax, 64)]
        rf = stages[("narcissus", ns, lmax, 64)]
        g_sht.append(rg["synthesis_s"] + rg["kappa_to_shear_s"])
        g_non.append(rg["alm_gen_corr_s"] + rg["lognormal_s"] + rg["born_s"])
        # For narcissus, use e2e_s for total, split by stage ratio (JIT fuses lognormal+born)
        f_sum = rf["synthesis_s"] + rf["kappa_to_shear_s"] + rf["alm_gen_corr_s"] + rf["lognormal_s"] + rf["born_s"]
        f_sht_frac = (rf["synthesis_s"] + rf["kappa_to_shear_s"]) / f_sum
        f_sht.append(rf["e2e_s"] * f_sht_frac)
        f_non.append(rf["e2e_s"] * (1.0 - f_sht_frac))

    ax2.bar(x - w / 2, g_non, w, color="#dd8452", hatch="//", edgecolor="white", label="GLASS non-SHT (NumPy)")
    ax2.bar(x - w / 2, g_sht, w, bottom=g_non, color="#8172b3", hatch="//", edgecolor="white", label="GLASS SHT (healpy)")
    ax2.bar(x + w / 2, f_non, w, color="#dd8452", edgecolor="black", lw=0.8, label="narcissus non-SHT (XLA)")
    ax2.bar(x + w / 2, f_sht, w, bottom=f_non, color="#8172b3", edgecolor="black", lw=0.8, label="narcissus SHT (ducc0/jaxbind)")

    for i, (ns, lmax, _) in enumerate(configs):
        tg = stages[("glass", ns, lmax, 64)]["e2e_s"]
        tf = stages[("narcissus", ns, lmax, 64)]["e2e_s"]
        ax2.text(x[i] - w / 2, tg * 1.12, f"{tg:.1f}s", ha="center", va="bottom", fontsize=8.0)
        ax2.text(x[i] + w / 2, tf * 1.12, f"{tf:.1f}s", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.set_yscale("log")
    ax2.set_ylim(0.3, 450)
    ax2.set_xticks(x)
    ax2.set_xticklabels([c[2] for c in configs], fontsize=9.2)
    ax2.set_ylabel("5-shell realization wall time [s] (64 threads)", fontsize=11)
    ax2.set_title("Absolute Time: SHT vs Non-SHT (64 threads)", fontsize=11)
    ax2.grid(True, axis="y", which="both", alpha=0.25)
    ax2.legend(fontsize=8.3, loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = PLOTS_DIR / "scaling_stage_breakdown.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def make_plot_grad_memory(data: dict) -> None:
    grad = data["grad"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=180)

    # Left: Reverse-mode peak RSS vs shell count S at nside=4096 and 8192
    # Plot measured points + linear trend for ckpt_stream
    # nside=4096, lmax=8192
    s_std_4096 = [5, 20]
    m_std_4096 = [grad[("standard_f64", 4096, 8192, s, 64)]["rss_vg_mb"] / 1024.0 for s in s_std_4096]
    ax1.plot(s_std_4096, m_std_4096, "o--", color="#d62728", lw=2.0, ms=7,
             label="standard f64, $N_{\\mathrm{side}}=4096$ (OOM 6.55 TB @ S=50)")
    ax1.scatter([50], [6552.0], marker="x", s=80, color="#d62728", zorder=5)

    s_ck_4096 = [5, 20]
    m_ck64_4096 = [grad[("ckpt_stream_f64", 4096, 8192, s, 64)]["rss_vg_mb"] / 1024.0 for s in s_ck_4096]
    m_ck32_4096 = [grad[("ckpt_stream_f32", 4096, 8192, s, 64)]["rss_vg_mb"] / 1024.0 for s in s_ck_4096]
    # Extrapolate S=50 linearly from S=5, 20
    slope64_4 = (m_ck64_4096[1] - m_ck64_4096[0]) / 15.0
    ext64_4 = m_ck64_4096[0] + slope64_4 * 45.0
    slope32_4 = (m_ck32_4096[1] - m_ck32_4096[0]) / 15.0
    ext32_4 = m_ck32_4096[0] + slope32_4 * 45.0

    ax1.plot([20, 50], [m_ck64_4096[1], ext64_4], ":", color="#1f77b4", lw=1.5)
    ax1.scatter([50], [ext64_4], marker="s", s=45, facecolors="white", edgecolors="#1f77b4", lw=1.5, zorder=5)
    ax1.plot(s_ck_4096, m_ck64_4096, "s-", color="#1f77b4", lw=2.0, ms=7, label="ckpt+stream f64, $N_{\\mathrm{side}}=4096$")

    ax1.plot([20, 50], [m_ck32_4096[1], ext32_4], ":", color="#2ca02c", lw=1.5)
    ax1.scatter([50], [ext32_4], marker="^", s=45, facecolors="white", edgecolors="#2ca02c", lw=1.5, zorder=5)
    ax1.plot(s_ck_4096, m_ck32_4096, "^-", color="#2ca02c", lw=2.0, ms=7, label="ckpt+stream f32, $N_{\\mathrm{side}}=4096$")

    # nside=8192, lmax=16384
    m_std_8192_5 = grad[("standard_f64", 8192, 16384, 5, 64)]["rss_vg_mb"] / 1024.0
    ax1.plot([5, 20], [m_std_8192_5, 4039.0], "D--", color="#ff7f0e", lw=1.8, ms=7,
             label="standard f64, $N_{\\mathrm{side}}=8192$ (OOM 4.04 TB @ S=20)")
    ax1.scatter([20], [4039.0], marker="x", s=80, color="#ff7f0e", zorder=5)

    m_ck64_8192 = [grad[("ckpt_stream_f64", 8192, 16384, s, 64)]["rss_vg_mb"] / 1024.0 for s in [5, 20]]
    slope64_8 = (m_ck64_8192[1] - m_ck64_8192[0]) / 15.0
    ext64_8 = m_ck64_8192[0] + slope64_8 * 45.0
    ax1.plot([20, 50], [m_ck64_8192[1], ext64_8], ":", color="#9467bd", lw=1.5)
    ax1.scatter([50], [ext64_8], marker="s", s=45, facecolors="white", edgecolors="#9467bd", lw=1.5, zorder=5)
    ax1.plot([5, 20], m_ck64_8192, "s-", color="#9467bd", lw=2.1, ms=7, label="ckpt+stream f64, $N_{\\mathrm{side}}=8192$")

    m_ck32_8192_5 = grad[("ckpt_stream_f32", 8192, 16384, 5, 64)]["rss_vg_mb"] / 1024.0
    ax1.scatter([5], [m_ck32_8192_5], marker="^", s=65, color="#8c564b", label="ckpt+stream f32, $N_{\\mathrm{side}}=8192$ (S=5: 52 GiB)")

    ax1.axhline(249, color="gray", ls="--", lw=1.2)
    ax1.text(51, 265, "Narval std node (249 GiB)", ha="right", va="bottom", fontsize=8.2, color="gray")
    ax1.axhline(2000, color="black", ls=":", lw=1.2)
    ax1.text(51, 2120, "Narval cpularge (2 TiB)", ha="right", va="bottom", fontsize=8.2, color="black")

    ax1.set_yscale("log")
    ax1.set_xticks([5, 20, 50])
    ax1.set_xlim(2, 54)
    ax1.set_ylim(10, 12000)
    ax1.set_xlabel("Number of shells $S$ ($n_{\\mathrm{corr}}=3$, 64 threads)", fontsize=11)
    ax1.set_ylabel("Reverse-mode (value_and_grad) peak RSS [GiB]", fontsize=11)
    ax1.set_title("Reverse-Mode Peak Memory: $O(S^2)$ Bug vs Checkpointed Streaming", fontsize=11)
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(fontsize=7.6, loc="lower right", frameon=True, framealpha=0.92)

    # Right: Forward vs value_and_grad wall time across nside (S=5, 64 threads)
    nsides = [1024, 2048, 4096, 8192]
    t_fwd_std = [grad[("standard_f64", ns, 2 * ns, 5, 64)]["t_fwd_s"] for ns in nsides]
    t_vg_std = [grad[("standard_f64", ns, 2 * ns, 5, 64)]["t_vg_s"] for ns in nsides]
    t_vg_ck64 = [grad[("ckpt_stream_f64", ns, 2 * ns, 5, 64)]["t_vg_s"] for ns in nsides]
    t_vg_ck32 = [grad[("ckpt_stream_f32", ns, 2 * ns, 5, 64)]["t_vg_s"] for ns in nsides]

    ax2.plot(nsides, t_fwd_std, "o-", color="#1f77b4", lw=2.0, ms=7, label="Forward (standard f64)")
    ax2.plot(nsides, t_vg_std, "s--", color="#d62728", lw=2.0, ms=7, label="value_and_grad (standard f64)")
    ax2.plot(nsides, t_vg_ck64, "D-", color="#9467bd", lw=2.0, ms=6, label="value_and_grad (ckpt+stream f64)")
    ax2.plot(nsides, t_vg_ck32, "^-", color="#2ca02c", lw=2.0, ms=7, label="value_and_grad (ckpt+stream f32)")

    for ns, tf, tv in zip(nsides, t_fwd_std, t_vg_std):
        ax2.annotate(f"{tv/tf:.2f}×", xy=(ns, tv), xytext=(ns * 0.85, tv * 1.25),
                     color="#d62728", fontsize=8.8, fontweight="bold")

    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(nsides)
    ax2.set_xticklabels([str(n) for n in nsides])
    ax2.set_xlabel("HEALPix $N_{\\mathrm{side}}$ ($\\ell_{\\max} = 2 N_{\\mathrm{side}}$, $S=5$ shells)", fontsize=11)
    ax2.set_ylabel("Wall time [s] (64 threads, Rome)", fontsize=11)
    ax2.set_title("Forward vs Reverse-Mode Time ($S=5$, 64 threads)", fontsize=11)
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(fontsize=8.3, loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = PLOTS_DIR / "scaling_grad_memory.png"
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    data = load_all()
    make_plot_sht_and_threads(data)
    make_plot_stage_breakdown(data)
    make_plot_grad_memory(data)

    # Save consolidated JSON
    out_json = RESULTS_DIR / "scaling_summary.json"
    serial = {
        "raw": list(data["raw"].values()),
        "jaxbind_overhead": list(data["overhead"].values()),
        "stages": list(data["stages"].values()),
        "grad": list(data["grad"].values()),
    }
    out_json.write_text(json.dumps(serial, indent=2))
    print(f"Wrote {out_json} ({sum(len(v) for v in serial.values())} records)")


if __name__ == "__main__":
    main()
