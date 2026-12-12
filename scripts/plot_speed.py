"""Generate speed progression, head-to-head vs GLASS, stage-breakdown, and validation plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "docs" / "figures"
PLOTS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "figure.dpi": 160,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _load_jsonl(*names: str) -> list[dict]:
    rows = []
    for name in names:
        p = RESULTS / name
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def _dedup(rows: list[dict]) -> dict[tuple[str, int, int], dict]:
    """Index rows by (tag, nside, nthreads), keeping latest if duplicated."""
    out = {}
    for r in rows:
        out[(r["tag"], int(r["nside"]), int(r["nthreads"]))] = r
    return out


def plot_progression_1024(by_key: dict) -> None:
    """Figure 1: Step-by-step progression at nside=1024 (lmax=2048, 5 shells) at 8 and 32 threads."""
    order = [
        ("glass_1024", "GLASS (healpy, pix niter=0)"),
        ("step0_ducc41_hpx_u3", "0. Baseline: ducc0 0.41, HPX unif niter=3 (f64)"),
        ("step1_ducc42_hpx_u3", "1. ducc0 0.42 native, HPX unif niter=3 (f64)"),
        ("step2a_hpx_pix1_f64", "2a. HPX pixel niter=1 default (f64)"),
        ("step2b_hpx_pix0_f64", "2b. HPX pixel niter=0 GLASS-match (f64)"),
        ("step3c_gl125_hpx_f64", "3c. GL 1.25x -> HPX shear (f64)"),
        ("step3a_gl_to_hpx_f64", "3a. GL 1.0x -> HPX shear (f64)"),
        ("step3b_gl_to_alm_f64", "3b. GL 1.0x -> shear_alm only (f64)"),
        ("step4a_gl_to_hpx_f32", "4a. GL 1.0x -> HPX shear (f32)"),
        ("step4b_gl_to_alm_f32", "4b. GL 1.0x -> shear_alm only (f32)"),
    ]
    colors = [
        "#6e6e6e",
        "#c0392b",
        "#d35400",
        "#e67e22",
        "#f39c12",
        "#2980b9",
        "#1f77b4",
        "#17becf",
        "#27ae60",
        "#16a085",
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    y = np.arange(len(order))

    for ax, nt in zip(axes, (8, 32)):
        glass_t = by_key[("glass_1024", 1024, nt)]["t_realization_mean_s"]
        fwd_vals = []
        rng_extra = []
        for tag, _ in order:
            r = by_key[(tag, 1024, nt)]
            tf = r["t_realization_mean_s"]
            tr = r["t_realization_with_rng_mean_s"]
            fwd_vals.append(tf)
            rng_extra.append(max(0.0, tr - tf))

        ax.barh(y, fwd_vals, color=colors, height=0.66, label="Engine compute (explicit latents)")
        ax.barh(
            y,
            rng_extra,
            left=fwd_vals,
            color=colors,
            alpha=0.35,
            hatch="///",
            edgecolor="black",
            linewidth=0.4,
            height=0.66,
            label="+ JAX PRNG normal draw",
        )
        ax.axvline(glass_t, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)

        xmax = max(f + e for f, e in zip(fwd_vals, rng_extra))
        ax.set_xlim(0, xmax * 1.36)
        for i, (tf, re) in enumerate(zip(fwd_vals, rng_extra)):
            tot = tf + re
            if i == 0:
                txt = f"{tf:.2f}s (1.0x)"
            else:
                txt = f"{tf:.2f}s ({glass_t / tf:.1f}x) | +{re:.2f}s RNG"
            ax.text(tot + xmax * 0.015, i, txt, va="center", ha="left", fontsize=8.0)

        ax.set_title(f"nside = 1024, lmax = 2048, 5 shells ({nt} threads, AMD EPYC 7532)")
        ax.set_xlabel("Wall time per realization (s)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    axes[0].invert_yaxis()
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([lbl for _, lbl in order])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, bbox_to_anchor=(0.55, 0.01))
    fig.suptitle(
        "Step-by-step lightcone optimization on Narval (same node, fresh processes)",
        fontsize=12,
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 0.95])
    out = PLOTS / "speed_progression_1024.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_head_to_head(by_key: dict) -> None:
    """Figure 2: Head-to-head vs GLASS across nside=1024, 2048, 4096 (forward, grad, peak RSS)."""
    nsides = [1024, 2048, 4096]
    series = [
        ("glass", "GLASS (healpy)", "#6e6e6e", "o", "-"),
        ("hpx_pix1_f64", "narcissus HPX pix1 (f64)", "#e67e22", "s", "--"),
        ("gl_to_hpx_f64", "narcissus GL -> HPX (f64)", "#1f77b4", "^", "-"),
        ("gl_to_alm_f64", "narcissus GL -> alm (f64)", "#17becf", "v", "-"),
        ("gl_to_hpx_f32", "narcissus GL -> HPX (f32)", "#27ae60", "D", "-"),
        ("gl_to_alm_f32", "narcissus GL -> alm (f32)", "#16a085", "P", ":"),
    ]

    def _tag(prefix: str, ns: int) -> str:
        if prefix == "glass":
            return f"glass_{ns}"
        if ns == 1024:
            mapping = {
                "hpx_pix1_f64": "step2a_hpx_pix1_f64",
                "gl_to_hpx_f64": "step3a_gl_to_hpx_f64",
                "gl_to_alm_f64": "step3b_gl_to_alm_f64",
                "gl_to_hpx_f32": "step4a_gl_to_hpx_f32",
                "gl_to_alm_f32": "step4b_gl_to_alm_f32",
            }
            return mapping[prefix]
        return f"{prefix}_{ns}"

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    x = np.arange(len(nsides))

    # Top row: Forward per realization (with JAX RNG included for apples-to-apples vs GLASS!)
    for col, nt in enumerate((8, 32)):
        ax = axes[0, col]
        for pref, lbl, clr, mk, ls in series:
            ys = [by_key[(_tag(pref, ns), ns, nt)]["t_realization_with_rng_mean_s"] for ns in nsides]
            ax.plot(x, ys, marker=mk, linestyle=ls, color=clr, linewidth=2.0, markersize=6.5, label=lbl)
            if pref in ("glass", "gl_to_hpx_f64", "gl_to_alm_f32"):
                for xi, yi in zip(x, ys):
                    if pref == "glass":
                        xy_off = (0, 6)
                        va = "bottom"
                    elif pref == "gl_to_alm_f32":
                        xy_off = (0, -11)
                        va = "top"
                    else:
                        xy_off = (-8, 6) if xi > 0 else (18, 2)
                        va = "bottom"
                    ax.annotate(
                        f"{yi:.2f}s" if yi < 10 else f"{yi:.1f}s",
                        (xi, yi),
                        xytext=xy_off,
                        textcoords="offset points",
                        ha="center",
                        va=va,
                        fontsize=8,
                        color=clr,
                        fontweight="bold" if pref != "glass" else "normal",
                    )
        ax.set_yscale("log")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo * 0.65, yhi * 1.35)
        ax.set_xticks(x)
        ax.set_xticklabels([f"nside={ns}\n(lmax={2*ns})" for ns in nsides])
        ax.set_ylabel("Wall time per realization incl. RNG (s)")
        ax.set_title(f"Forward realization time ({nt} threads, incl. RNG)")
        ax.grid(True, which="both", linestyle=":", alpha=0.45)
        if col == 0:
            ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # Bottom left: Reverse-mode value_and_grad time (8 vs 32 threads)
    ax_g = axes[1, 0]
    grad_series = [
        ("hpx_pix1_f64", "HPX pix1 (f64)", "#e67e22", "s"),
        ("gl_to_hpx_f64", "GL -> HPX (f64)", "#1f77b4", "^"),
        ("gl_to_alm_f64", "GL -> alm (f64)", "#17becf", "v"),
        ("gl_to_hpx_f32", "GL -> HPX (f32)", "#27ae60", "D"),
        ("gl_to_alm_f32", "GL -> alm (f32)", "#16a085", "P"),
    ]
    for pref, lbl, clr, mk in grad_series:
        y8 = [by_key[(_tag(pref, ns), ns, 8)]["t_grad_engine_s"] for ns in nsides]
        y32 = [by_key[(_tag(pref, ns), ns, 32)]["t_grad_engine_s"] for ns in nsides]
        ax_g.plot(x, y8, marker=mk, linestyle="--", color=clr, linewidth=1.6, alpha=0.65, label=f"{lbl} (8t)")
        ax_g.plot(x, y32, marker=mk, linestyle="-", color=clr, linewidth=2.1, label=f"{lbl} (32t)")
    ax_g.set_yscale("log")
    ax_g.set_xticks(x)
    ax_g.set_xticklabels([f"nside={ns}\n(lmax={2*ns})" for ns in nsides])
    ax_g.set_ylabel("value_and_grad wall time (s)")
    ax_g.set_title("Reverse-mode engine gradient time (8 vs 32 threads)")
    ax_g.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_g.legend(loc="upper left", ncol=2, fontsize=7.5, frameon=True, framealpha=0.92)

    # Bottom right: Peak RSS (forward & grad) at 32 threads
    ax_m = axes[1, 1]
    width = 0.14
    rss_configs = [
        ("glass", "GLASS fwd", "#6e6e6e", "peak_rss_forward_mb"),
        ("hpx_pix1_f64", "HPX pix1 f64 fwd", "#e67e22", "peak_rss_forward_mb"),
        ("gl_to_hpx_f64", "GL->HPX f64 fwd", "#1f77b4", "peak_rss_forward_mb"),
        ("gl_to_hpx_f32", "GL->HPX f32 fwd", "#27ae60", "peak_rss_forward_mb"),
        ("gl_to_hpx_f64", "GL->HPX f64 grad", "#0d47a1", "peak_rss_mb"),
        ("gl_to_hpx_f32", "GL->HPX f32 grad", "#1b5e20", "peak_rss_mb"),
    ]
    for idx, (pref, lbl, clr, field) in enumerate(rss_configs):
        vals = [by_key[(_tag(pref, ns), ns, 32)][field] / 1024.0 for ns in nsides]
        pos = x + (idx - 2.5) * width
        ax_m.bar(pos, vals, width=width * 0.92, color=clr, label=lbl)
    ax_m.set_yscale("log")
    ax_m.set_xticks(x)
    ax_m.set_xticklabels([f"nside={ns}\n(lmax={2*ns})" for ns in nsides])
    ax_m.set_ylabel("Peak RSS VmHWM (GiB)")
    ax_m.set_title("Uncontaminated peak RSS (fresh processes, 32 threads)")
    ax_m.grid(axis="y", which="both", linestyle=":", alpha=0.45)
    ax_m.legend(loc="upper left", ncol=2, fontsize=7.8, frameon=True, framealpha=0.92)

    fig.suptitle(
        "Head-to-head lightcone scaling: narcissus vs GLASS (5 shells, AMD EPYC 7532)",
        fontsize=12.5,
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = PLOTS / "speed_head_to_head.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Wrote {out}")


def plot_stage_breakdown(by_key: dict) -> None:
    """Figure 3: Per-stage wall-time share of optimized GL engine (what limits speed now)."""
    rows_spec = [
        ("step3a_gl_to_hpx_f64", 1024, 8, "1024 GL->HPX f64 (8t)"),
        ("step4a_gl_to_hpx_f32", 1024, 8, "1024 GL->HPX f32 (8t)"),
        ("step3a_gl_to_hpx_f64", 1024, 32, "1024 GL->HPX f64 (32t)"),
        ("step4a_gl_to_hpx_f32", 1024, 32, "1024 GL->HPX f32 (32t)"),
        ("gl_to_hpx_f64_2048", 2048, 32, "2048 GL->HPX f64 (32t)"),
        ("gl_to_hpx_f32_2048", 2048, 32, "2048 GL->HPX f32 (32t)"),
        ("gl_to_hpx_f64_4096", 4096, 8, "4096 GL->HPX f64 (8t)"),
        ("gl_to_hpx_f64_4096", 4096, 32, "4096 GL->HPX f64 (32t)"),
        ("gl_to_hpx_f32_4096", 4096, 32, "4096 GL->HPX f32 (32t)"),
    ]
    stage_defs = [
        ("jax_rng_s", "JAX PRNG normal", "#9b59b6"),
        ("correlate_latents_s", "Correlate latents", "#34495e"),
        ("syn_and_lognormal_s", "GL shell syn + expm1 (5 shells)", "#1f77b4"),
        ("born_s", "Born convergence", "#95a5a6"),
        ("kappa_to_alm_s", "GL kappa -> alm (1-pass)", "#2ecc71"),
        ("shear_alm2map_s", "Final HEALPix spin-2 synthesis", "#e74c3c"),
    ]

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    y = np.arange(len(rows_spec))
    lefts = np.zeros(len(rows_spec))

    totals = []
    for i, (tag, ns, nt, _) in enumerate(rows_spec):
        st = by_key[(tag, ns, nt)]["stages"]
        totals.append(sum(st[k] for k, _, _ in stage_defs))

    for k, lbl, clr in stage_defs:
        fracs = []
        for i, (tag, ns, nt, _) in enumerate(rows_spec):
            st = by_key[(tag, ns, nt)]["stages"]
            fracs.append(100.0 * st[k] / totals[i])
        fracs_arr = np.array(fracs)
        ax.barh(y, fracs_arr, left=lefts, color=clr, height=0.65, label=lbl)
        for i, (f, lft) in enumerate(zip(fracs_arr, lefts)):
            if f >= 8.5:
                ax.text(lft + f / 2.0, i, f"{f:.0f}%", va="center", ha="center", color="white", fontsize=8.2, fontweight="bold")
        lefts += fracs_arr

    for i, tot in enumerate(totals):
        ax.text(101.0, i, f"{tot:.2f}s", va="center", ha="left", fontsize=8.5)

    ax.set_yticks(y)
    ax.set_yticklabels([lbl for _, _, _, lbl in rows_spec])
    ax.set_xlim(0, 110)
    ax.set_xlabel("Share of isolated stage wall time (%)")
    ax.set_title("Per-stage time share of the GL lightcone engine (all 5 shells evaluated)")
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), ncol=3, frameon=True)
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()
    out = PLOTS / "speed_stage_breakdown.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {out}")


def plot_validation_accuracy() -> None:
    """Figure 4: HEALPix kappa_to_shear accuracy vs nside + GL aliasing spectrum ratio at nside=1024."""
    val = json.loads((RESULTS / "speed_validation.json").read_text())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))

    # Left panel: kappa_to_shear RMS relative error vs exact bandlimited truth
    nsides = [64, 256, 1024]
    acc = val["kappa_to_shear_accuracy"]
    methods = [
        ("uniform_niter0", "HPX uniform niter=0 (1 SHT)", "#95a5a6", "o", ":"),
        ("pixel_niter0", "HPX pixel niter=0 / GLASS (1 SHT)", "#e74c3c", "s", "--"),
        ("uniform_niter3", "HPX uniform niter=3 (7 SHTs)", "#8e44ad", "D", "--"),
        ("pixel_niter1", "HPX pixel niter=1 default (3 SHTs)", "#e67e22", "^", "-"),
        ("pixel_niter2", "HPX pixel niter=2 (5 SHTs)", "#2980b9", "v", ":"),
        ("gl_exact_1pass", "GL exact analysis_2d (1 SHT)", "#27ae60", "*", "-"),
    ]
    for key, lbl, clr, mk, ls in methods:
        ys = [acc[str(ns)][key]["rel_rms"] for ns in nsides]
        ax1.plot(nsides, ys, marker=mk, linestyle=ls, color=clr, linewidth=2.0, markersize=7, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_xticks(nsides)
    ax1.set_xticklabels([str(ns) for ns in nsides])
    ax1.set_xlabel(r"HEALPix $N_{\rm side}$ ($\ell_{\max} = 2 N_{\rm side}$)")
    ax1.set_ylabel("Shear relative RMS error vs exact truth")
    ax1.set_title(r"$\kappa \to \gamma$ quadrature accuracy")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.legend(loc="center left", bbox_to_anchor=(0.02, 0.44), fontsize=8.0, frameon=True, framealpha=0.94)

    # Right panel: Binned C_ell^{kk} ratio vs HEALPix at nside=1024 (showing GL aliasing & oversample=1.25)
    sp = val["spectra_and_skewness"]["1024"]
    curves = sp["cl_kk_curves"]
    lmax = sp["lmax"]
    ell = np.arange(lmax + 1)
    edges = np.linspace(20, lmax + 1, 36)

    def _binned_ratio(num, den):
        cx, cy = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (ell >= lo) & (ell < hi)
            if np.any(m):
                w = 2 * ell[m] + 1
                cx.append(np.sum(w * ell[m]) / np.sum(w))
                cy.append(np.sum(w * num[m]) / np.sum(w * den[m]))
        return np.array(cx), np.array(cy)

    ref = np.array(curves["hpx_f64"])
    for key, lbl, clr, mk in [
        ("gl_f64", "GL 1.0x (f64) / HPX (f64)", "#1f77b4", "o"),
        ("gl125_f64", "GL 1.25x (f64) / HPX (f64)", "#27ae60", "^"),
        ("gl_f32", "GL 1.0x (f32) / HPX (f64)", "#e67e22", "x"),
    ]:
        cx, cy = _binned_ratio(np.array(curves[key]), ref)
        ax2.plot(cx, (cy - 1.0) * 100.0, marker=mk, markersize=4.5, linewidth=1.7, color=clr, label=lbl)
    ax2.axhline(0.0, color="#444444", linestyle="--", linewidth=1.0)
    ax2.axhspan(-0.1, 0.1, color="#27ae60", alpha=0.08, label="±0.1% band")
    ax2.set_xlabel(r"Multipole $\ell$")
    ax2.set_ylabel(r"Relative $C_\ell^{\kappa\kappa}$ difference vs HEALPix (%)")
    ax2.set_title(r"Born $\kappa$ spectrum parity & lognormal aliasing ($N_{\rm side}=1024, \ell_{\max}=2048$)")
    ax2.set_xlim(0, lmax)
    ax2.grid(True, linestyle=":", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92)

    fig.tight_layout()
    out = PLOTS / "speed_validation_accuracy.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print(f"Wrote {out}")


def main():
    rows = _load_jsonl(
        "bench_speed_1024_2048.jsonl",
        "bench_speed_4096.jsonl",
        "bench_speed_4096_nt8_rest.jsonl",
        "bench_speed_4096_nt32.jsonl",
    )
    by_key = _dedup(rows)
    print(f"Loaded {len(by_key)} unique benchmark configurations.")
    plot_progression_1024(by_key)
    plot_head_to_head(by_key)
    plot_stage_breakdown(by_key)
    plot_validation_accuracy()


if __name__ == "__main__":
    main()
