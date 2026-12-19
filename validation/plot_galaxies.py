"""Landscape table and figure for clustered galaxy sampling, from `validation/results/bench_galaxies.jsonl`.

Writes `validation/results/landscape/galaxies.json` (one row per code, problem and metric) and
`docs/figures/galaxies_landscape.png` (wall time, peak memory and CPU thread scaling).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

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

PROBLEMS = [
    (1024, 1e7, 512, "nside 1024\n$10^7$ gal"),
    (2048, 1e8, 1024, "nside 2048\n$10^8$ gal"),
    (4096, 1e8, 2048, "nside 4096\n$10^8$ gal"),
    (4096, 1e9, 2048, "nside 4096\n$10^9$ gal"),
    (8192, 1e9, None, "nside 8192\n$10^9$ gal"),
]


def _validation_rows() -> list[dict]:
    hw = "Narval CPU node, AMD EPYC 7532"
    rows: list[dict] = []

    p = ROOT / "validation" / "results" / "galaxies_clustering.json"
    if p.exists():
        d = json.loads(p.read_text())
        for code, key, note in (
            ("narcissus", "uniform", "uniform-in-pixel; HEALPix pixel window w_l = 0.860"),
            ("narcissus-exact", "exact", "exact sub-pixel positions via delta_alm; zero overflow warnings"),
            ("glass", "glass", "glass.positions_from_delta"),
        ):
            vals = d[key]["cross_over_b_field_ell_400_512"]
            rows.append(dict(
                stage="galaxies", code=code, version=VERSIONS[code],
                problem="6 correlated lognormal shells, nside 256, lmax 512, 10 skies",
                metric="cross-spectrum transfer ell=400-512", value=float(np.mean(vals)), units="ratio",
                hardware=hw, command="python validation/validate_galaxies.py --section clustering", note=note,
            ))

    p = ROOT / "validation" / "results" / "galaxies_wtheta.json"
    if p.exists():
        d = json.loads(p.read_text())
        for code, key in (("narcissus-exact", "exact"), ("narcissus", "uniform")):
            rows.append(dict(
                stage="galaxies", code=code, version=VERSIONS[code],
                problem="TreeCorr Landy-Szalay w(theta), nside 256 (13.74 arcmin pixel), 4 skies",
                metric="w(theta) / theory below pixel scale", value=float(d[f"{key}_over_theory_below_pixel"]),
                units="ratio", hardware=hw, command="python validation/validate_galaxies.py --section wtheta",
                note="mean ratio over separations below 13.74 arcmin",
            ))

    p = ROOT / "validation" / "results" / "galaxies_bias.json"
    if p.exists():
        d = json.loads(p.read_text())
        rows.append(dict(
            stage="galaxies", code="narcissus", version=VERSIONS["narcissus"],
            problem="Gaussian shell nside 512, quadratic+tidal bias (b1=1.4, b2=1, bs2=-1.5)",
            metric="galaxy auto-spectrum / exact theory ell=100-300",
            value=float(d["galaxies_b2+bs2"]["ell_100_300"]["measured_over_theory"]), units="ratio",
            hardware=hw, command="python validation/validate_galaxies.py --section bias",
            note=f"se = {d['galaxies_b2+bs2']['ell_100_300']['se']:.4f}",
        ))
        rows.append(dict(
            stage="galaxies", code="narcissus", version=VERSIONS["narcissus"],
            problem="Lognormal shell nside 512, log-linear bias b=1.8",
            metric="galaxy auto-spectrum / exact theory ell=100-300",
            value=float(d["galaxies_loglinear"]["ell_100_300"]["measured_over_theory"]), units="ratio",
            hardware=hw, command="python validation/validate_galaxies.py --section bias",
            note=f"se = {d['galaxies_loglinear']['ell_100_300']['se']:.4f}",
        ))

    p = ROOT / "validation" / "results" / "galaxies_rsd.json"
    if p.exists():
        d = json.loads(p.read_text())
        b0 = d["shells"]["dchi_20_mpc"]["bins"][0]
        rows.append(dict(
            stage="galaxies", code="narcissus", version=VERSIONS["narcissus"],
            problem="RSD, 144 shells (20 Mpc), nside 128, bin 0.50 < z < 0.60, 4 skies",
            metric="C_l(z_obs)/C_l(z_true) ell=20-100", value=float(b0["rsd_ratio_mock_ell_20_100"]),
            units="ratio", hardware=hw, command="python validation/validate_galaxies.py --section rsd",
            note=f"se = {b0['rsd_ratio_mock_ell_20_100_se']:.4f}; discrete-shell linear prediction {b0['rsd_ratio_shell_prediction_ell_20_100']:.4f}; CAMB continuum {b0['rsd_ratio_camb_ell_20_100']:.4f}",
        ))

    p = ROOT / "validation" / "results" / "galaxies_magnification.json"
    if p.exists():
        d = json.loads(p.read_text())
        for name, label in (
            ("deflection_and_flux", "deflection + flux cut magnification response"),
            ("flux_only", "flux-only magnification response"),
            ("deflection_only", "deflection-only magnification response"),
            ("counts_level", "counts-level mag_alpha response"),
        ):
            m = d["response"][name]
            rows.append(dict(
                stage="galaxies", code="narcissus", version=VERSIONS["narcissus"],
                problem="Per-galaxy lensing, nside 256, alpha=2.5, z_s=0.921, 3 skies, ell=20-300",
                metric=label, value=float(m["measured"]), units="C_l^{gk}/C_l^{kk}",
                hardware=hw, command="python validation/validate_galaxies.py --section magnification",
                note=f"se = {m['se']:.4f}, expected = {m['expected']:.1f}",
            ))

    p = ROOT / "validation" / "results" / "galaxies_hod.json"
    if p.exists():
        d = json.loads(p.read_text())
        rows.append(dict(
            stage="galaxies", code="narcissus", version=VERSIONS["narcissus"],
            problem="Zheng+07 HOD (Tinker08/10), 0.3 < z < 0.5, 4 skies",
            metric="one-halo spectrum / halo model ell=300-1000",
            value=float(d["one_halo_measured_over_predicted_ell_300_1000"]), units="ratio",
            hardware=hw, command="python validation/validate_galaxies.py --section hod",
            note=f"satellite fraction {d['satellite_fraction']:.3f}",
        ))
    return rows


def main():
    runs = [json.loads(l) for l in (ROOT / "validation" / "results" / "bench_galaxies.jsonl").read_text().splitlines() if l.strip()]
    rows = []
    for r in runs:
        if r["code"] == "colore":
            problem = f"full sky to z = 1.5, {r['colore_ngrid']}^3 grid, {r['ngal_total']:.0e} galaxies"
            cmd = (f"python validation/bench_galaxies.py --code colore --nside 0 --colore-ngrid {r['colore_ngrid']} "
                   f"--ngal-total {r['ngal_total']:.0e} --shells {r['shells']} --nthreads {r['nthreads']}")
        else:
            problem = f"full sky, {r['shells']} shells, nside {r['nside']}, {r['ngal_total']:.0e} galaxies (positions + true z)"
            cmd = (f"python validation/bench_galaxies.py --code {r['code']} --nside {r['nside']} --ngal-total {r['ngal_total']:.0e} "
                   f"--shells {r['shells']} --nthreads {r['nthreads']}")
        common = dict(stage="galaxies", code=r["code"], version=VERSIONS[r["code"]], problem=problem,
                      hardware=r.get("hardware", ""), command=cmd)
        if r.get("returncode", 0) != 0:
            rows.append(dict(common, metric="status", value=0.0, units="pass=1/fail=0",
                             note=f"failed with returncode {r['returncode']} (out of memory at {r['peak_rss_gb']:.1f} GB host RSS)"))
            continue
        t_note = f"{r['nthreads']} CPU threads" if r["code"] != "narcissus-gpu" else "steady-state after JIT compilation"
        if r["code"] == "flask":
            t_note += "; total including field generation and FITS write"
        elif r["code"] == "colore":
            t_note += "; total including 3D lognormal field generation and FITS write"
        rows.append(dict(common, metric="wall time", value=r["seconds"], units="s", note=t_note))
        rows.append(dict(common, metric="peak memory", value=r["peak_rss_gb"], units="GB",
                         note=f"host resident set ({r['nthreads']} threads)" + (f"; GPU peak {r['gpu_peak_gb']:.2f} GB" if r.get("gpu_peak_gb") else "")))
        if r.get("gpu_peak_gb") is not None:
            rows.append(dict(common, metric="peak GPU memory", value=r["gpu_peak_gb"], units="GB",
                             note="device bytes in use (pixel-blocked draw)"))
        if r.get("stages", {}).get("sampling_and_catalogue_s"):
            rows.append(dict(common, metric="sampling stage wall time", value=r["stages"]["sampling_and_catalogue_s"], units="s",
                             note="FLASK Poisson sampling and catalogue assembly, excluding field generation"))

    rows.extend(_validation_rows())
    out = ROOT / "validation" / "results" / "landscape"
    out.mkdir(parents=True, exist_ok=True)
    (out / "galaxies.json").write_text(json.dumps(rows, indent=2) + "\n")

    # Build lookup for the 5 benchmark configurations
    def find(code, nside, ngal, nthreads=None, ngrid=None):
        for r in runs:
            if r["code"] != code or r.get("returncode", 0) != 0:
                continue
            if abs(r["ngal_total"] - ngal) > 1:
                continue
            if code == "colore":
                if r.get("colore_ngrid") == ngrid:
                    return r
            else:
                if r["nside"] == nside and (nthreads is None or r["nthreads"] == nthreads):
                    return r
        return None

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7))
    xs = np.arange(len(PROBLEMS))
    xlabels = [p[3] for p in PROBLEMS]

    series = [
        ("narcissus-gpu", None, "narcissus (A100 GPU)", "C0", "o", "-"),
        ("narcissus", 32, "narcissus (CPU, 32 threads)", "C1", "s", "-"),
        ("narcissus-exact", 64, "narcissus exact (CPU, 64 threads)", "C2", "^", "-"),
        ("glass", 1, "GLASS (CPU, 1 thread)", "C3", "D", "--"),
        ("flask", 64, "FLASK (CPU, 64 threads)", "C4", "v", ":"),
        ("colore", 64, "CoLoRe (CPU, 64 threads, 3D grid)", "C5", "P", ":"),
    ]

    for code, nt, label, color, marker, ls in series:
        px, wt, mem = [], [], []
        for idx, (ns, ng, ngrid, _) in enumerate(PROBLEMS):
            if code == "colore" and ngrid is None:
                continue
            r = find(code, ns, ng, nthreads=nt, ngrid=ngrid)
            if r is not None:
                px.append(idx)
                wt.append(r["seconds"])
                mem.append(r["peak_rss_gb"])
        if px:
            axes[0].plot(px, wt, marker=marker, ls=ls, color=color, ms=5.5, lw=1.6, label=label)
            axes[1].plot(px, mem, marker=marker, ls=ls, color=color, ms=5.5, lw=1.6, label=label)

    # Also plot GPU device peak memory on Panel 2
    gpx, gmem = [], []
    for idx, (ns, ng, _, _) in enumerate(PROBLEMS):
        r = find("narcissus-gpu", ns, ng)
        if r is not None and r.get("gpu_peak_gb") is not None:
            gpx.append(idx)
            gmem.append(r["gpu_peak_gb"])
    axes[1].plot(gpx, gmem, marker="o", ls="--", mfc="white", color="C0", ms=5.5, lw=1.3, label="narcissus (A100 GPU VRAM)")

    # Mark CoLoRe OOM at 2048^3, 10^9
    axes[1].annotate("CoLoRe OOM at $10^9$\n(96 GB RSS)", xy=(2, 98.0), xytext=(2.4, 115.0),
                     fontsize=7.5, color="C5", ha="left", va="center",
                     arrowprops=dict(arrowstyle="->", color="C5", lw=0.9))

    for ax, ylab, title in zip(
        axes[:2],
        ("wall time [s]", "peak memory [GB]"),
        ("steady-state wall time", "peak host RSS & GPU VRAM"),
    ):
        ax.set_yscale("log")
        ax.set_xticks(xs)
        ax.set_xticklabels(xlabels, fontsize=8)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.grid(True, which="major", alpha=0.35)

    axes[0].set_ylim(0.15, 1100)
    axes[1].set_ylim(0.45, 220)

    # Shared legend above Panels 1 and 2 so no data points are obscured
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.36, 0.99),
               ncol=3, fontsize=7.6, frameon=True, framealpha=0.95)

    # Panel 3: CPU thread scaling on 2x32-core EPYC node
    threads = [1, 8, 32, 64]
    scaling_cfgs = [
        (2048, 1e8, "nside 2048, $10^8$ gal", "C0", "o"),
        (4096, 1e8, "nside 4096, $10^8$ gal", "C1", "s"),
        (4096, 1e9, "nside 4096, $10^9$ gal", "C2", "^"),
        (8192, 1e9, "nside 8192, $10^9$ gal", "C3", "D"),
    ]
    for ns, ng, lab, col, mk in scaling_cfgs:
        ts = [find("narcissus", ns, ng, nthreads=t)["seconds"] for t in threads]
        axes[2].plot(threads, ts, marker=mk, color=col, ms=5.5, lw=1.6, label=lab)
    axes[2].axvline(32, color="0.45", ls="--", lw=0.9)
    axes[2].text(30.5, 420, "1 socket\n(32 cores)", fontsize=7.5, color="0.35", ha="right", va="top")
    axes[2].set_xscale("log", base=2)
    axes[2].set_yscale("log")
    axes[2].set_xticks(threads)
    axes[2].set_xticklabels([str(t) for t in threads], fontsize=8.5)
    axes[2].set_xlabel("CPU threads (nthreads)")
    axes[2].set_ylabel("wall time [s]")
    axes[2].set_title("narcissus CPU thread scaling")
    axes[2].set_ylim(2.5, 550)
    axes[2].grid(True, which="major", alpha=0.35)
    axes[2].legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=0.9)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.85))
    fig.savefig(ROOT / "docs" / "figures" / "galaxies_landscape.png", dpi=150)


if __name__ == "__main__":
    main()
