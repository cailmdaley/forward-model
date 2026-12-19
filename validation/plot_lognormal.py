"""Collect the lightcone-engine landscape into `validation/results/landscape/engine.json` and plot it.

Reads the rows written by `bench_speed.sh field_*`, `bench_speed.py --code colore|jax_fli`,
`bench_cmb.py`, `bench_sht.sh` and `validate_lognormal.py` under `validation/results/`, writes one
row per measurement in the landscape schema (`stage, code, version, problem, metric, value,
units, hardware, command, note`), and draws `docs/figures/landscape_engine.png`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "validation" / "results"
LAND = RES / "landscape"
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

CPU = "AMD EPYC 7532 (Narval CPU node)"
GPU = "NVIDIA A100-SXM4-40GB (Narval GPU node, 12 cores of an AMD EPYC 7413)"
SBATCH = "sbatch --account=<account> --cpus-per-task={c} --mem={m} validation/slurm/run.sh "
ENGINE_PROBLEM = (
    "five correlated lognormal shells to z = 1.5 (ncorr = 3), lmax = 2 nside, Born convergence at the last "
    "shell plane, from a random seed to a HEALPix shear map at nside {nside}"
)

# (tag stem, display name, code, version key or version, note)
ENGINE_CODES = {
    "glass": ("GLASS", "glass", "glass 2026.5", "NumPy arrays, healpy transforms; shear from pixel-weighted map2alm"),
    "glass_jax": ("GLASS (JAX arrays)", "glass", "glass 2026.5", "GLASS's array-API path with jax.numpy inputs"),
    "healpy": ("healpy pipeline", "healpy", "healpy 1.19.0", "synalm + alm2map + exp + Born sum + map2alm/alm2map_spin"),
    "flask": ("FLASK", "flask", "flask 5245d15", "shear at all five planes written as FITS; Cholesky factors read back"),
    "gl_to_hpx_f64_jaxnormal": ("narcissus, threefry latents", "narcissus", "narcissus", "GL grid, float64, latents from jax.random.normal (before white_noise_latents)"),
    "gl_to_hpx_f64": ("narcissus GL to HEALPix, f64", "narcissus", "narcissus", "GL grid, float64"),
    "gl_to_hpx_f32": ("narcissus GL to HEALPix, f32", "narcissus", "narcissus", "GL grid, float32"),
    "gl_to_alm_f32": ("narcissus GL to shear alm, f32", "narcissus", "narcissus", "stops at shear alm (for painting at galaxies)"),
    "stream_to_hpx_f64": ("narcissus streamed, f64", "narcissus", "narcissus", "one shell at a time from a key"),
    "stream_to_hpx_f32": ("narcissus streamed, f32", "narcissus", "narcissus", "one shell at a time from a key"),
    "stream_to_alm_f32": ("narcissus streamed to alm, f32", "narcissus", "narcissus", "one shell at a time from a key"),
    "gl_to_hpx_allplanes_f64": ("narcissus, shear at all planes", "narcissus", "narcissus", "five shear maps, as FLASK writes"),
}


def _jsonl(name: str) -> list[dict]:
    p = LAND / name
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip().startswith("{")]


def _stem(tag: str) -> str:
    return "_".join(tag.split("_")[:-2])


def engine_rows() -> tuple[list[dict], dict]:
    rows, table = [], {}
    for name in ("engine_field_1024.jsonl", "engine_field_2048.jsonl", "engine_field_4096.jsonl",
                 "engine_field_threads.jsonl", "engine_field_glass_jax.jsonl"):
        for r in _jsonl(name):
            stem = _stem(r["tag"])
            if stem not in ENGINE_CODES:
                continue
            label, code, version, note = ENGINE_CODES[stem]
            ns, nt = int(r["nside"]), int(r["nthreads"])
            table.setdefault((stem, ns, nt), r)
            problem = ENGINE_PROBLEM.format(nside=ns)
            cmd = SBATCH.format(c=64 if "threads" in name else 32, m="180G") + f"bash validation/bench_speed.sh {name[7:-6]}"
            hw = f"{CPU}, {nt} threads" + (", pinned with taskset in a 64-core allocation" if "threads" in name else "")
            base = dict(stage="lightcone", code=code, version=version, problem=problem, hardware=hw, command=cmd,
                        note=f"{label}: {note}")
            rows.append(base | dict(metric="wall time per realisation from a seed", value=r["t_realization_with_rng_mean_s"], units="s"))
            rows.append(base | dict(metric="peak resident memory", value=r["peak_rss_mb"] / 1024, units="GiB"))
            if r.get("t_compile_s"):
                rows.append(base | dict(metric="compilation and first realisation", value=r["t_compile_s"], units="s"))
    return rows, table


def _ell_off_by_2(r: dict) -> int | None:
    """Lowest band edge where the convergence power leaves [0.5, 2] times linear theory."""
    off = [a for a, x in zip(r["kappa_power_ratio_band_edges"], r["kappa_power_ratio_bands"]) if not 0.5 <= x <= 2.0]
    return off[0] if off else None


def gpu_node_rows() -> list[dict]:
    rows = []
    for r in _jsonl("engine_gpu_node.jsonl"):
        stem = r["tag"].replace("_gpunode", "")
        be = "shtns" if "_shtns_" in stem else "ducc0"
        mode = stem.split(f"_{be}_")[0] if r["code"] == "narcissus" else "glass"
        problem = ENGINE_PROBLEM.format(nside=r["nside"])
        base = dict(stage="lightcone", code=r["code"], version="glass 2026.5" if r["code"] == "glass" else "narcissus",
                    problem=problem, hardware=GPU if be == "shtns" else "12 cores of an AMD EPYC 7413 (Narval GPU node)",
                    command="sbatch --gpus=a100:1 --cpus-per-task=12 ... python validation/bench_speed.py --code "
                    + (f"narcissus --mode {mode} --sht-backend {be}" if r["code"] == "narcissus" else "glass") + f" --nside {r['nside']}",
                    note=f"{mode}, shell transforms on {'SHTns (A100)' if be == 'shtns' else 'ducc0'}" if r["code"] == "narcissus" else "GLASS on the GPU node's cores")
        rows.append(base | dict(metric="wall time per realisation from a seed", value=r["t_realization_with_rng_mean_s"], units="s"))
        rows.append(base | dict(metric="peak resident memory", value=r["peak_rss_mb"] / 1024, units="GiB"))
    return rows


def resolution_rows() -> tuple[list[dict], list[dict]]:
    rows, raw = [], []
    for r in _jsonl("engine_colore_rs0.5.jsonl") + _jsonl("engine_jaxfli.jsonl"):
        raw.append(r)
        is_colore = r["code"] == "colore"
        grid = r["n_grid"] if is_colore else r["mesh"]
        problem = (
            f"3D Gaussian field on a {grid}^3 grid enclosing the lightcone to z = 1.5, "
            + ("lognormal, Born convergence at z = 1.5" if is_colore else "2LPT painted on 10 shells, Born convergence and shear for sources at z = 1.4")
            + f", HEALPix nside {r['nside']}"
        )
        cmd = (SBATCH.format(c=64, m="240G") + f"python validation/bench_speed.py --code colore --nside 1024 --n-grid {grid}"
               if is_colore else SBATCH.format(c=32, m="120G") + f"python validation/bench_speed.py --code jax_fli --nside {r['nside']} --mesh {grid}")
        base = dict(stage="lightcone (3D box)", code=r["code"].replace("_", "-"),
                    version="CoLoRe 7dc1ac8" if is_colore else "jax-fli main (13 Dec 2026), jaxpm main, jax 0.12.1",
                    problem=problem, hardware=f"{CPU}, {r['nthreads']} threads", command=cmd,
                    note="convergence only" if is_colore else "LPT lightcone, no PM steps")
        rows.append(base | dict(metric="wall time per realisation from a seed", value=r["t_realization_mean_s"], units="s"))
        rows.append(base | dict(metric="peak resident memory", value=r["peak_rss_mb"] / 1024, units="GiB"))
        rows.append(base | dict(metric="lowest band (multipole) where convergence power leaves [0.5, 2] x linear theory",
                                value=_ell_off_by_2(r), units="ell"))
    return rows, raw


def gaussian_plane_rows() -> list[dict]:
    rows = []
    versions = {"narcissus": "narcissus", "healpy": "healpy 1.19.0", "lenspyx": "lenspyx 2.0.52 (ducc0 0.42.0)", "pixell": "pixell 0.31.8"}
    for r in _jsonl("engine_gaussian_plane.jsonl"):
        base = dict(stage="Gaussian plane", code=r["code"], version=versions[r["code"]],
                    problem=f"Gaussian full-sky map of the CMB-lensing convergence spectrum, lmax = {r['lmax']}, "
                            f"{r['npix']} pixels (HEALPix nside {r['nside']}; CAR for pixell)",
                    hardware=f"{CPU}, {r['nthreads']} threads",
                    command=SBATCH.format(c=32, m="96G") + f"python validation/bench_cmb.py --code {r['code']} --nside {r['nside']}",
                    note="")
        rows.append(base | dict(metric="wall time per map from a seed", value=r["t_map_s"], units="s"))
        rows.append(base | dict(metric="peak resident memory", value=r["peak_rss_gib"], units="GiB"))
    return rows


SHT_VERSIONS = {
    "ducc0": "ducc0 0.42.0", "narcissus": "narcissus (ducc0 0.42.0)", "healpy": "healpy 1.19.0 (libsharp)",
    "jax_healpy": "jax-healpy 0.10.0 (ducc0)", "s2fft": "s2fft main (13 Dec 2026)", "s2fft_cuda": "s2fft main + CUDA plugin",
    "shtns": "SHTns 3.8.1", "torch_harmonics": "torch-harmonics 0.9.1, torch 2.14.1",
}


def sht_rows() -> tuple[list[dict], list[dict]]:
    rows, raw = [], []
    seen = {}
    for name in ("sht_cpu.jsonl", "sht_threads.jsonl", "sht_gpu.jsonl", "sht_shtns.jsonl", "sht_shtns_threads.jsonl", "sht_gpu_shtns.jsonl"):
        for r in _jsonl(name):
            if r["backend"] == "shtns" and (not r.get("map_shape") or r["map_shape"][0] % 4):
                continue  # superseded by the runs with a multiple of four rings
            key = (r["backend"], r["device"], r["grid"], r["lmax"], r["spin"], r["nthreads"])
            seen[key] = r
    for r in seen.values():
        raw.append(r)
        shape = r.get("map_shape") or [r["lmax"] + 1, "~2 lmax"]
        grid = f"HEALPix nside {r['nside']}" if r["grid"] == "healpix" else f"Gauss-Legendre {shape[0]} x {shape[1]}"
        hw = GPU if r["device"] == "gpu" else f"{CPU}, {r['nthreads']} threads"
        base = dict(stage="spherical harmonic transform", code=r["backend"].replace("_", "-"), version=SHT_VERSIONS[r["backend"]],
                    problem=f"spin-{r['spin']} transform, lmax = {r['lmax']}, {grid}, float64",
                    hardware=hw, command=f"python validation/bench_sht.py --backend {r['backend']} --grid {r['grid']} "
                    f"--lmax {r['lmax']} --spin {r['spin']}" + (" --gpu" if r["device"] == "gpu" and r["backend"] in ("shtns", "torch_harmonics") else ""),
                    note="analysis is one pass of uniform-weight quadrature on HEALPix, exact on Gauss-Legendre")
        rows.append(base | dict(metric="synthesis wall time", value=r["t_synthesis_s"], units="s"))
        rows.append(base | dict(metric="analysis wall time", value=r["t_analysis_s"], units="s"))
        rows.append(base | dict(metric="synthesis relative RMS difference from ducc0", value=r["relerr_synthesis"], units=""))
        rows.append(base | dict(metric="peak resident memory", value=r["peak_rss_gib"], units="GiB"))
        if r.get("gpu_peak_gib") and r["backend"] != "shtns":  # JAX's allocator does not see SHTns's memory
            rows.append(base | dict(metric="peak GPU memory", value=r["gpu_peak_gib"], units="GiB"))
    return rows, raw


def accuracy_rows() -> list[dict]:
    p = RES / "lognormal_accuracy.json"
    if not p.exists():
        return []
    acc = json.loads(p.read_text())
    rows = []
    names = {"narcissus": "narcissus", "GLASS": "glass", "healpy pipeline": "healpy", "FLASK": "flask"}
    for code, res in acc["codes"].items():
        base = dict(stage="lightcone accuracy", code=names[code], version="", hardware=f"{CPU}, 8 threads",
                    problem=f"{res['n_realisations']} realisations of five lognormal shells, nside {acc['nside']}, lmax {acc['lmax']}",
                    command=SBATCH.format(c=8, m="24G") + "python validation/validate_lognormal.py", note="")
        auto = np.array(res["auto_ratio_mean"])
        rows.append(base | dict(metric="largest |mean auto-spectrum / target - 1| for ell >= 100, any shell",
                                value=float(np.max(np.abs(auto[:, np.array(acc["band_edges"][:-1]) >= 100] - 1))), units=""))
        sk = np.array(res["skewness_mean"]) / np.array(res["skewness_lognormal"])
        rows.append(base | dict(metric="largest |skewness / shifted-lognormal value - 1|, any shell", value=float(np.max(np.abs(sk - 1))), units=""))
    return rows


def plot(table: dict, res_raw: list[dict], sht_raw: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.6))
    (ax_t, ax_m), (ax_s, ax_r) = axes
    styles = [
        ("glass", "0.45", "o", "-"), ("glass_jax", "0.65", "o", ":"), ("healpy", "C4", "s", "-"), ("flask", "C3", "D", "-"),
        ("gl_to_hpx_f64", "C0", "^", "-"), ("gl_to_hpx_f32", "C0", "v", "--"), ("gl_to_alm_f32", "C5", "v", "--"),
        ("stream_to_hpx_f32", "C1", "P", "-"), ("gl_to_hpx_allplanes_f64", "C2", "X", ":"),
    ]
    for stem, color, marker, ls in styles:
        pts = sorted((ns, r) for (s, ns, nt), r in table.items() if s == stem and nt == 32)
        if not pts:
            continue
        ns = [p[0] for p in pts]
        label = ENGINE_CODES[stem][0]
        ax_t.plot(ns, [p[1]["t_realization_with_rng_mean_s"] for p in pts], ls=ls, marker=marker, color=color, label=label)
        ax_m.plot(ns, [p[1]["peak_rss_mb"] / 1024 for p in pts], ls=ls, marker=marker, color=color, label=label)
    for ax, lab in ((ax_t, "wall time per realisation from a seed (s)"), (ax_m, "peak resident memory (GiB)")):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("HEALPix nside (lmax = 2 nside)")
        ax.set_ylabel(lab)
    ax_t.set_title("(a) lightcone, seed to shear, 32 threads")
    ax_m.set_title("(b) peak memory, 32 threads")
    ax_t.set_ylim(bottom=1e-2)  # room below the curves for the legend
    ax_t.legend(fontsize=7.5, ncol=2, loc="lower right")

    sht_styles = [
        (("ducc0", "cpu", "gl"), "ducc0, GL, 32 cores", "C0", "-"), (("ducc0", "cpu", "healpix"), "ducc0, HEALPix, 32 cores", "C0", ":"),
        (("healpy", "cpu", "healpix"), "healpy, HEALPix, 32 cores", "C4", ":"), (("shtns", "cpu", "gl"), "SHTns, GL, 32 cores", "C3", "-"),
        (("s2fft", "cpu", "gl"), "s2fft, GL, 32 cores", "0.55", "-"), (("s2fft", "gpu", "gl"), "s2fft, GL, A100", "0.55", "--"),
        (("shtns", "gpu", "gl"), "SHTns, GL, A100", "C3", "--"), (("torch_harmonics", "gpu", "gl"), "torch-harmonics, GL, A100", "C5", "--"),
    ]
    for key, label, color, ls in sht_styles:
        pts = sorted((r["lmax"], r["t_synthesis_s"]) for r in sht_raw
                     if (r["backend"], r["device"], r["grid"]) == key and r["spin"] == 0 and (r["device"] == "gpu" or r["nthreads"] == 32))
        if pts:
            ax_s.plot(*zip(*pts), ls=ls, marker="o", ms=3.5, color=color, label=label)
    ax_s.set_xscale("log", base=2)
    ax_s.set_yscale("log")
    ax_s.set_xlabel(r"band limit $\ell_{\max}$")
    ax_s.set_ylabel("spin-0 synthesis time (s)")
    ax_s.set_title("(c) spherical harmonic synthesis")
    ax_s.legend(fontsize=7.5)

    for i, r in enumerate(sorted(res_raw, key=lambda r: (r["code"], r.get("n_grid", r.get("mesh", 0))))):
        edges = np.array(r["kappa_power_ratio_band_edges"])
        centres = np.sqrt(edges[:-1] * edges[1:])
        grid = r.get("n_grid", r.get("mesh"))
        name = "CoLoRe" if r["code"] == "colore" else "jax-fli"
        color = {"colore": "C1", "jax_fli": "C2"}[r["code"]]
        alpha = {256: 0.35, 512: 0.55, 128: 0.35, 1024: 0.8, 2048: 1.0}.get(grid, 0.8)
        ax_r.plot(centres, r["kappa_power_ratio_bands"], color=color, alpha=alpha,
                  label=f"{name} {grid}$^3$, nside {r['nside']}: {r['t_realization_mean_s']:.0f} s, {r['peak_rss_mb'] / 1024:.0f} GiB")
    ax_r.axhline(1.0, color="0.3", lw=0.8)
    ax_r.set_xscale("log")
    ax_r.set_ylim(0, 1.3)
    ax_r.set_xlabel(r"multipole $\ell$")
    ax_r.set_ylabel("convergence power / linear theory")
    ax_r.set_title("(d) 3D-box codes: angular resolution")
    ax_r.legend(fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / "landscape_engine.png")


def main() -> None:
    eng, table = engine_rows()
    res, res_raw = resolution_rows()
    sht, sht_raw = sht_rows()
    rows = eng + gpu_node_rows() + res + gaussian_plane_rows() + sht + accuracy_rows()
    (LAND / "engine.json").write_text(json.dumps(rows, indent=1))
    plot(table, res_raw, sht_raw)
    print(f"{len(rows)} rows")


if __name__ == "__main__":
    main()
