"""Plot wall time and peak memory per realization against GLASS for docs/benchmarks.md, from validation/results/landscape/engine_field_*.jsonl."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
plt.style.use(str(ROOT / "docs" / "assets" / "narcissus.mplstyle"))

NSIDES = (1024, 2048, 4096)
SERIES = [
    ("glass_{n}_32", "GLASS", "0.5", "o"),
    ("gl_to_hpx_f64_{n}_32", "narcissus, shear map, float64", "C1", "^"),
    ("stream_to_alm_f32_{n}_32", r"narcissus, streamed shear $a_{\ell m}$, float32", "C0", "s"),
]

rows = {}
for n in NSIDES:
    for line in (ROOT / "validation" / "results" / "landscape" / f"engine_field_{n}.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["tag"]] = r

for key, scale, ylabel, name in [
    ("t_realization_with_rng_mean_s", 1.0, "wall time per realization [s]", "benchmark_time.png"),
    ("peak_rss_forward_mb", 1 / 1024, "peak memory [GiB]", "benchmark_memory.png"),
]:
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    glass = [rows[SERIES[0][0].format(n=n)][key] * scale for n in NSIDES]
    for tag, label, color, marker in SERIES:
        y = [rows[tag.format(n=n)][key] * scale for n in NSIDES]
        ax.plot(NSIDES, y, color=color, marker=marker, label=label)
        if tag != SERIES[0][0]:
            for n, v, g in zip(NSIDES, y, glass):
                ratio = f"{g / v:.1f}×" if key.startswith("t_") else f"{100 * v / g:.0f}%"
                above = color == "C1" and key.startswith("t_")
                ax.annotate(ratio, (n, v), textcoords="offset points", xytext=(-4, 7) if above else (6, -11),
                            ha="right" if above else "left", fontsize=8, color=color)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(NSIDES, [str(n) for n in NSIDES])
    ax.set_xlim(850, 5600)
    ax.set_xlabel("nside (lmax = 2 nside)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(bottom=ax.get_ylim()[0] * 0.75)
    ax.legend(loc="lower right")
    fig.savefig(ROOT / "docs" / "figures" / name)
