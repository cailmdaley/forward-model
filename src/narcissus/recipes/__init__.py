"""End-to-end analysis recipes: `draw_latents`, `simulate`, and `log_density`.

Each module composes Narcissus stage tools into a deterministic forward model of
parameters `theta`, explicit random `latents`, and fixed survey conditions `cond`:

- `cmb_lensing`: matter shells -> Born CMB-lensing convergence -> masked noisy map ->
  pseudo-C_l bandpowers, with a field-level posterior `log_density`.
- `shear`: matter shells -> Born tomographic lensing + NLA intrinsic alignments ->
  painted source catalogue -> measured catalogue (`cond["observe"]`) -> weighted
  shear maps -> tomographic shear pseudo-C_l bandpowers, with a field-level `log_density`.
- `threextwopt`: matter shells -> projected hybrid-bias lens count maps and shared
  `shear` source chain -> 3x2pt (`gg`, `gs`, `ss`) pseudo-C_l bandpowers, with a
  joint field-level `log_density`.
"""

from .._lazy import lazy_exports

__getattr__, __dir__, __all__ = lazy_exports(__name__, ["cmb_lensing", "shear", "threextwopt"])
