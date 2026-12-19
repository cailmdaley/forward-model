# `inference`: samplers, box transforms, and neural posterior estimation

`narcissus.inference` is an optional extra (`pip install "narcissus[inference]"`) that runs posterior inference on top of any plain `log_density(position) -> scalar` function or simulator.
Core `narcissus` never imports `blackjax`, `nautilus`, `flowjax`, or `optax`.
Three modules cover the three inference regimes:

| Regime | Dimension | Method | Function |
|---|---|---|---|
| Explicit likelihood on summaries | 5 to 50 parameters | No-U-Turn Sampler (NUTS), or Nautilus nested sampling for the Bayesian evidence | `sample(..., method="nuts")` or `"nautilus"` |
| Field level | $10^4$ to $10^7$ latents | Microcanonical Langevin Monte Carlo (MCLMC) | `sample(..., method="mclmc")` |
| Simulation-based | 5 to 50 parameters | Neural posterior estimation (NPE) with a conditional normalizing flow | `fit_posterior`, `coverage` |

`transforms` maps unconstrained real vectors onto bounded boxes with smooth logit bijections and exact log-Jacobians, so you can replace hard prior walls that cause Hamiltonian divergences.
`sample` wraps BlackJAX window-adapted NUTS, BlackJAX tuned MCLMC, and Nautilus behind one call that accepts any JAX pytree (arrays or nested parameter/latent dicts) and returns samples with leading `(chain, draw)` axes plus split-chain $\hat{R}$ and bulk effective sample size (ESS).
`posterior` trains a standardized conditional masked autoregressive flow $q(\theta \mid d)$ with `flowjax` and `optax` and checks its calibration on held-out simulations with marginal rank statistics and highest-posterior-density (HPD) expected coverage.

## Usage

```python
import jax
import jax.numpy as jnp
from narcissus.inference import coverage, fit_posterior, sample, unconstrain

# 1. Explicit likelihood with bounded parameters (NUTS or Nautilus)
bounds = {"omega_m": (0.15, 0.55), "sigma_8": (0.55, 1.15)}
log_p_u, to_params, to_u = unconstrain(log_density, bounds)
u_draws, diag = sample(log_p_u, to_u({"omega_m": 0.3, "sigma_8": 0.8}), jax.random.key(0),
                       method="nuts", num_warmup=400, num_samples=1000, num_chains=4,
                       is_mass_matrix_diagonal=False)
theta_draws = to_params(u_draws)

# 2. Field-level sampling over a recipe dict position (theta and latents)
draws, diag = sample(lambda pos: recipe_log_density(pos["theta"], pos["latents"], data, cond),
                     {"theta": theta0, "latents": z0}, jax.random.key(1),
                     method="mclmc", num_warmup=1000, num_samples=2000, num_chains=2)

# 3. Simulation-based inference from simulated (theta, d) pairs
post = fit_posterior(theta_sim, d_sim, jax.random.key(2))
samples = post.sample(jax.random.key(3), d_obs, sample_shape=(4000,))
cal = coverage(post, theta_test, d_test, jax.random.key(4))
```

Pass `bounds` to `unconstrain` as a dict of `(low, high)` pairs (omitted keys stay unconstrained) or as a `(low, high)` array pair.
For `method="nautilus"`, pass `bounds=` for a uniform box prior, or omit `bounds` to integrate an unconstrained density against a heavy-tailed Cauchy reference prior; read the log evidence from `diag["log_z"]`.

## Validation

Run `OMP_NUM_THREADS=2 pytest tests/test_inference.py` to reproduce these checks (in float64 on CPU):

| Check | Reference | Agreement |
|---|---|---|
| Logit round-trip and log-Jacobian (`transforms`) | `jax.jacfwd` | round-trip error $1.2 \times 10^{-12}$, log-Jacobian error $3.6 \times 10^{-14}$ |
| 5D correlated Gaussian, NUTS (4 chains $\times$ 1000 draws) | analytic mean and covariance | max mean error $0.014\sigma$, max covariance error 0.32, $\max \hat{R} = 1.002$, $\min \text{ESS} = 4771$, 0 divergences |
| 5D correlated Gaussian, MCLMC (4 chains $\times$ 4000 draws) | analytic mean and covariance | max mean error $0.025\sigma$, max covariance error 0.10, $\max \hat{R} = 1.001$, $\min \text{ESS} = 3429$ |
| 5D correlated Gaussian, Nautilus ($n_{\rm live} = 400$) | analytic mean, covariance, and $\log Z = 7.612$ | max mean error $0.051\sigma$, max covariance error 0.27, $\Delta \log Z = -0.028$ nats |
| 10,000D standard normal, MCLMC (2 chains $\times$ 1000 draws) | unit marginal variance | mean variance $0.979 \pm 0.035$, median $\hat{R} = 1.0006$, median ESS 1185 |
| 3D linear-Gaussian NPE (6000 train, 500 test pairs) | exact conjugate Gaussian posterior | KL divergence 0.033 nats, rank KS $p \in [0.14, 0.55]$, max HPD coverage error 0.050 |

We also ported `validation/validate_closure_3x2pt.py` to `sample` and `unconstrain`.
On a noisy synthetic 3×2pt data vector (190 bandpowers, 7 parameters, 2 chains $\times$ 300 draws), NUTS achieves $\max \hat{R} = 1.003$, $\min \text{ESS} = 528$, zero divergences, and posterior widths within 4% of the Laplace approximation.

## Limitations

- `sample` runs all chains synchronously inside one `jax.vmap` for NUTS and MCLMC; on multi-GPU setups, shard chains yourself.
- Nautilus evaluates `log_density` in batches from NumPy on CPU and doesn't scale beyond roughly 30 parameters.
- `unconstrain` handles finite boxes and unbounded leaves only, not half-bounded intervals.
- `fit_posterior` expects flat 2D arrays `(n, p)` and `(n, m)` and uses a single masked autoregressive flow; multimodal or strongly non-Gaussian posteriors may need spline transformers or an ensemble of flows.
- `blackjax` requires Python 3.11 or newer, and its keyword arguments change across minor versions; `sample` isolates that churn to one module.
