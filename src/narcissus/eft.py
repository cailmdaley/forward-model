"""Differentiable 1-loop EFTofLSS nonlinear galaxy bias for `narcissus`.

Implements FAST-PT's `one_loop_dd_bias_b3nl` (McDonald & Roy 2009, arXiv:0902.0991)
exact FFTLog convolutions in pure JAX (`jax.jit`, `jax.grad`, `jax.vmap` compatible)
using cosmology-independent precomputed tables bundled in
`narcissus/galaxies/data/fastpt_nlbias_tables.npz`.

Provides:
  - `EftBiasParams`: JAX pytree holding Eulerian bias and EFT counterterm/stochastic
    parameters `(b1, b2, bs2, b3nl, bk2, P_shot)` with optional local-Lagrangian
    coevolution relations.
  - `JaxOneLoopBias`: pure-JAX FFTLog 1-loop kernel evaluator on the table grid.
  - `compute_eft_kernels_mpc`: evaluates `z=0` 1-loop kernels in `Mpc^3` on `k` in `Mpc^-1`.
  - `eft_galaxy_power_spectra`: 3D `P_gg(z, k)` and `P_gm(z, k)` in McDonald & Roy + `bk2` basis.
  - `shell_cls_eft_basis` / `combine_eft_basis` / `shell_cls_eft`: differentiable
    angular galaxy clustering `C_ell^{gg}` (and galaxy-matter `C_ell^{gm}`) combining
    exact non-Limber `P_dd` (`narcissus.theory.shell_cls_from_pk`) with vectorized
    Extended-Limber 1-loop bias terms.
  - `lensing_kappa_window`: pure-JAX differentiable lensing convergence kernel
    `W_kappa(z) = q_kappa(chi) * (c / H(z))` matching `cross_cls_eft_gm(..., normalize_matter=False)`.
  - `cross_cls_eft_gm`: differentiable galaxy-matter / galaxy-lensing cross-spectra
    `C_ell^{g_i m_a}` (shape `(S_lens, S_matter, lmax + 1)`).
  - `JaxNonlinearBiasLoopComputer`: drop-in JAX replacement for `cloelib`'s
    `PBJNonlinearBiasLoopComputer` (`NonlinearBiasLoopComputer` protocol).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from pathlib import Path
from typing import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .cosmology import theory

_DEFAULT_TABLES_PATH = Path(__file__).resolve().parent / "galaxies" / "data" / "fastpt_nlbias_tables.npz"

_ONE_LOOP_COEF = np.array(
    [
        2.0 * 1219.0 / 1470.0,
        2.0 * 671.0 / 1029.0,
        2.0 * 32.0 / 1715.0,
        2.0 * 1.0 / 3.0,
        2.0 * 62.0 / 35.0,
        2.0 * 8.0 / 35.0,
        1.0 / 3.0,
    ],
    dtype=np.float64,
)


def coevolution_bias(b1: jax.Array | float) -> tuple[jax.Array, jax.Array]:
    """Local-Lagrangian coevolution relations (Saito+2014 / Pandey+2020 / DES Y3-Y6)."""
    b1_arr = jnp.asarray(b1, dtype=jnp.float64)
    bs2 = -(4.0 / 7.0) * (b1_arr - 1.0)
    b3nl = (32.0 / 315.0) * (b1_arr - 1.0)
    return bs2, b3nl


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class EftBiasParams:
    """Eulerian 1-loop EFTofLSS galaxy bias parameters (scalar or per-shell `(S,)`).

    Units match `narcissus.theory`: `bk2` is in `Mpc^2` (multiplying `k^2 P_dd` with
    `k` in `Mpc^-1`) and `P_shot` is in `Mpc^3` (residual non-Poisson shot noise).
    When `coevolution=True` (or `bs2` / `b3nl` is `None`), local-Lagrangian
    coevolution fixes `bs2 = -4/7 (b1 - 1)` and `b3nl = 32/315 (b1 - 1)`.
    """

    b1: jax.Array | float
    b2: jax.Array | float = 0.0
    bs2: jax.Array | float | None = None
    b3nl: jax.Array | float | None = None
    bk2: jax.Array | float = 0.0
    P_shot: jax.Array | float = 0.0
    coevolution: bool = False

    def tree_flatten(self):
        children = (self.b1, self.b2, self.bs2, self.b3nl, self.bk2, self.P_shot)
        aux = (self.coevolution,)
        return children, aux

    @classmethod
    def tree_unflatten(cls, aux, children):
        (coevolution,) = aux
        return cls(*children, coevolution=coevolution)

    def resolved(self, n_shells: int | None = None) -> tuple[jax.Array, ...]:
        """Return `(b1, b2, bs2, b3nl, bk2, P_shot)` broadcast to `(n_shells,)` if given."""
        b1 = jnp.asarray(self.b1, dtype=jnp.float64)
        b2 = jnp.asarray(self.b2, dtype=jnp.float64)
        bs2_c, b3nl_c = coevolution_bias(b1)
        bs2 = bs2_c if (self.coevolution or self.bs2 is None) else jnp.asarray(self.bs2, dtype=jnp.float64)
        b3nl = b3nl_c if (self.coevolution or self.b3nl is None) else jnp.asarray(self.b3nl, dtype=jnp.float64)
        bk2 = jnp.asarray(self.bk2, dtype=jnp.float64)
        p_shot = jnp.asarray(self.P_shot, dtype=jnp.float64)
        if n_shells is not None:
            shape = (n_shells,)
            b1 = jnp.broadcast_to(b1, shape)
            b2 = jnp.broadcast_to(b2, shape)
            bs2 = jnp.broadcast_to(bs2, shape)
            b3nl = jnp.broadcast_to(b3nl, shape)
            bk2 = jnp.broadcast_to(bk2, shape)
            p_shot = jnp.broadcast_to(p_shot, shape)
        return b1, b2, bs2, b3nl, bk2, p_shot


class JaxOneLoopBias:
    """Pure-JAX port of FAST-PT `one_loop_dd_bias_b3nl` (nu = -2, scalar J_k)."""

    def __init__(self, tables: Mapping[str, np.ndarray] | str | Path | None = None):
        if tables is None:
            tables = _DEFAULT_TABLES_PATH
        t = dict(np.load(tables)) if isinstance(tables, (str, Path)) else tables
        self.k = np.asarray(t["k"], dtype=np.float64)
        self.k_old = np.asarray(t["k_old"], dtype=np.float64)
        self.k_final = np.asarray(t["k_final"], dtype=np.float64)
        self.N = int(t["N"])
        self.n_pad = int(t["n_pad"])
        self.id_pad = np.asarray(t["id_pad"])
        self.id_extrap = np.asarray(t["id_extrap"])
        self.dL = float(t["dL"])
        self.W = jnp.asarray(t["W"])
        self.m = np.asarray(t["m"])
        self.l = np.asarray(t["l"])

        n_low = int(np.sum(self.k_old < self.k[0] * (1.0 - 1e-12)))
        self.k_low = jnp.asarray(self.k_old[:n_low])
        self.k_high = jnp.asarray(self.k_old[n_low + len(self.k) :])
        self.k_old_j = jnp.asarray(self.k_old)
        self.k_final_j = jnp.asarray(self.k_final)
        self.k_j = jnp.asarray(self.k)

        self.pf = jnp.asarray(t["pf"])
        self.p = jnp.asarray(t["p"])
        self.g_m = jnp.asarray(t["g_m"])
        self.g_n = jnp.asarray(t["g_n"])
        two_part_l = jnp.asarray(t["two_part_l"])
        if two_part_l.ndim == 1:
            two_part_l = two_part_l[:, None]
        self.h_l = jnp.asarray(t["h_l"]) * two_part_l

        self.k_bias = self.k_old_j**2
        self.k_unbias = self.k_final_j ** (-2.0)
        self.k_out = self.pf[:, None] * (self.k_final_j[None, :] ** (-self.p[:, None] - 2.0))

        self.reorder = np.r_[np.where(self.l >= 0)[0][:-1], np.where(self.l < 0)[0]]
        self.m_pos = np.where(self.m >= 0)[0]
        self.L_conv = 2 * self.g_m.shape[1] - 1

        n_old = len(self.k_old)
        self.n_old = n_old
        self.L_lin = 1 << (2 * n_old - 1).bit_length()
        self.F_p13 = jnp.fft.rfft(jnp.asarray(t["f_p13"]), n=self.L_lin)
        self.F_y1 = jnp.fft.rfft(jnp.asarray(t["f_y1"]), n=self.L_lin)
        self.k3_over_4pi2 = (self.k_old_j**3) / (4.0 * math.pi**2)

    def _extend(self, P: jax.Array) -> jax.Array:
        lo = (jnp.log(P[1]) - jnp.log(P[0])) / self.dL
        hi = (jnp.log(P[-1]) - jnp.log(P[-2])) / self.dL
        P_low = P[0] * (self.k_low / self.k_j[0]) ** lo
        P_high = P[-1] * (self.k_high / self.k_j[-1]) ** hi
        return jnp.concatenate([P_low, P, P_high])

    def _convolve_lin(self, Ps: jax.Array, F_ker: jax.Array) -> jax.Array:
        conv = jnp.fft.irfft(jnp.fft.rfft(Ps, n=self.L_lin) * F_ker, n=self.L_lin)
        return conv[self.n_old - 1 : 2 * self.n_old - 1] * self.dL

    def __call__(self, P_lin_z0: jax.Array) -> dict[str, jax.Array]:
        """Compute all 9 FAST-PT `one_loop_dd_bias_b3nl` outputs on `self.k`."""
        P_ext = self._extend(P_lin_z0)
        P_b = jnp.pad(P_ext * self.k_bias, (self.n_pad, self.n_pad))

        pos = jnp.fft.rfft(P_b)
        pos = pos.at[-1].set(pos[-1] / 2.0)
        neg = jnp.conj(pos[1:])[::-1]
        c_m = jnp.concatenate([neg, pos]) / float(self.N)
        c_m = c_m * self.W

        a = c_m[None, :] * self.g_m
        b = c_m[None, :] * self.g_n
        C_l = (
            jnp.fft.ifft(
                jnp.fft.fft(a, self.L_conv, axis=-1) * jnp.fft.fft(b, self.L_conv, axis=-1),
                axis=-1,
            )
            * self.h_l
        )
        C_l = C_l[:, self.reorder]
        A_k = jnp.fft.ifft(C_l, axis=-1) * C_l.shape[-1]
        mat = jnp.real(A_k[:, ::2]) * self.k_out
        mat = mat[:, self.id_pad]

        Ps = jnp.fft.irfft(c_m[self.m_pos], n=self.N) * self.k_unbias * float(self.N)
        Ps = Ps[self.id_pad]

        coef = jnp.asarray(_ONE_LOOP_COEF, dtype=mat.dtype)
        P22 = jnp.sum(coef[:, None] * mat, axis=0)
        P13 = (1.0 / 252.0) * self.k3_over_4pi2 * Ps * self._convolve_lin(Ps, self.F_p13)
        P_1loop = P22 + P13

        sig4 = jnp.trapezoid(self.k_old_j**3 * Ps**2, x=jnp.log(self.k_old_j)) / (2.0 * math.pi**2)
        Pd1d2 = 2.0 * (17.0 / 21.0 * mat[0] + mat[4] + 4.0 / 21.0 * mat[1])
        Pd2d2 = 2.0 * mat[0]
        Pd1s2 = 2.0 * (
            8.0 / 315.0 * mat[0]
            + 4.0 / 15.0 * mat[4]
            + 254.0 / 441.0 * mat[1]
            + 2.0 / 5.0 * mat[5]
            + 16.0 / 245.0 * mat[2]
        )
        Pd2s2 = 2.0 * (2.0 / 3.0 * mat[1])
        Ps2s2 = 2.0 * (4.0 / 45.0 * mat[0] + 8.0 / 63.0 * mat[1] + 8.0 / 35.0 * mat[2])
        sig3nl = self.k3_over_4pi2 * Ps * self._convolve_lin(Ps, self.F_y1)

        sl = self.id_extrap
        return {
            "P_1loop": P_1loop[sl],
            "Ps": Ps[sl],
            "Pd1d2": Pd1d2[sl],
            "Pd2d2": Pd2d2[sl],
            "Pd1s2": Pd1s2[sl],
            "Pd2s2": Pd2s2[sl],
            "Ps2s2": Ps2s2[sl],
            "sig3nl": sig3nl[sl],
            "sig4": sig4,
        }


@functools.lru_cache(maxsize=4)
def default_one_loop_engine(tables_path: str | None = None) -> JaxOneLoopBias:
    """Return a cached `JaxOneLoopBias` instance loaded from bundled package tables."""
    return JaxOneLoopBias(_DEFAULT_TABLES_PATH if tables_path is None else Path(tables_path))


class JaxNonlinearBiasLoopComputer:
    """Drop-in pure-JAX replacement for `cloelib`'s `PBJNonlinearBiasLoopComputer`."""

    def __init__(self, engine: JaxOneLoopBias | None = None):
        self.engine = default_one_loop_engine() if engine is None else engine
        self._log_k_tab = jnp.log(self.engine.k_j)

    def compute(self, k_h: jax.Array, P_lin_z0_h: jax.Array) -> dict[str, jax.Array]:
        """Evaluate 1-loop bias kernels on arbitrary `k_h` (in `h/Mpc`), returning `(Mpc/h)^3`."""
        log_k_in = jnp.log(jnp.asarray(k_h, dtype=jnp.float64))
        log_P_in = jnp.log(jnp.maximum(jnp.asarray(P_lin_z0_h, dtype=jnp.float64), 1e-300))
        P_on_tab = jnp.exp(jnp.interp(self._log_k_tab, log_k_in, log_P_in))
        raw = self.engine(P_on_tab)
        out: dict[str, jax.Array] = {}
        for key, val in raw.items():
            if key == "sig4":
                out[key] = val
            else:
                out[key] = jnp.interp(log_k_in, self._log_k_tab, val, left=0.0, right=0.0)
        return out


def compute_eft_kernels_mpc(
    cosmo: theory.Cosmology,
    *,
    engine: JaxOneLoopBias | None = None,
    matter_type: str = "cb",
    pk_lin_fn: Callable[[theory.Cosmology, jax.Array, jax.Array], jax.Array] | None = None,
) -> dict[str, jax.Array]:
    """Compute `z=0` 1-loop bias kernels in `Mpc^3` on `k_mpc = engine.k * cosmo.h` (`Mpc^-1`)."""
    eng = default_one_loop_engine() if engine is None else engine
    h = jnp.asarray(cosmo.h, dtype=jnp.float64)
    k_mpc = eng.k_j * h
    z0 = jnp.array([0.0], dtype=jnp.float64)
    if pk_lin_fn is None:
        P_lin_z0_mpc = theory.linear_matter_power(cosmo, k_mpc, z0, matter_type=matter_type)[0]
    else:
        P_lin_z0_mpc = pk_lin_fn(cosmo, k_mpc, z0)[0]

    P_lin_z0_h = P_lin_z0_mpc * (h**3)
    raw_h = eng(P_lin_z0_h)
    inv_h3 = 1.0 / (h**3)

    sig4 = raw_h["sig4"] * inv_h3
    return {
        "k_mpc": k_mpc,
        "log_k_mpc": jnp.log(k_mpc),
        "P_1loop": raw_h["P_1loop"] * inv_h3,
        "Ps": raw_h["Ps"] * inv_h3,
        "Pd1d2": raw_h["Pd1d2"] * inv_h3,
        "Pd2d2": raw_h["Pd2d2"] * inv_h3,
        "Pd2d2_ren": (raw_h["Pd2d2"] * inv_h3) - 2.0 * sig4,
        "Pd1s2": raw_h["Pd1s2"] * inv_h3,
        "Pd2s2": raw_h["Pd2s2"] * inv_h3,
        "Pd2s2_ren": (raw_h["Pd2s2"] * inv_h3) - (4.0 / 3.0) * sig4,
        "Ps2s2": raw_h["Ps2s2"] * inv_h3,
        "Ps2s2_ren": (raw_h["Ps2s2"] * inv_h3) - (8.0 / 9.0) * sig4,
        "sig3nl": raw_h["sig3nl"] * inv_h3,
        "sig4": sig4,
    }


def eft_galaxy_power_spectra(
    P_dd: jax.Array,
    kernels: Mapping[str, jax.Array],
    D_z: jax.Array,
    k: jax.Array,
    params: EftBiasParams | None = None,
    *,
    b1: jax.Array | float | None = None,
    b2: jax.Array | float = 0.0,
    bs2: jax.Array | float | None = None,
    b3nl: jax.Array | float | None = None,
    bk2: jax.Array | float = 0.0,
    P_shot: jax.Array | float = 0.0,
    coevolution: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute 1-loop EFTofLSS `P_gg(z, k)` and `P_gm(z, k)` in McDonald & Roy + `bk2` basis."""
    if params is None:
        if b1 is None:
            raise ValueError("Provide either `params: EftBiasParams` or explicit `b1`.")
        params = EftBiasParams(
            b1=b1, b2=b2, bs2=bs2, b3nl=b3nl, bk2=bk2, P_shot=P_shot, coevolution=coevolution
        )
    b1_a, b2_a, bs2_a, b3nl_a, bk2_a, p_shot_a = params.resolved()

    D4 = (jnp.asarray(D_z, dtype=jnp.float64) ** 4)[:, None]
    sig4 = kernels["sig4"]

    Pd1d2 = D4 * kernels["Pd1d2"][None, :]
    Pd2d2 = D4 * (kernels["Pd2d2"][None, :] - 2.0 * sig4)
    Pd1s2 = D4 * kernels["Pd1s2"][None, :]
    Pd2s2 = D4 * (kernels["Pd2s2"][None, :] - (4.0 / 3.0) * sig4)
    Ps2s2 = D4 * (kernels["Ps2s2"][None, :] - (8.0 / 9.0) * sig4)
    sig3nl = D4 * kernels["sig3nl"][None, :]
    k2_Pdd = (jnp.asarray(k, dtype=jnp.float64) ** 2)[None, :] * P_dd

    P_gg = (
        (b1_a**2) * P_dd
        + (b1_a * b2_a) * Pd1d2
        + 0.25 * (b2_a**2) * Pd2d2
        + (b1_a * bs2_a) * Pd1s2
        + 0.5 * (b2_a * bs2_a) * Pd2s2
        + 0.25 * (bs2_a**2) * Ps2s2
        + (b1_a * b3nl_a) * sig3nl
        + (b1_a * bk2_a) * k2_Pdd
        + p_shot_a
    )
    P_gm = (
        b1_a * P_dd
        + 0.5 * b2_a * Pd1d2
        + 0.5 * bs2_a * Pd1s2
        + 0.5 * b3nl_a * sig3nl
        + 0.5 * bk2_a * k2_Pdd
    )
    return P_gg, P_gm


def _extract_pair_quadrature(
    windows_a: Sequence,
    windows_b: Sequence,
    *,
    symmetric: bool,
    normalize_a: bool,
    normalize_b: bool,
    n_quad_seg: int,
):
    """Build vectorized Gauss-Legendre overlap quadrature arrays `(P, max_q)` for pairs `(i, j)`."""
    gl_x, gl_w = theory._leggauss_cached(n_quad_seg)
    n_a, n_b = len(windows_a), len(windows_b)
    any_traced = any(
        theory._is_traced(sh.za) or theory._is_traced(sh.wa) or theory._is_traced(sh.zeff)
        for sh in (*windows_a, *windows_b)
    )

    idx_i_list: list[int] = []
    idx_j_list: list[int] = []
    pair_zq_list = []
    pair_wq_list = []
    max_q = 0

    if not any_traced:
        za_a = [np.asarray(sh.za, dtype=np.float64) for sh in windows_a]
        wa_a = [
            np.asarray(sh.wa, dtype=np.float64)
            / (np.trapezoid(np.asarray(sh.wa, dtype=np.float64), za) if normalize_a else 1.0)
            for sh, za in zip(windows_a, za_a, strict=True)
        ]
        zeff_a = [float(sh.zeff) for sh in windows_a]

        za_b = za_a if symmetric else [np.asarray(sh.za, dtype=np.float64) for sh in windows_b]
        wa_b = wa_a if symmetric else [
            np.asarray(sh.wa, dtype=np.float64)
            / (np.trapezoid(np.asarray(sh.wa, dtype=np.float64), za) if normalize_b else 1.0)
            for sh, za in zip(windows_b, za_b, strict=True)
        ]
        zeff_b = zeff_a if symmetric else [float(sh.zeff) for sh in windows_b]

        for i in range(n_a):
            j_start = i if symmetric else 0
            for j in range(j_start, n_b):
                z_lo = max(za_a[i][0], za_b[j][0])
                z_hi = min(za_a[i][-1], za_b[j][-1])
                if z_hi <= z_lo:
                    continue
                kinks = [z_lo, z_hi]
                for zk in (zeff_a[i], zeff_b[j]):
                    if z_lo < zk < z_hi:
                        kinks.append(zk)
                knots = np.unique(kinks)
                a = knots[:-1, None]
                b = knots[1:, None]
                dz = np.maximum(b - a, 0.0)
                zq = (0.5 * dz * gl_x[None, :] + 0.5 * (a + b)).reshape(-1)
                wi = np.interp(zq, za_a[i], wa_a[i], left=0.0, right=0.0)
                wj = np.interp(zq, za_b[j], wa_b[j], left=0.0, right=0.0)
                wq = (0.5 * dz * gl_w[None, :]).reshape(-1) * wi * wj
                idx_i_list.append(i)
                idx_j_list.append(j)
                pair_zq_list.append(zq)
                pair_wq_list.append(wq)
                max_q = max(max_q, len(zq))
    else:
        gl_x_j = jnp.asarray(gl_x, dtype=jnp.float64)
        gl_w_j = jnp.asarray(gl_w, dtype=jnp.float64)
        za_a = [jnp.asarray(sh.za, dtype=jnp.float64) for sh in windows_a]
        wa_a = [
            jnp.asarray(sh.wa, dtype=jnp.float64)
            / (jnp.trapezoid(jnp.asarray(sh.wa, dtype=jnp.float64), za) if normalize_a else 1.0)
            for sh, za in zip(windows_a, za_a, strict=True)
        ]
        zeff_a = [jnp.asarray(sh.zeff, dtype=jnp.float64) for sh in windows_a]

        za_b = za_a if symmetric else [jnp.asarray(sh.za, dtype=jnp.float64) for sh in windows_b]
        wa_b = wa_a if symmetric else [
            jnp.asarray(sh.wa, dtype=jnp.float64)
            / (jnp.trapezoid(jnp.asarray(sh.wa, dtype=jnp.float64), za) if normalize_b else 1.0)
            for sh, za in zip(windows_b, za_b, strict=True)
        ]
        zeff_b = zeff_a if symmetric else [jnp.asarray(sh.zeff, dtype=jnp.float64) for sh in windows_b]

        for i in range(n_a):
            j_start = i if symmetric else 0
            for j in range(j_start, n_b):
                z_lo = jnp.maximum(za_a[i][0], za_b[j][0])
                z_hi = jnp.minimum(za_a[i][-1], za_b[j][-1])
                knots = jnp.sort(jnp.clip(jnp.stack([z_lo, zeff_a[i], zeff_b[j], z_hi]), z_lo, z_hi))
                a = knots[:-1, None]
                b = knots[1:, None]
                dz = jnp.maximum(b - a, 0.0)
                zq = (0.5 * dz * gl_x_j[None, :] + 0.5 * (a + b)).reshape(-1)
                wi = jnp.interp(zq, za_a[i], wa_a[i], left=0.0, right=0.0)
                wj = jnp.interp(zq, za_b[j], wa_b[j], left=0.0, right=0.0)
                wq = (0.5 * dz * gl_w_j[None, :]).reshape(-1) * wi * wj
                idx_i_list.append(i)
                idx_j_list.append(j)
                pair_zq_list.append(zq)
                pair_wq_list.append(wq)
                max_q = max(max_q, zq.shape[0])

    if not idx_i_list:
        return None, None, None, None

    n_pairs = len(idx_i_list)
    if not any_traced:
        zq_pad = np.empty((n_pairs, max_q), dtype=np.float64)
        wq_pad = np.zeros((n_pairs, max_q), dtype=np.float64)
        for p, (zq, wq) in enumerate(zip(pair_zq_list, pair_wq_list, strict=True)):
            q_len = len(zq)
            zq_pad[p, :q_len] = zq
            zq_pad[p, q_len:] = zq[-1]
            wq_pad[p, :q_len] = wq
        zq_mat = jnp.asarray(zq_pad)
        wq_mat = jnp.asarray(wq_pad)
    else:
        zq_rows, wq_rows = [], []
        for zq, wq in zip(pair_zq_list, pair_wq_list, strict=True):
            pad = max_q - zq.shape[0]
            if pad > 0:
                zq = jnp.concatenate([zq, jnp.full((pad,), zq[-1], dtype=zq.dtype)])
                wq = jnp.concatenate([wq, jnp.zeros((pad,), dtype=wq.dtype)])
            zq_rows.append(zq)
            wq_rows.append(wq)
        zq_mat = jnp.stack(zq_rows, axis=0)
        wq_mat = jnp.stack(wq_rows, axis=0)

    return (
        jnp.asarray(idx_i_list, dtype=jnp.int32),
        jnp.asarray(idx_j_list, dtype=jnp.int32),
        zq_mat,
        wq_mat,
    )


def shell_cls_eft_basis(
    cosmo: theory.Cosmology,
    windows: Sequence,
    lmax: int,
    *,
    matter_type: str = "cb",
    nonlinear: bool = True,
    method: str = "hybrid",
    ell_limber: int = 400,
    pk_correction: theory.PowerSpectrumCorrection | None = None,
    engine: JaxOneLoopBias | None = None,
    n_k: int = 4096,
    l_log: float = 14.5,
    k_min: float = 2e-5,
    n_quad_seg: int = 12,
    two_term: bool = True,
) -> dict[str, jax.Array]:
    """Compute bias-independent 1-loop EFTofLSS angular power spectrum basis `(S, S, lmax + 1)`.

    The tree-level / nonlinear matter term `"dd"` uses `theory.shell_cls_from_pk`
    (exact FFTLog non-Limber up to `ell_limber` in `"hybrid"` mode), while the 7
    signed 1-loop bias and counterterm spectra (`"d1d2"`, `"d2d2"`, `"d1s2"`, `"d2s2"`,
    `"s2s2"`, `"sig3nl"`, `"k2dd"`) are projected in one vectorized Extended-Limber pass.
    Also returns `"shot_geom"` of shape `(S,)` giving `int dz (H/c)/chi^2 W_i(z)^2`.
    """
    theory._validate_matter_type(matter_type)
    n_shells = len(windows)

    def pk_dd_fn(c: theory.Cosmology, k: jax.Array, z: jax.Array) -> jax.Array:
        pk = theory.nonlinear_matter_power(c, k, z, nonlinear=nonlinear, matter_type=matter_type)
        if pk_correction is not None:
            pk = pk * pk_correction.eval_ratio(k, z)
        return pk

    cl_dd = theory.shell_cls_from_pk(
        cosmo,
        windows,
        lmax,
        pk_dd_fn,
        bias=None,
        method=method,
        ell_limber=ell_limber,
        n_k=n_k,
        l_log=l_log,
        k_min=k_min,
        n_quad_seg=n_quad_seg,
        two_term=two_term,
    )

    loop_names = ("d1d2", "d2d2", "d1s2", "d2s2", "s2s2", "sig3nl", "k2dd")
    basis: dict[str, jax.Array] = {"dd": cl_dd}
    if lmax < 1:
        zeros = jnp.zeros((n_shells, n_shells, lmax + 1), dtype=jnp.float64)
        for name in loop_names:
            basis[name] = zeros
        basis["shot_geom"] = jnp.zeros((n_shells,), dtype=jnp.float64)
        return basis

    idx_i, idx_j, zq_mat, wq_mat = _extract_pair_quadrature(
        windows, windows, symmetric=True, normalize_a=True, normalize_b=True, n_quad_seg=n_quad_seg
    )
    if idx_i is None:
        zeros = jnp.zeros((n_shells, n_shells, lmax + 1), dtype=jnp.float64)
        for name in loop_names:
            basis[name] = zeros
        basis["shot_geom"] = jnp.zeros((n_shells,), dtype=jnp.float64)
        return basis

    ell_nodes = theory._build_limber_ell_nodes(1, lmax)
    ells = jnp.asarray(ell_nodes, dtype=jnp.float64)
    n_pairs, max_q = zq_mat.shape
    n_ell = len(ell_nodes)

    zq_flat = zq_mat.reshape(-1)
    chi_flat = theory.comoving_distance(cosmo, zq_flat)
    h_over_c_flat = theory.hubble_e(cosmo, zq_flat) * (
        100.0 * jnp.asarray(cosmo.h, dtype=jnp.float64) / theory.C_KMS
    )
    geom_flat = h_over_c_flat / (chi_flat**2)
    w_eff = wq_mat * geom_flat.reshape((n_pairs, max_q))  # (P, max_q)

    # Diagonal shot-noise geometric integral int dz (H/c)/chi^2 W_i(z)^2
    pair_geom = jnp.sum(w_eff, axis=1)
    shot_mat = jnp.zeros((n_shells, n_shells), dtype=jnp.float64).at[idx_i, idx_j].set(pair_geom)
    basis["shot_geom"] = jnp.diag(shot_mat)

    # Evaluate 1-loop kernels at z=0 once and interpolate onto k_mat = (ell + 0.5) / chi
    kernels = compute_eft_kernels_mpc(cosmo, engine=engine, matter_type=matter_type)
    log_k_tab = kernels["log_k_mpc"]
    k_mat = (ells[None, :] + 0.5) / chi_flat[:, None]  # (P * max_q, n_ell)
    log_k_q = jnp.log(k_mat)

    D4_flat = (theory.linear_growth(cosmo, zq_flat, normalized=True) ** 4)[:, None]
    pk_dd_flat = pk_dd_fn(cosmo, k_mat, zq_flat)

    spec_map = {
        "d1d2": D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Pd1d2"], left=0.0, right=0.0),
        "d2d2": D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Pd2d2_ren"], left=0.0, right=0.0),
        "d1s2": D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Pd1s2"], left=0.0, right=0.0),
        "d2s2": D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Pd2s2_ren"], left=0.0, right=0.0),
        "s2s2": D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Ps2s2_ren"], left=0.0, right=0.0),
        "sig3nl": D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["sig3nl"], left=0.0, right=0.0),
        "k2dd": (k_mat**2) * pk_dd_flat,
    }

    m_interp = jnp.asarray(theory._log_ell_spline_matrix(ell_nodes, 1, lmax), dtype=jnp.float64)
    for name in loop_names:
        pk_3d = spec_map[name].reshape((n_pairs, max_q, n_ell))
        vals = jnp.sum(w_eff[:, :, None] * pk_3d, axis=1)  # (P, n_ell)
        cl_nodes = jnp.zeros((n_shells, n_shells, n_ell), dtype=jnp.float64)
        cl_nodes = cl_nodes.at[idx_i, idx_j].set(vals)
        cl_nodes = cl_nodes.at[idx_j, idx_i].set(vals)
        cl_full = jnp.zeros((n_shells, n_shells, lmax + 1), dtype=jnp.float64)
        cl_full = cl_full.at[:, :, 1:].set(jnp.einsum("ijk,lk->ijl", cl_nodes, m_interp))
        basis[name] = cl_full

    return basis


def combine_eft_basis(
    basis: Mapping[str, jax.Array],
    params: EftBiasParams,
    *,
    return_gm: bool = False,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Combine precomputed EFT basis spectra with per-shell `EftBiasParams`."""
    n_shells = basis["dd"].shape[0]
    b1, b2, bs2, b3nl, bk2, p_shot = params.resolved(n_shells)

    b1_i, b1_j = b1[:, None, None], b1[None, :, None]
    b2_i, b2_j = b2[:, None, None], b2[None, :, None]
    bs2_i, bs2_j = bs2[:, None, None], bs2[None, :, None]
    b3_i, b3_j = b3nl[:, None, None], b3nl[None, :, None]
    bk2_i, bk2_j = bk2[:, None, None], bk2[None, :, None]

    cl_gg = (
        (b1_i * b1_j) * basis["dd"]
        + 0.5 * (b1_i * b2_j + b2_i * b1_j) * basis["d1d2"]
        + 0.25 * (b2_i * b2_j) * basis["d2d2"]
        + 0.5 * (b1_i * bs2_j + bs2_i * b1_j) * basis["d1s2"]
        + 0.25 * (b2_i * bs2_j + bs2_i * b2_j) * basis["d2s2"]
        + 0.25 * (bs2_i * bs2_j) * basis["s2s2"]
        + 0.5 * (b1_i * b3_j + b3_i * b1_j) * basis["sig3nl"]
        + 0.5 * (b1_i * bk2_j + bk2_i * b1_j) * basis["k2dd"]
    )

    # Diagonal residual shot noise (for ell >= 1)
    if basis["dd"].shape[-1] > 1:
        diag_shot = p_shot * basis["shot_geom"]  # (S,)
        eye = jnp.eye(n_shells, dtype=jnp.float64)[:, :, None]
        cl_gg = cl_gg.at[:, :, 1:].add(eye * diag_shot[:, None, None])

    if not return_gm:
        return cl_gg

    cl_gm = (
        b1_i * basis["dd"]
        + 0.5 * b2_i * basis["d1d2"]
        + 0.5 * bs2_i * basis["d1s2"]
        + 0.5 * b3_i * basis["sig3nl"]
        + 0.5 * bk2_i * basis["k2dd"]
    )
    return cl_gg, cl_gm


def shell_cls_eft(
    cosmo: theory.Cosmology,
    windows: Sequence,
    lmax: int,
    params: EftBiasParams,
    *,
    return_gm: bool = False,
    matter_type: str = "cb",
    nonlinear: bool = True,
    method: str = "hybrid",
    ell_limber: int = 400,
    pk_correction: theory.PowerSpectrumCorrection | None = None,
    engine: JaxOneLoopBias | None = None,
    n_k: int = 4096,
    l_log: float = 14.5,
    k_min: float = 2e-5,
    n_quad_seg: int = 12,
    two_term: bool = True,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    """Differentiable 1-loop EFTofLSS galaxy angular power spectra `C_ell^{gg}` (and `C_ell^{gm}`)."""
    basis = shell_cls_eft_basis(
        cosmo,
        windows,
        lmax,
        matter_type=matter_type,
        nonlinear=nonlinear,
        method=method,
        ell_limber=ell_limber,
        pk_correction=pk_correction,
        engine=engine,
        n_k=n_k,
        l_log=l_log,
        k_min=k_min,
        n_quad_seg=n_quad_seg,
        two_term=two_term,
    )
    return combine_eft_basis(basis, params, return_gm=return_gm)


def lensing_kappa_window(
    cosmo: theory.Cosmology,
    z_grid: jax.Array,
    nz: jax.Array,
    *,
    zeff: float | jax.Array | None = None,
) -> theory.RadialWindow:
    """Build a differentiable lensing convergence kernel `W_kappa(z) = q_kappa(chi) * (c / H(z))`.

    Normalized so `int dz (H/c)/chi^2 W_g(z) W_kappa(z) P(k, z) = int dchi q_kappa(chi)/chi^2 W_g(chi) P(k, z)`,
    for direct use with `cross_cls_eft_gm(..., normalize_matter=False)`.
    """
    z = jnp.asarray(z_grid, dtype=jnp.float64)
    n = jnp.asarray(nz, dtype=jnp.float64)
    n = n / jnp.trapezoid(n, z)
    chi = theory.comoving_distance(cosmo, z)
    h_over_c = theory.hubble_e(cosmo, z) * (100.0 * jnp.asarray(cosmo.h, dtype=jnp.float64) / theory.C_KMS)
    H0_over_c = 100.0 * jnp.asarray(cosmo.h, dtype=jnp.float64) / theory.C_KMS
    prefac = 1.5 * jnp.asarray(cosmo.omega_m, dtype=jnp.float64) * (H0_over_c**2)

    # Vectorized upper-tail integral: int_z^zmax dz' n(z') * (1 - chi(z)/chi(z'))
    dz = jnp.diff(z)
    # Cumulative integrals from the top via reverse trapezoidal rule
    f0 = n
    f1 = n / jnp.maximum(chi, 1e-12)
    trap0 = 0.5 * (f0[:-1] + f0[1:]) * dz
    trap1 = 0.5 * (f1[:-1] + f1[1:]) * dz
    I0 = jnp.concatenate([jnp.cumsum(trap0[::-1])[::-1], jnp.array([0.0], dtype=jnp.float64)])
    I1 = jnp.concatenate([jnp.cumsum(trap1[::-1])[::-1], jnp.array([0.0], dtype=jnp.float64)])
    g_lens = I0 - chi * I1

    w_k = prefac * (1.0 + z) * chi * g_lens / h_over_c
    z_eff_val = jnp.trapezoid(z * n, z) if zeff is None else zeff
    return theory.RadialWindow(za=z, wa=w_k, zeff=z_eff_val)


def cross_cls_eft_gm(
    cosmo: theory.Cosmology,
    lens_windows: Sequence,
    matter_windows: Sequence,
    lmax: int,
    params: EftBiasParams,
    *,
    normalize_matter: bool = True,
    matter_type: str = "total",
    nonlinear: bool = True,
    pk_correction: theory.PowerSpectrumCorrection | None = None,
    engine: JaxOneLoopBias | None = None,
    n_quad_seg: int = 12,
) -> jax.Array:
    """Differentiable 1-loop EFTofLSS galaxy-matter / galaxy-lensing `C_ell^{g_i m_a}` (Extended Limber).

    Returns shape `(S_lens, S_matter, lmax + 1)`. Set `normalize_matter=False` when passing
    unnormalized lensing convergence kernels `W_kappa(z) = q_kappa(chi) * (c / H(z))` (dimensionless
    per unit `z`, as returned by `lensing_kappa_window`) — do NOT pass raw `q_kappa(chi)` in `Mpc^-1`.
    Defaults to `matter_type="total"` (required for lensing); `shell_cls_eft` defaults to `"cb"`.
    """
    theory._validate_matter_type(matter_type)
    n_lens = len(lens_windows)
    n_mat = len(matter_windows)
    cl_full = jnp.zeros((n_lens, n_mat, lmax + 1), dtype=jnp.float64)
    if lmax < 1:
        return cl_full

    idx_i, idx_j, zq_mat, wq_mat = _extract_pair_quadrature(
        lens_windows,
        matter_windows,
        symmetric=False,
        normalize_a=True,
        normalize_b=normalize_matter,
        n_quad_seg=n_quad_seg,
    )
    if idx_i is None:
        return cl_full

    b1, b2, bs2, b3nl, bk2, _ = params.resolved(n_lens)
    ell_nodes = theory._build_limber_ell_nodes(1, lmax)
    ells = jnp.asarray(ell_nodes, dtype=jnp.float64)
    n_pairs, max_q = zq_mat.shape
    n_ell = len(ell_nodes)

    zq_flat = zq_mat.reshape(-1)
    chi_flat = theory.comoving_distance(cosmo, zq_flat)
    h_over_c_flat = theory.hubble_e(cosmo, zq_flat) * (
        100.0 * jnp.asarray(cosmo.h, dtype=jnp.float64) / theory.C_KMS
    )
    geom_flat = h_over_c_flat / (chi_flat**2)
    w_eff = wq_mat * geom_flat.reshape((n_pairs, max_q))

    kernels = compute_eft_kernels_mpc(cosmo, engine=engine, matter_type=matter_type)
    log_k_tab = kernels["log_k_mpc"]
    k_mat = (ells[None, :] + 0.5) / chi_flat[:, None]
    log_k_q = jnp.log(k_mat)

    D4_flat = (theory.linear_growth(cosmo, zq_flat, normalized=True) ** 4)[:, None]
    pk_dd_flat = theory.nonlinear_matter_power(
        cosmo, k_mat, zq_flat, nonlinear=nonlinear, matter_type=matter_type
    )
    if pk_correction is not None:
        pk_dd_flat = pk_dd_flat * pk_correction.eval_ratio(k_mat, zq_flat)

    pd1d2 = D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Pd1d2"], left=0.0, right=0.0)
    pd1s2 = D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["Pd1s2"], left=0.0, right=0.0)
    sig3nl = D4_flat * jnp.interp(log_k_q, log_k_tab, kernels["sig3nl"], left=0.0, right=0.0)
    k2_pdd = (k_mat**2) * pk_dd_flat

    # Weight each pair p by its lens-shell bias parameters b_*(idx_i[p])
    b1_p = b1[idx_i][:, None, None]
    b2_p = b2[idx_i][:, None, None]
    bs2_p = bs2[idx_i][:, None, None]
    b3_p = b3nl[idx_i][:, None, None]
    bk2_p = bk2[idx_i][:, None, None]

    pk_gm_3d = (
        b1_p * pk_dd_flat.reshape((n_pairs, max_q, n_ell))
        + 0.5 * b2_p * pd1d2.reshape((n_pairs, max_q, n_ell))
        + 0.5 * bs2_p * pd1s2.reshape((n_pairs, max_q, n_ell))
        + 0.5 * b3_p * sig3nl.reshape((n_pairs, max_q, n_ell))
        + 0.5 * bk2_p * k2_pdd.reshape((n_pairs, max_q, n_ell))
    )

    vals = jnp.sum(w_eff[:, :, None] * pk_gm_3d, axis=1)  # (P, n_ell)
    cl_nodes = jnp.zeros((n_lens, n_mat, n_ell), dtype=jnp.float64).at[idx_i, idx_j].set(vals)
    m_interp = jnp.asarray(theory._log_ell_spline_matrix(ell_nodes, 1, lmax), dtype=jnp.float64)
    return cl_full.at[:, :, 1:].set(jnp.einsum("ijk,lk->ijl", cl_nodes, m_interp))
