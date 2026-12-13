"""Truth galaxies with radially varying isophote shapes, rendered independently of the Tractor.

A galaxy is a sum of components. Each component has a Sersic profile in the elliptical
radius a (semi-major axis, the Tractor convention for r_e) and an isophote shape that may
change with a: a complex ellipticity eps(a) = (1-q)/(1+q) exp(2 i phi), the Tractor's
e = (a-b)/(a+b) convention, with phi measured from the +u axis (east) toward +v (north).
A pixel's a solves a = ell_radius(u, v; eps(a)), found by bisection.

The ring-response kernel perturbs eps(a) by eps_pert * W_k(a / r_ref), with W_k hat
functions in ln a that sum to one, so the perturbations of all shells together equal a
global change of shape.
"""
import numpy as np


def sersic_b(n):
    # Ciotti & Bertin 1999 asymptotic expansion
    return 2 * n - 1 / 3 + 4 / (405 * n) + 46 / (25515 * n ** 2)


def ell_radius(u, v, eps):
    """Elliptical (semi-major) radius of offsets (u, v) for complex ellipticity eps."""
    e = np.abs(eps)
    q = (1 - e) / (1 + e)
    phi = 0.5 * np.angle(eps)
    c, s = np.cos(phi), np.sin(phi)
    x = c * u + s * v
    y = -s * u + c * v
    return np.sqrt(x ** 2 + (y / q) ** 2)


def solve_a(u, v, eps_of_a, qmin=0.05, iters=48):
    """Semi-major radius a of the isophote through each (u, v) when the shape varies with a."""
    r = np.hypot(u, v)
    lo = np.zeros_like(r)
    hi = r / qmin + 1e-9
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = ell_radius(u, v, eps_of_a(mid)) - mid
        pos = f > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    return 0.5 * (lo + hi)


class Shells:
    """Hat functions in ln(a / r_ref): a partition of unity over a."""

    def __init__(self, nodes):
        self.nodes = np.asarray(nodes, float)
        self.ln = np.log(self.nodes)

    def __len__(self):
        return len(self.nodes)

    def weight(self, k, x):
        """W_k(x), x = a / r_ref."""
        lx = np.log(np.maximum(x, 1e-12))
        ln = self.ln
        w = np.zeros_like(lx)
        if k > 0:
            m = (lx >= ln[k - 1]) & (lx <= ln[k])
            w = np.where(m, (lx - ln[k - 1]) / (ln[k] - ln[k - 1]), w)
        else:
            w = np.where(lx <= ln[0], 1.0, w)
        if k < len(ln) - 1:
            m = (lx > ln[k]) & (lx < ln[k + 1])
            w = np.where(m, (ln[k + 1] - lx) / (ln[k + 1] - ln[k]), w)
        else:
            w = np.where(lx >= ln[-1], 1.0, w)
        return w


class Component:
    """Sersic component; shape eps(a) given by a callable of a in arcsec."""

    def __init__(self, n, re, eps_of_a, sed):
        self.n, self.re, self.eps_of_a = n, re, eps_of_a
        self.sed = dict(sed)  # band -> fraction of the galaxy's flux in this band carried by this component (unnormalised)

    def profile(self, a):
        b = sersic_b(self.n)
        return np.exp(-b * ((a / self.re) ** (1 / self.n) - 1))

    def norm(self):
        """Integral of profile over the plane for a round (q = 1) shape: 2 pi n re^2 e^b / b^(2n) Gamma(2n)."""
        from scipy.special import gamma
        b = sersic_b(self.n)
        return 2 * np.pi * self.n * self.re ** 2 * np.exp(b) / b ** (2 * self.n) * gamma(2 * self.n)


class Galaxy:
    """Sum of components. flux[band] is the total flux (nanomaggies) in each band.
    The pert hook adds eps_pert * W_k(a / r_ref) to every component's shape."""

    def __init__(self, comps, flux, r_ref):
        self.comps, self.flux, self.r_ref = comps, dict(flux), r_ref
        self.pert = None  # (shells, k, complex eps_pert)
        self.shear = None  # complex reduced shear g1 + i g2 in the (u, v) frame, applied before the PSF

    def eps_fn(self, comp):
        if self.pert is None:
            return comp.eps_of_a
        shells, k, de = self.pert
        return lambda a: comp.eps_of_a(a) + de * shells.weight(k, a / self.r_ref)

    def surface_brightness(self, u, v, band):
        """Surface brightness (nanomaggies / arcsec^2) at offsets u, v (arcsec) in band.
        Each component is normalised with its q at r_e, so its flux is exact for constant shapes
        and close to the nominal value for slowly varying ones."""
        if self.shear is not None:
            # lensing: the image at theta shows the source at beta = A theta, A = [[1-g1, -g2], [-g2, 1+g1]];
            # a round source then appears elongated along u for g1 > 0 (det A = 1 - |g|^2, flux kept by
            # the block normalisation)
            g1, g2 = self.shear.real, self.shear.imag
            u, v = (1 - g1) * u - g2 * v, -g2 * u + (1 + g1) * v
        out = np.zeros_like(u)
        tot = sum(c.sed[band] for c in self.comps)
        for c in self.comps:
            eps = self.eps_fn(c)
            a = solve_a(u, v, eps)
            e0 = np.abs(c.eps_of_a(np.array(c.re)))
            q0 = (1 - e0) / (1 + e0)
            out += self.flux[band] * c.sed[band] / tot * c.profile(a) / (c.norm() * q0)
        return out


def logistic_eps(e_in, e_out, a_mid, width):
    """Shape varying smoothly from e_in (centre) to e_out (outside), logistic in ln a."""
    e_in, e_out = complex(e_in), complex(e_out)

    def f(a):
        t = 1 / (1 + np.exp(-(np.log(np.maximum(a, 1e-9) / a_mid)) / width))
        return e_in + (e_out - e_in) * t
    return f


def twist_eps(e, phi_in, phi_out, a_mid, width):
    """Constant |e| with position angle rotating from phi_in to phi_out (radians)."""
    def f(a):
        t = 1 / (1 + np.exp(-(np.log(np.maximum(a, 1e-9) / a_mid)) / width))
        return e * np.exp(2j * (phi_in + (phi_out - phi_in) * t))
    return f


def const_eps(eps):
    eps = complex(eps)
    return lambda a: np.full(np.shape(a), eps, complex) if np.ndim(a) else eps


def q_to_e(q):
    return (1 - q) / (1 + q)
