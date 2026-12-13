"""Log-COSEBIs (Schneider, Eifler & Krause 2010) on [theta_min, theta_max], for the G5 B-mode null.

T+_n is a polynomial of degree n+1 in z = ln(theta/theta_min) with  int theta T+ dtheta = int theta^3 T+ dtheta = 0,
orthonormal under (1/(theta_max - theta_min)) int theta T+_n T+_m dtheta; T- follows from T+ (Schneider, van Waerbeke &
Mellier 2002):  T-(theta) = T+(theta) + int_{theta_min}^theta dt t T+(t) (4/theta^2 - 12 t^2/theta^4).
Then E_n, B_n = 1/2 int theta dtheta [T+ xi+ +- T- xi-].  Double precision is ample for n <= 8.

  python cosebis.py    -> validation: B_n of a pure-E xi+- from the v2 theory EE, against E_n
"""
import numpy as np
from scipy.special import eval_legendre


class LogCOSEBIs:
    def __init__(self, tmin, tmax, N, ngrid=200001):
        """tmin, tmax in radians"""
        self.tmin, self.tmax, self.N = tmin, tmax, N
        zmax = np.log(tmax / tmin); z = np.linspace(0, zmax, ngrid); th = tmin * np.exp(z)
        P = np.array([eval_legendre(j, 2 * z / zmax - 1) for j in range(N + 2)])
        integ = lambda f: np.trapz(f, th, axis=-1)
        C = np.array([integ(th * P), integ(th ** 3 * P)])                 # the two constraints on each P_j
        U = []
        for j in range(2, N + 2):                                          # degree-j polynomial meeting both constraints
            ab = np.linalg.solve(C[:, :2], -C[:, j]); U.append(P[j] + ab[0] * P[0] + ab[1] * P[1])
        T = []
        for u in U:                                                        # nested Gram-Schmidt, weight theta dtheta
            for t in T: u = u - integ(th * u * t) / (tmax - tmin) * t
            T.append(u / np.sqrt(integ(th * u * u) / (tmax - tmin)))
        self.th, self.Tp = th, np.array(T)
        cum = lambda f: np.concatenate([np.zeros((f.shape[0], 1)), np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(th), 1)], 1)
        I1, I3 = cum(th * self.Tp), cum(th ** 3 * self.Tp)
        self.Tm = self.Tp + 4 * I1 / th ** 2 - 12 * I3 / th ** 4
        self.constraint_residual = np.abs(np.array([integ(th * self.Tp), integ(th ** 3 * self.Tp) / tmax ** 2])).max()

    def filters(self, theta):
        return (np.array([np.interp(theta, self.th, t) for t in self.Tp]), np.array([np.interp(theta, self.th, t) for t in self.Tm]))

    def operator(self, theta, dtheta):
        """(Op+, Op-) with E = Op+ xi+ + Op- xi-, B = Op+ xi+ - Op- xi-, for xi given at bin centres theta of widths
        dtheta (radians), restricted to [tmin, tmax]."""
        tp, tm = self.filters(theta); inside = (theta >= self.tmin) & (theta <= self.tmax)
        w = 0.5 * theta * dtheta * inside
        return tp * w, tm * w


def theory_xi(theta, path='/project/6001537/cmurray/unions_shear_systematics/out/theory_v2.0.0.npz'):
    """pure-E xi+ and xi- of the v2 theory EE (power law beyond the computed ell range), theta in radians"""
    from scipy.special import jv
    th = np.load(path); cl = th['EE_00']; L = np.arange(cl.size)
    ll = np.arange(2, 100001, dtype=float)
    s = np.polyfit(np.log(L[-300:]), np.log(cl[-300:]), 1)
    c = np.where(ll < cl.size, np.interp(ll, L, cl), np.exp(np.polyval(s, np.log(ll))))
    xp = np.array([np.sum(ll * c * jv(0, ll * t)) for t in theta]) / (2 * np.pi)
    xm = np.array([np.sum(ll * c * jv(4, ll * t)) for t in theta]) / (2 * np.pi)
    return xp, xm


if __name__ == '__main__':
    am = np.radians(1 / 60)
    K = LogCOSEBIs(1 * am, 250 * am, 6)
    print('constraint residual (should be ~0):', K.constraint_residual)
    edges = np.geomspace(1 * am, 250 * am, 1001); theta = np.sqrt(edges[1:] * edges[:-1]); dth = np.diff(edges)
    xp, xm = theory_xi(theta)
    op, om = K.operator(theta, dth)
    E, B = op @ xp + om @ xm, op @ xp - om @ xm
    for n in range(6): print(f'n={n + 1}  E {E[n]:+.4e}  B {B[n]:+.4e}  |B/E| {abs(B[n] / E[n]):.2e}')
    print('PASS' if np.all(np.abs(B) < 0.01 * np.abs(E)) else 'FAIL', '(|B_n| < 1% |E_n| for every n)')
