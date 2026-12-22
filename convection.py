"""
Natural convection in a differentially heated square cavity
(de Vahl Davis 1983 benchmark), solved from scratch.

Non-dimensional Boussinesq equations, lengths scaled by the cavity side L,
velocities by alpha / L, time by L^2 / alpha:

    du/dt + (u . grad) u = -grad p + Pr lap u + Ra Pr T e_y
    div u = 0
    dT/dt + u . grad T   = lap T

Walls: T = 1 on the left (x = 0), T = 0 on the right, adiabatic top and
bottom, no slip everywhere.

Numerics: staggered (MAC) grid, second-order central differences in
conservative form, explicit time marching with a Chorin projection. The
pressure Poisson equation is solved exactly with a discrete cosine
transform, so each step costs O(N^2 log N).

Usage:
    python convection.py --ra 1e5 --n 128
    python convection.py --study            # full benchmark table
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, asdict

import numpy as np
from scipy.fft import dctn, idctn

# de Vahl Davis (1983), Int. J. Numer. Methods Fluids 3, 249-264, Tables I-IV.
# u_max on the vertical mid-plane (and its y), v_max on the horizontal
# mid-plane (and its x), mean Nusselt number on the hot wall, and the
# maximum local Nusselt number on the hot wall (and its y).
REFERENCE = {
    1e3: dict(u_max=3.649, y_u=0.813, v_max=3.697, x_v=0.178, nu=1.118, nu_max=1.505, y_nu=0.092),
    1e4: dict(u_max=16.178, y_u=0.823, v_max=19.617, x_v=0.119, nu=2.243, nu_max=3.528, y_nu=0.143),
    1e5: dict(u_max=34.73, y_u=0.855, v_max=68.59, x_v=0.066, nu=4.519, nu_max=7.717, y_nu=0.081),
    1e6: dict(u_max=64.63, y_u=0.850, v_max=219.36, x_v=0.0379, nu=8.800, nu_max=17.925, y_nu=0.0378),
}

# Le Quere (1991), Comput. Fluids 20, 29-41: high-accuracy pseudo-spectral mean
# Nusselt numbers, used here for Ra = 1e6 and beyond the de Vahl Davis range.
LE_QUERE_NU = {1e6: 8.8252, 1e7: 16.5231, 1e8: 30.2251}


@dataclass
class Result:
    ra: float
    n: int
    t: float
    steps: int
    u_max: float
    y_u: float
    v_max: float
    x_v: float
    nu: float          # mean Nusselt number, hot wall
    nu_mid: float      # mean Nusselt number through the vertical mid-plane
    nu_max: float
    y_nu: float
    seconds: float


class Cavity:
    def __init__(self, ra: float, n: int = 64, pr: float = 0.71):
        if n < 4 or n % 2:
            raise ValueError("n must be even: the benchmark profiles are read on the mid-planes, "
                             "which lie on cell faces only then")
        self.ra, self.n, self.pr = ra, n, pr
        self.h = 1.0 / n
        self.u = np.zeros((n + 1, n))        # x-velocity on vertical faces
        self.v = np.zeros((n, n + 1))        # y-velocity on horizontal faces
        x = (np.arange(n) + 0.5) * self.h
        self.T = np.tile(1.0 - x[:, None], (1, n))   # start from pure conduction
        k = np.arange(n)
        lam = (2 * np.cos(np.pi * k / n) - 2) / self.h**2
        self.lap_eig = lam[:, None] + lam[None, :]
        self.lap_eig[0, 0] = 1.0
        self.t = 0.0
        self.steps = 0

    @classmethod
    def refined_from(cls, coarse: "Cavity") -> "Cavity":
        """Start a 2x finer run from a converged coarse solution (grid sequencing)."""
        fine = cls(coarse.ra, 2 * coarse.n, coarse.pr)
        fine.T = np.kron(coarse.T, np.ones((2, 2)))
        uc = np.repeat(coarse.u, 2, axis=1)                    # (n+1, 2n)
        fine.u[0::2, :] = uc
        fine.u[1::2, :] = 0.5 * (uc[:-1, :] + uc[1:, :])
        vc = np.repeat(coarse.v, 2, axis=0)                    # (2n, n+1)
        fine.v[:, 0::2] = vc
        fine.v[:, 1::2] = 0.5 * (vc[:, :-1] + vc[:, 1:])
        return fine

    # --- time step --------------------------------------------------------
    def stable_dt(self) -> float:
        h = self.h
        dt_diff = 0.24 * h * h / max(self.pr, 1.0)
        umax = max(np.abs(self.u).max(), np.abs(self.v).max(), 1e-12)
        dt_adv = 0.5 * h / umax
        dt_fe = 1.8 * min(self.pr, 1.0) / umax**2     # forward-Euler limit for central advection
        return min(dt_diff, dt_adv, dt_fe)

    def step(self, dt: float) -> float:
        n, h, pr = self.n, self.h, self.pr
        u, v, T = self.u, self.v, self.T

        # ghost-padded fields (no slip: tangential ghost = -interior)
        ug = np.zeros((n + 1, n + 2)); ug[:, 1:-1] = u; ug[:, 0] = -u[:, 0]; ug[:, -1] = -u[:, -1]
        vg = np.zeros((n + 2, n + 1)); vg[1:-1, :] = v; vg[0, :] = -v[0, :]; vg[-1, :] = -v[-1, :]
        Tg = np.empty((n + 2, n + 2)); Tg[1:-1, 1:-1] = T
        Tg[0, 1:-1] = 2.0 - T[0, :]          # T = 1 on the hot wall
        Tg[-1, 1:-1] = -T[-1, :]             # T = 0 on the cold wall
        Tg[:, 0] = Tg[:, 1]; Tg[:, -1] = Tg[:, -2]   # adiabatic

        # u-momentum on interior vertical faces i = 1..n-1
        uc = 0.5 * (u[1:, :] + u[:-1, :])                       # cell centres (n, n)
        duu = (uc[1:, :] ** 2 - uc[:-1, :] ** 2) / h
        u_cor = 0.5 * (ug[1:-1, 1:] + ug[1:-1, :-1])            # corners (n-1, n+1)
        v_cor = 0.5 * (v[1:, :] + v[:-1, :])                    # corners (n-1, n+1)
        dvu = (u_cor * v_cor)[:, 1:] - (u_cor * v_cor)[:, :-1]
        dvu /= h
        lap_u = (ug[2:, 1:-1] + ug[:-2, 1:-1] + ug[1:-1, 2:] + ug[1:-1, :-2] - 4 * ug[1:-1, 1:-1]) / h**2
        u_new = u.copy()
        u_new[1:-1, :] += dt * (-duu - dvu + pr * lap_u)

        # v-momentum on interior horizontal faces j = 1..n-1
        vc = 0.5 * (v[:, 1:] + v[:, :-1])
        dvv = (vc[:, 1:] ** 2 - vc[:, :-1] ** 2) / h
        v_cor2 = 0.5 * (vg[1:, 1:-1] + vg[:-1, 1:-1])           # corners (n+1, n-1)
        u_cor2 = 0.5 * (u[:, 1:] + u[:, :-1])                   # corners (n+1, n-1)
        duv = ((u_cor2 * v_cor2)[1:, :] - (u_cor2 * v_cor2)[:-1, :]) / h
        lap_v = (vg[2:, 1:-1] + vg[:-2, 1:-1] + vg[1:-1, 2:] + vg[1:-1, :-2] - 4 * vg[1:-1, 1:-1]) / h**2
        buoy = self.ra * pr * 0.5 * (T[:, 1:] + T[:, :-1])
        v_new = v.copy()
        v_new[:, 1:-1] += dt * (-duv - dvv + pr * lap_v + buoy)

        # energy: conservative advection fluxes on faces, walls carry no advective flux
        fx = u[1:-1, :] * 0.5 * (T[1:, :] + T[:-1, :])
        fy = v[:, 1:-1] * 0.5 * (T[:, 1:] + T[:, :-1])
        adv = np.zeros_like(T)
        adv[:-1, :] += fx; adv[1:, :] -= fx
        adv[:, :-1] += fy; adv[:, 1:] -= fy
        adv /= h
        lap_T = (Tg[2:, 1:-1] + Tg[:-2, 1:-1] + Tg[1:-1, 2:] + Tg[1:-1, :-2] - 4 * T) / h**2
        T_new = T + dt * (-adv + lap_T)

        # projection: lap phi = div u* / dt, then u = u* - dt grad phi
        div = (u_new[1:, :] - u_new[:-1, :] + v_new[:, 1:] - v_new[:, :-1]) / h
        phi = idctn(dctn(div / dt, type=2, norm="ortho", workers=2) / self.lap_eig,
                    type=2, norm="ortho", workers=2)
        u_new[1:-1, :] -= dt * (phi[1:, :] - phi[:-1, :]) / h
        v_new[:, 1:-1] -= dt * (phi[:, 1:] - phi[:, :-1]) / h

        change = np.abs(T_new - T).max() / dt
        self.u, self.v, self.T = u_new, v_new, T_new
        self.t += dt
        self.steps += 1
        return change

    # --- diagnostics ------------------------------------------------------
    def divergence(self) -> float:
        h = self.h
        return float(np.abs((self.u[1:, :] - self.u[:-1, :] + self.v[:, 1:] - self.v[:, :-1]) / h).max())

    def local_nu_hot(self) -> np.ndarray:
        T0, T1 = self.T[0, :], self.T[1, :]
        return (8.0 - 9.0 * T0 + T1) / (3.0 * self.h)        # -dT/dx at x = 0, 2nd order

    def mean_nu_mid(self) -> float:
        m = self.n // 2
        Tf = 0.5 * (self.T[m - 1, :] + self.T[m, :])
        dTdx = (self.T[m, :] - self.T[m - 1, :]) / self.h
        return float(np.mean(self.u[m, :] * Tf - dTdx))

    @staticmethod
    def _peak(values: np.ndarray, coords: np.ndarray) -> tuple[float, float]:
        """Maximum with a parabolic fit through the three samples around it."""
        k = int(np.argmax(values))
        if 0 < k < len(values) - 1:
            y0, y1, y2 = values[k - 1], values[k], values[k + 1]
            den = y0 - 2 * y1 + y2
            d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            hgrid = coords[1] - coords[0]
            return float(y1 - 0.25 * (y0 - y2) * d), float(coords[k] + d * hgrid)
        return float(values[k]), float(coords[k])

    def result(self, seconds: float = 0.0) -> Result:
        n, h = self.n, self.h
        yc = (np.arange(n) + 0.5) * h
        u_max, y_u = self._peak(self.u[n // 2, :], yc)            # vertical mid-plane x = 0.5
        v_max, x_v = self._peak(self.v[:, n // 2], yc)            # horizontal mid-plane y = 0.5
        nl = self.local_nu_hot()
        nu_max, y_nu = self._peak(nl, yc)
        return Result(self.ra, n, self.t, self.steps, u_max, y_u, v_max, x_v,
                      float(nl.mean()), self.mean_nu_mid(), nu_max, y_nu, seconds)

    def run(self, tol: float = 1e-4, t_max: float = 3.0, check_every: int = 200,
            callback=None) -> Result:
        t0 = time.time()
        while self.t < t_max:
            dt = self.stable_dt()
            change = self.step(dt)
            if callback is not None:
                callback(self)
            if self.steps % check_every == 0 and change < tol:
                break
        return self.result(time.time() - t0)


def richardson(f_coarse: float, f_mid: float, f_fine: float, r: float = 2.0):
    """Observed order p and extrapolated value from three grids refined by r."""
    num, den = f_mid - f_coarse, f_fine - f_mid
    if den == 0 or num / den <= 0:
        return None, f_fine
    p = np.log(num / den) / np.log(r)
    return float(p), float(f_fine + (f_fine - f_mid) / (r**p - 1))


def study(grids=(32, 64, 128), ras=(1e3, 1e4, 1e5, 1e6), out="results.json") -> list[dict]:
    """Every Ra on every grid; each finer grid starts from the converged coarser one."""
    rows = []
    for ra in ras:
        cav = None
        for n in grids:
            cav = Cavity(ra, n) if cav is None else Cavity.refined_from(cav)
            while cav.n < n:
                cav = Cavity.refined_from(cav)
            r = cav.run()
            rows.append(asdict(r))
            ref = REFERENCE.get(ra, {})
            print(f"Ra={ra:.0e} N={n:4d}  Nu={r.nu:.4f} (dVD {ref.get('nu', '-')}, LQ {LE_QUERE_NU.get(ra, '-')})  "
                  f"u_max={r.u_max:.3f} (ref {ref.get('u_max', '-')})  v_max={r.v_max:.3f} (ref {ref.get('v_max', '-')})  "
                  f"Nu_mid={r.nu_mid:.4f}  t={r.t:.3f}  {r.seconds:.0f}s", flush=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ra", type=float, default=1e5)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--study", action="store_true")
    ap.add_argument("--grids", default="32,64,128")
    a = ap.parse_args()
    if a.study:
        study(tuple(int(g) for g in a.grids.split(",")))
    else:
        r = Cavity(a.ra, a.n).run()
        print(json.dumps(asdict(r), indent=1))


if __name__ == "__main__":
    main()
