"""Figures for the README: fields at four Rayleigh numbers and the grid study.

    python figures.py            # needs results.json from `python convection.py --study`
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from convection import REFERENCE, Cavity, richardson

OUT = Path("docs"); OUT.mkdir(exist_ok=True)
RAS = (1e3, 1e4, 1e5, 1e6)


def solve(ra, n=128):
    cav = Cavity(ra, 32); cav.run()
    while cav.n < n:
        cav = Cavity.refined_from(cav); cav.run()
    return cav


def streamfunction(cav):
    """psi on cell corners from u: d psi / dy = u."""
    psi = np.zeros((cav.n + 1, cav.n + 1))
    psi[:, 1:] = np.cumsum(cav.u, axis=1) * cav.h
    return psi


def fields_figure(cavs):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2), constrained_layout=True)
    for k, (ra, cav) in enumerate(zip(RAS, cavs)):
        n, h = cav.n, cav.h
        xc = (np.arange(n) + 0.5) * h
        xe = np.linspace(0, 1, n + 1)
        ax = axes[0, k]
        cf = ax.contourf(xc, xc, cav.T.T, levels=np.linspace(0, 1, 21), cmap="RdBu_r")
        ax.contour(xc, xc, cav.T.T, levels=np.linspace(0.05, 0.95, 10), colors="k", linewidths=0.5)
        ax.set_title(f"Ra = {ra:.0e}  ·  isotherms")
        ax = axes[1, k]
        psi = streamfunction(cav)
        lv = np.linspace(psi.min(), psi.max(), 16)[1:-1] if psi.max() > psi.min() else 10
        ax.contour(xe, xe, psi.T, levels=lv, colors="#1f4e79", linewidths=0.9, linestyles="solid")
        ax.set_title(f"streamlines  ·  Nu = {cav.result().nu:.3f}")
        for a in axes[:, k]:
            a.set_aspect("equal"); a.set_xticks([0, 0.5, 1]); a.set_yticks([0, 0.5, 1])
            a.axvline(0, color="#c0392b", lw=4); a.axvline(1, color="#2e86c1", lw=4)
    fig.colorbar(cf, ax=axes[0, :], shrink=0.8, label="T")
    fig.suptitle("Natural convection in a differentially heated square cavity (air, Pr = 0.71) — hot wall left, cold wall right — 128² grid",
                 fontsize=12)
    fig.savefig(OUT / "fields.png", dpi=110)
    plt.close(fig)


def study_figure(rows):
    by = {}
    for r in rows:
        by.setdefault(r["ra"], []).append(r)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    ras = sorted(by)
    best = [sorted(by[ra], key=lambda r: r["n"])[-1] for ra in ras]
    a1.loglog(ras, [REFERENCE[ra]["nu"] for ra in ras], "s", ms=11, mfc="none", color="k", label="de Vahl Davis (1983)")
    a1.loglog(ras, [b["nu"] for b in best], "o", color="#c2410c", ms=6, label=f"this solver, N = {best[0]['n']}")
    hi = [b for b in best if b["ra"] >= 1e4]
    p, logc = np.polyfit(np.log10([b["ra"] for b in hi]), np.log10([b["nu"] for b in hi]), 1)
    rr = np.logspace(3.6, 6.3, 50)
    a1.loglog(rr, 10**logc * rr**p, "--", color="#888", lw=1,
              label=f"power-law fit, Ra ≥ 1e4: Nu = {10**logc:.3f} Ra$^{{{p:.3f}}}$")
    a1.set_xlabel("Rayleigh number Ra"); a1.set_ylabel("mean Nusselt number, hot wall")
    a1.grid(True, which="both", alpha=.3); a1.legend(frameon=False)
    a1.set_title("Heat transfer vs Rayleigh number")
    for ra, c in zip(ras, ["#555", "#2e86c1", "#27ae60", "#c2410c"]):
        rs = sorted(by[ra], key=lambda r: r["n"])
        hs = [1 / r["n"] for r in rs]
        _, nu_ex = richardson(rs[-3]["nu"], rs[-2]["nu"], rs[-1]["nu"])
        err = [abs(r["nu"] - nu_ex) / nu_ex for r in rs]
        a2.loglog(hs, err, "o-", color=c, label=f"Ra = {ra:.0e}")
    h = np.array([1 / 32, 1 / 256])
    a2.loglog(h, 0.2 * (h / h[0]) ** 2, "k:", label="slope 2 (second order)")
    a2.set_xlabel("grid spacing h = 1/N"); a2.set_ylabel("|Nu − Nu$_{extrapolated}$| / Nu$_{extrapolated}$")
    a2.grid(True, which="both", alpha=.3); a2.legend(frameon=False)
    a2.set_title("Grid convergence of the mean Nusselt number")
    fig.savefig(OUT / "study.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    rows = json.loads(Path("results.json").read_text())
    study_figure(rows)
    cavs = [solve(ra) for ra in RAS]
    fields_figure(cavs)
    print("figures written to docs/")
