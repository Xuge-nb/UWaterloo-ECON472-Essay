"""
orthogonality_demo.py -- what Neyman orthogonality buys, shown numerically.

    python orthogonality_demo.py

Take one very large sample from DGP A (N = 1,000,000, so sampling noise is
negligible) and replace the true nuisances by deliberately wrong ones,

    m_r = m0 + r * dm,   g_r = g0 + r * dg,   l_r = theta0 * m_r + g_r,

where the error direction h(X) = (X2^2 - 1)/sqrt(2) is exactly the shape a
linear learner misses in DGP A, with dm = 0.3 h and dg = 0.6 h.
Then estimate theta with two scores:

  orthogonal (partialling-out, what DoubleML uses)
      psi = (Y - l(X) - theta (D - m(X))) (D - m(X))
  naive plug-in (not orthogonal)
      psi = (Y - theta D - g(X)) D

and plot theta_hat(r) - theta_hat(0) against the size of the nuisance error.

Theory:  orthogonal bias  = r^2 E[dm (dl - theta0 dm)] / E[(V - r dm)^2]   (second order)
         naive bias       = -r E[dg m0] / E[D^2]                           (first order)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import THETA0
from dgp import simulate
from figures import INK, MUTED, _save

OUT = "outputs/figures"


def main(N=1_000_000, seed=11):
    s = simulate("A", N, 10, seed)
    h = (s.X[:, 1] ** 2 - 1) / np.sqrt(2)          # unit-variance error direction
    # In the population E[h V] = E[h U] = 0. In a finite sample these are O(N^-1/2)
    # and add a tiny first-order term that swamps r^2 when r is very small, so we
    # make them exactly zero in-sample (what cross-fitting achieves in expectation).
    Z = np.column_stack([np.ones(N), s.V, s.U])
    h = h - Z @ np.linalg.lstsq(Z, h, rcond=None)[0]
    h = h / h.std()
    dm, dg = 0.3 * h, 0.6 * h
    dl = THETA0 * dm + dg

    def orth(r):
        Dt = s.D - (s.m0 + r * dm)
        Yt = s.Y - (s.l0 + r * dl)
        return np.sum(Dt * Yt) / np.sum(Dt ** 2)

    def naive(r):
        return np.sum((s.Y - (s.g0 + r * dg)) * s.D) / np.sum(s.D ** 2)

    r_grid = np.linspace(-1, 1, 81)
    b_orth = np.array([orth(r) for r in r_grid]) - orth(0)
    b_naive = np.array([naive(r) for r in r_grid]) - naive(0)

    # theory curves
    # E[(V - r dm)^2] = 1 + r^2 E[dm^2] because V is independent of X
    t_orth = r_grid ** 2 * np.mean(dm * (dl - THETA0 * dm)) / (1 + r_grid ** 2 * np.mean(dm ** 2))
    t_naive = -r_grid * np.mean(dg * s.m0) / np.mean(s.D ** 2)

    # log-log: bias against the L2 size of the m-error, small r only
    r_small = np.logspace(-3, 0, 25)
    e_m = r_small * np.sqrt(np.mean(dm ** 2))
    lb_orth = np.abs([orth(r) - orth(0) for r in r_small])
    lb_naive = np.abs([naive(r) - naive(0) for r in r_small])
    slope_o = np.polyfit(np.log(e_m), np.log(lb_orth), 1)[0]
    slope_n = np.polyfit(np.log(e_m), np.log(lb_naive), 1)[0]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    ax = axes[0]
    ax.plot(r_grid, b_naive, color="#eb6834", lw=2, label="Naive plug-in score")
    ax.plot(r_grid, b_orth, color="#2a78d6", lw=2, label="Neyman-orthogonal score")
    ax.plot(r_grid, t_naive, color=INK, lw=0.8, ls=":")
    ax.plot(r_grid, t_orth, color=INK, lw=0.8, ls=":", label="Theory")
    ax.axhline(0, color=MUTED, lw=0.8); ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel(r"Size of nuisance error $r$  ($\hat m = m_0 + r\,\Delta m$, ...)")
    ax.set_ylabel(r"Bias in $\hat\theta$")
    ax.set_title("Flat at zero = orthogonal", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.loglog(e_m, lb_naive, color="#eb6834", lw=2, marker="o", ms=3,
              label=f"Naive: slope {slope_n:.2f}")
    ax.loglog(e_m, lb_orth, color="#2a78d6", lw=2, marker="s", ms=3,
              label=f"Orthogonal: slope {slope_o:.2f}")
    ax.set_xlabel(r"First-stage error $\|\hat m - m_0\|_2$ (log)")
    ax.set_ylabel(r"|Bias in $\hat\theta$| (log)")
    ax.set_title("Error x10 smaller -> bias x10 vs x100 smaller", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7.5)
    os.makedirs(OUT, exist_ok=True)
    _save(fig, OUT, "fig6_orthogonality_demo")

    print(f"log-log slope, orthogonal score : {slope_o:.2f}   (theory 2)")
    print(f"log-log slope, naive score      : {slope_n:.2f}   (theory 1)")
    for r in [0.1, 0.3, 1.0]:
        print(f"r = {r:3.1f}:  orthogonal bias = {orth(r) - orth(0):+.4f}   naive bias = {naive(r) - naive(0):+.4f}")
    print(f"Figure written to {OUT}/fig6_orthogonality_demo.(png|pdf)")


if __name__ == "__main__":
    main()
