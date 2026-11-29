"""
remainder.py -- how much of the DML bias and coverage loss the second-order
term of the Neyman-orthogonal score explains.

    python remainder.py                              # outputs/pilot_raw.csv
    python remainder.py outputs/main_raw.csv         # later, for the main run

Uses the per-replication decomposition written by run_simulation.run_one:

    theta_hat - theta0 = oracle_term + cross_term + second_order

Outputs (next to the input CSV):
  remainder_summary.csv            grid-point table incl. cov_pred
  figures/fig4_bias_vs_second_order.{png,pdf}
  figures/fig5_coverage_two_proxies.{png,pdf}
and prints three diagnostics:
  * corr(observed bias, mean second-order term)         -> should be close to 1
  * mean |coverage - cov_pred|                           -> how well bias alone explains coverage
  * Spearman(coverage, R_nuis) vs Spearman(coverage, |2nd/sd|)
"""
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from figures import STYLE, INK, MUTED, _save
from summarize import summarize, Z975


def coverage_curve(x):
    """Coverage of theta_hat +/- 1.96 sd when theta_hat ~ N(theta0 + x*sd, sd^2)."""
    return norm.cdf(Z975 - x) + norm.cdf(-Z975 - x)


def fig_bias(s, out):
    d = s[s.learner != "oracle"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    lim = max(d.bias.max(), d.second_order.max()) * 1.08
    lo = min(0, d.bias.min(), d.second_order.min()) - 0.01
    ax.plot([lo, lim], [lo, lim], color=MUTED, lw=1, ls="--", zorder=0)
    ax.text(lim * 0.55, lim * 0.46, "45° line", ha="left", color=MUTED, fontsize=8)
    for lrn in ["linear", "spline", "nn"]:
        st = STYLE[lrn]
        for dgp, face in [("A", st["color"]), ("B", "white")]:
            q = d[(d.learner == lrn) & (d.dgp == dgp)]
            ax.scatter(q.second_order, q.bias, marker=st["marker"], s=38, facecolor=face,
                       edgecolor=st["color"], linewidth=1.4, label=f"{st['label']}, DGP {dgp}")
    r = np.corrcoef(d.bias, d.second_order)[0, 1]
    ax.set_xlim(lo, lim); ax.set_ylim(lo, lim)
    ax.set_xlabel(r"Mean second-order term  $\overline{\hat R_2}$")
    ax.set_ylabel(r"Monte Carlo bias  $\overline{\hat\theta}-\theta_0$")
    ax.set_title(f"Bias is the second-order term (corr = {r:.3f})", loc="left", fontsize=9, color=INK)
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    _save(fig, out, "fig4_bias_vs_second_order")


def fig_two_proxies(s, out):
    d = s[s.learner != "oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True)
    panels = [
        ("R_nuis", r"Upper-bound proxy $\sqrt{n}\,e_m(e_m+e_l)$ (log)", True),
        ("2nd_order/sd", r"Exact second-order term / sd($\hat\theta$)", False),
    ]
    for ax, (col, xl, logx) in zip(axes, panels):
        for lrn in ["linear", "spline", "nn"]:
            st = STYLE[lrn]
            for dgp, face in [("A", st["color"]), ("B", "white")]:
                q = d[(d.learner == lrn) & (d.dgp == dgp)]
                ax.scatter(q[col], q.coverage, marker=st["marker"], s=36, facecolor=face,
                           edgecolor=st["color"], linewidth=1.4, label=f"{st['label']}, DGP {dgp}")
        if not logx:
            x = np.linspace(min(0, d[col].min()) - 0.2, d[col].max() * 1.05, 300)
            ax.plot(x, coverage_curve(x), color=INK, lw=1.2,
                    label="Normal theory: bias only")
        ax.axhline(0.95, color=INK, lw=0.8, ls=":")
        if logx:
            ax.set_xscale("log")
            fmt = plt.FuncFormatter(lambda v, _: f"{v:g}")
            ax.xaxis.set_major_formatter(fmt)
            ax.xaxis.set_minor_formatter(fmt)
        rho = spearmanr(d.coverage, d[col].abs())[0]
        ax.set_title(f"Spearman with coverage: {rho:.2f}", loc="left", fontsize=9, color=INK)
        ax.set_xlabel(xl)
    axes[0].set_ylabel("Coverage of 95% CI")
    axes[0].set_ylim(-0.03, 1.03)
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, -0.16))
    _save(fig, out, "fig5_coverage_two_proxies")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/pilot_raw.csv"
    base = os.path.dirname(path) or "."
    out = os.path.join(base, "figures")
    os.makedirs(out, exist_ok=True)

    raw = pd.read_csv(path)
    s = summarize(raw)
    s.to_csv(os.path.join(base, "remainder_summary.csv"), index=False)
    fig_bias(s, out)
    fig_two_proxies(s, out)

    d = s[s.learner != "oracle"]
    print(f"corr(bias, second-order term)          = {np.corrcoef(d.bias, d.second_order)[0, 1]:.3f}")
    print(f"mean |coverage - cov_pred|             = {(d.coverage - d.cov_pred).abs().mean():.3f}")
    print(f"Spearman(coverage, R_nuis)             = {spearmanr(d.coverage, d.R_nuis)[0]:.3f}")
    print(f"Spearman(coverage, |2nd_order/sd|)     = {spearmanr(d.coverage, d['2nd_order/sd'].abs())[0]:.3f}")
    if "decomp_check" in raw:
        print(f"max |decomposition check| over reps    = {raw['decomp_check'].abs().max():.2e}")
    pd.set_option("display.width", 250)
    cols = ["dgp", "n", "p", "learner", "coverage", "cov_pred", "bias", "second_order",
            "2nd_order/sd", "R_nuis"]
    print(d[cols].round(3).to_string(index=False))
    print(f"\nFigures written to {out}/")
