"""
app401k_diagnostic.py -- why does linear regression give a smaller 401(k) effect?

    python app401k_diagnostic.py --data outputs/PVW_data.dta [--seed 1000]

The true nuisance functions are unknown in real data, so this uses a flexible
learner (the ReLU network, and separately the additive spline) as the
reference. On one 5-fold split, with ref = reference learner and lin = linear:

    a = m_ref - m_lin,   b = l_ref - l_lin,   eps_ref = Y~_ref - theta_ref * D~_ref

and the exact identity of Section 3.4 (with the reference in place of the truth)

    theta_lin - theta_ref = [ E_n(D~_ref eps_ref)              (= 0 by construction)
                            + E_n(a eps_ref) + E_n(D~_ref (b - theta_ref a))   cross terms
                            + E_n(a (b - theta_ref a)) ] / J_lin                second-order term

If the second-order term accounts for the gap, linear regression misses the same
feature of E[D|X] and of the implied g(X) -- the DGP A mechanism -- and the table
by income decile shows where.

Outputs: outputs/app401k_diagnostic.md, outputs/figures/fig8_401k_misfit.{png,pdf}
"""
import argparse
import os
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import doubleml as dml

from config import N_FOLDS
from application_401k import load_data, make, X_COLS, Y_COL, D_COL


def oof(df, learner, seed):
    X, y, d = df[X_COLS].to_numpy(float), df[Y_COL].to_numpy(float), df[D_COL].to_numpy(float)
    m = dml.DoubleMLPLR(dml.DoubleMLData.from_arrays(X, y, d), make(learner, seed), make(learner, seed),
                        n_folds=N_FOLDS, score="partialling out", draw_sample_splitting=False)
    m.set_sample_splitting([(tr, te) for tr, te in KFold(N_FOLDS, shuffle=True, random_state=seed).split(X)])
    m.fit(store_predictions=True)
    return float(m.coef[0]), m.predictions["ml_m"][:, 0, 0], m.predictions["ml_l"][:, 0, 0]


def decompose(df, lin, ref):
    y, d = df[Y_COL].to_numpy(float), df[D_COL].to_numpy(float)
    th_l, m_l, l_l = lin
    th_r, m_r, l_r = ref
    Dt_l, Dt_r = d - m_l, d - m_r
    eps_r = (y - l_r) - th_r * Dt_r
    a, b = m_r - m_l, l_r - l_l
    r = b - th_r * a                              # = g_ref - g_lin (implied g)
    J = np.mean(Dt_l ** 2)
    parts = {
        "reference score term": np.mean(Dt_r * eps_r) / J,
        "cross terms": (np.mean(a * eps_r) + np.mean(Dt_r * r)) / J,
        "second-order term": np.mean(a * r) / J,
    }
    parts["sum"] = sum(parts.values())
    parts["theta_lin - theta_ref"] = th_l - th_r
    parts["corr(a, g_ref - g_lin)"] = np.corrcoef(a, r)[0, 1]
    return parts, a, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--seed", type=int, default=1000)
    arg = ap.parse_args()
    df = load_data(arg.data)
    lin = oof(df, "linear", arg.seed)
    refs = {"spline": oof(df, "spline", arg.seed), "nn": oof(df, "nn", arg.seed)}

    lines = [f"Split seed {arg.seed}. theta: linear {lin[0]:,.0f}, spline {refs['spline'][0]:,.0f}, "
             f"network {refs['nn'][0]:,.0f}\n",
             "| Component (US$) | Reference = spline | Reference = network |", "| --- | --- | --- |"]
    res = {k: decompose(df, lin, v) for k, v in refs.items()}
    for key in ["reference score term", "cross terms", "second-order term", "sum", "theta_lin - theta_ref"]:
        lines.append(f"| {key} | {res['spline'][0][key]:,.0f} | {res['nn'][0][key]:,.0f} |")
    key = "corr(a, g_ref - g_lin)"
    lines.append(f"| {key} | {res['spline'][0][key]:.2f} | {res['nn'][0][key]:.2f} |")

    # where the two misfits sit: by income decile (reference = network)
    _, a, r = res["nn"]
    dec = pd.qcut(df["inc"], 10, labels=False)
    tab = pd.DataFrame({"decile": dec + 1, "inc": df["inc"], "a": a, "r": r}).groupby("decile").agg(
        income_median=("inc", "median"), m_gap=("a", "mean"), g_gap=("r", "mean"))
    lines += ["", "Mean misfit of linear regression relative to the network, by income decile:",
              "| Income decile | Median income (US$) | m_ref - m_lin (eligibility prob.) | g_ref - g_lin (US$) |",
              "| --- | --- | --- | --- |"]
    for i, row in tab.iterrows():
        lines.append(f"| {i} | {row.income_median:,.0f} | {row.m_gap:+.3f} | {row.g_gap:+,.0f} |")
    md = "\n".join(lines)
    open("outputs/app401k_diagnostic.md", "w").write(md)
    print(md)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import STYLE, INK, MUTED, _save
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharex=True)
    for ax, col, lab, fmt in [(axes[0], "m_gap", "Eligibility probability:\nnetwork minus linear", "{:+.2f}"),
                              (axes[1], "g_gap", "Implied g(X), US$:\nnetwork minus linear", "{:+,.0f}")]:
        ax.bar(tab.index, tab[col], color=STYLE["linear"]["color"], width=0.7)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_title(lab, loc="left", fontsize=9, color=INK)
        ax.set_xticks(tab.index)
        ax.set_xlabel("Income decile")
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _, f=fmt: f.format(v)))
    os.makedirs("outputs/figures", exist_ok=True)
    _save(fig, "outputs/figures", "fig8_401k_misfit")
