"""
application_401k.py -- empirical illustration (proposal Section 6).

    python application_401k.py --data PVW_data.dta           # main run, 10 splits
    python application_401k.py --data PVW_data.dta --splits 5
    python application_401k.py                               # fetch via DoubleML (needs internet)

Data: the 1991 SIPP extract (9,915 households) used by Poterba, Venti and Wise
and shipped with DoubleML. Outcome Y = net_tfa (net financial assets, US$),
treatment D = e401 (401(k) eligibility), controls X = age, inc, educ, fsize,
marr, twoearn, db, pira, hown.

Steps (proposal Section 6):
  1. the three learner classes of the Monte Carlo estimate l(X) = E[Y|X] and m(X) = E[D|X];
     the additive spline puts splines on age, inc, educ, fsize and enters the five
     binary controls linearly (exact for 0/1 variables);
  2. DoubleMLPLR, partialling-out score, 5-fold cross-fitting, repeated over 10 random splits;
  3. per learner: point estimate, SE, 95% CI, out-of-fold fit (RMSE, R^2) of l and m,
     and the variation of the estimate across splits;
  4. agreement across learners is read as model sensitivity, not as a coverage test.

Robustness: the network with the alpha grid widened to {0.1, ..., 1000} ("nn_wide"),
because inner CV picks an end of the simulation grid {1, ..., 100} when predicting D.

Aggregation over splits follows Chernozhukov et al. (2018): theta = median_s theta_s,
SE = median_s sqrt(SE_s^2 + (theta_s - theta)^2).

Every (learner, split) is saved to outputs/app401k_chunks/ as soon as it
finishes, so an interrupted run resumes where it stopped.

Outputs:
  outputs/app401k_raw.csv, outputs/app401k_summary.csv, outputs/app401k_tables.md
  outputs/figures/fig7_401k.{png,pdf}
"""
import argparse
import glob
import json
import os
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import KFold

import doubleml as dml

from config import N_FOLDS
from learners import make_linear, make_additive_spline_mixed, make_neural_net

Y_COL, D_COL = "net_tfa", "e401"
CONT = ["age", "inc", "educ", "fsize"]
BIN = ["marr", "twoearn", "db", "pira", "hown"]
X_COLS = CONT + BIN
LEARNERS = ["linear", "spline", "nn", "nn_wide"]
MAIN = ["linear", "spline", "nn"]
WIDE_GRID = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
NAMES = {"linear": "Linear regression", "spline": "Additive spline", "nn": "ReLU network",
         "nn_wide": "ReLU network, alpha grid 0.1 to 1000"}
CHUNKS = "outputs/app401k_chunks"
Z975 = 1.959963984540054


# ----------------------------------------------------------------------------- data
def load_data(path=None):
    if path:
        df = pd.read_stata(path) if path.endswith(".dta") else pd.read_csv(path)
    else:
        from doubleml.datasets import fetch_401K
        df = fetch_401K(return_type="DataFrame")
    missing = [c for c in [Y_COL, D_COL] + X_COLS if c not in df]
    if missing:
        raise ValueError(f"data lacks columns {missing}")
    return df[[Y_COL, D_COL] + X_COLS].astype(float).dropna().reset_index(drop=True)


def make(learner, seed):
    if learner == "linear":
        return make_linear()
    if learner == "spline":
        return make_additive_spline_mixed(range(len(CONT)), range(len(CONT), len(X_COLS)))
    if learner == "nn":
        return make_neural_net(random_state=seed)
    if learner == "nn_wide":
        return make_neural_net(random_state=seed, alpha_grid=WIDE_GRID)
    raise ValueError(learner)


# ----------------------------------------------------------------------------- one fit
def fit_one(df, learner, split_seed):
    warnings.filterwarnings("ignore")
    t0 = time.time()
    X = df[X_COLS].to_numpy(float)
    y = df[Y_COL].to_numpy(float)
    d = df[D_COL].to_numpy(float)
    model = dml.DoubleMLPLR(dml.DoubleMLData.from_arrays(X, y, d),
                            make(learner, split_seed), make(learner, split_seed),
                            n_folds=N_FOLDS, score="partialling out", draw_sample_splitting=False)
    folds = KFold(n_splits=N_FOLDS, shuffle=True, random_state=split_seed)
    model.set_sample_splitting([(tr, te) for tr, te in folds.split(X)])
    model.fit(store_predictions=True, store_models=learner.startswith("nn"))
    th, se = float(model.coef[0]), float(model.se[0])
    l_hat = model.predictions["ml_l"][:, 0, 0]
    m_hat = model.predictions["ml_m"][:, 0, 0]
    out = {
        "learner": learner, "split_seed": split_seed, "theta": th, "se": se,
        "ci_lo": th - Z975 * se, "ci_hi": th + Z975 * se,
        "rmse_l": float(np.sqrt(np.mean((y - l_hat) ** 2))),
        "rmse_m": float(np.sqrt(np.mean((d - m_hat) ** 2))),
        "r2_l": float(1 - np.mean((y - l_hat) ** 2) / np.var(y)),
        "r2_m": float(1 - np.mean((d - m_hat) ** 2) / np.var(d)),
        "seconds": time.time() - t0,
    }
    if learner.startswith("nn"):   # alpha chosen by inner CV in each of the 5 folds
        for k in ("ml_l", "ml_m"):
            out[f"alpha_{k[3]}"] = json.dumps([float(g.best_params_["regressor__mlp__alpha"])
                                               for g in model.models[k]["d"][0]])
    return out


def run_or_load(df, learner, seed):
    fn = f"{CHUNKS}/{learner}_split{seed}.json"
    if os.path.exists(fn):
        with open(fn) as f:
            return json.load(f)
    out = fit_one(df, learner, seed)
    with open(fn + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(fn + ".tmp", fn)
    return out


# ----------------------------------------------------------------------------- references
def ols_hc1(y, Z):
    """OLS with heteroskedasticity-robust (HC1) standard errors."""
    n, k = Z.shape
    ZtZi = np.linalg.inv(Z.T @ Z)
    b = ZtZi @ Z.T @ y
    e = y - Z @ b
    V = ZtZi @ (Z.T * e ** 2) @ Z @ ZtZi * n / (n - k)
    return b, np.sqrt(np.diag(V))


def references(df):
    y, d = df[Y_COL].to_numpy(float), df[D_COL].to_numpy(float)
    one = np.ones((len(df), 1))
    b0, s0 = ols_hc1(y, np.hstack([one, d[:, None]]))
    b1, s1 = ols_hc1(y, np.hstack([one, d[:, None], df[X_COLS].to_numpy(float)]))
    return {"diff_means": (b0[1], s0[1]), "ols_linear_controls": (b1[1], s1[1])}


# ----------------------------------------------------------------------------- summary
def summarise(raw):
    rows = []
    for lrn in LEARNERS:
        g = raw[raw.learner == lrn]
        if g.empty:
            continue
        th = g.theta.median()
        se = np.median(np.sqrt(g.se ** 2 + (g.theta - th) ** 2))
        row = {
            "learner": lrn, "splits": len(g), "theta": th, "se": se,
            "ci_lo": th - Z975 * se, "ci_hi": th + Z975 * se,
            "theta_min": g.theta.min(), "theta_max": g.theta.max(),
            "theta_sd_splits": g.theta.std(ddof=1), "se_median_raw": g.se.median(),
            "r2_l": g.r2_l.mean(), "r2_m": g.r2_m.mean(),
            "rmse_l": g.rmse_l.mean(), "rmse_m": g.rmse_m.mean(),
            "minutes_total": g.seconds.sum() / 60,
        }
        if "alpha_l" in g and g.alpha_l.notna().any():
            for k in ("l", "m"):
                vals = [a for s in g[f"alpha_{k}"].dropna() for a in json.loads(s)]
                row[f"alpha_{k}_counts"] = json.dumps({f"{a:g}": int(c) for a, c in
                                                       pd.Series(vals).value_counts().sort_index().items()})
        rows.append(row)
    return pd.DataFrame(rows)


def markdown(summ, refs, n, share):
    f = lambda v: f"{v:,.0f}"
    lines = [f"Sample: {n:,} households; {share:.1%} eligible.\n",
             "| Learner | theta (US$) | SE | 95% CI | Range across splits | Out-of-fold R2, Y | Out-of-fold R2, D |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for _, r in summ.iterrows():
        lines.append(f"| {NAMES[r.learner]} | {f(r.theta)} | {f(r.se)} | [{f(r.ci_lo)}, {f(r.ci_hi)}] | "
                     f"{f(r.theta_min)} to {f(r.theta_max)} | {r.r2_l:.3f} | {r.r2_m:.3f} |")
    lines.append("")
    for k, (b, s) in refs.items():
        lines.append(f"{k}: {f(b)} (HC1 SE {f(s)})")
    return "\n".join(lines)


def figure(raw, refs, out="outputs/figures"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from figures import STYLE, INK, MUTED, _save
    os.makedirs(out, exist_ok=True)
    style = dict(STYLE)
    style["nn_wide"] = dict(STYLE["nn"], label="ReLU network, wide alpha grid")
    shown = [l for l in LEARNERS if l in set(raw.learner)]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    for j, lrn in enumerate(shown):
        g = raw[raw.learner == lrn].sort_values("split_seed").reset_index(drop=True)
        st = style[lrn]
        x = j + np.linspace(-0.3, 0.3, len(g))
        face = st["color"] if lrn != "nn_wide" else "white"
        ax.errorbar(x, g.theta, yerr=[g.theta - g.ci_lo, g.ci_hi - g.theta], fmt="none",
                    ecolor=st["color"], elinewidth=1, capsize=0)
        ax.scatter(x, g.theta, marker=st["marker"], s=22, facecolor=face, edgecolor=st["color"],
                   linewidth=1.2, zorder=3)
    b, _ = refs["ols_linear_controls"]
    ax.axhline(b, color=MUTED, lw=0.9, ls="--", label=f"OLS with linear controls (${b:,.0f})")
    ax.legend(loc="lower right", fontsize=7.5)
    ax.set_xticks(range(len(shown)), [style[l]["label"].replace(", wide", ",\nwide") for l in shown])
    ax.set_ylabel("Effect of 401(k) eligibility on\nnet financial assets (US$)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_title("DML estimate and 95% CI in each of 10 random 5-fold splits",
                 loc="left", fontsize=9, color=INK)
    ax.grid(axis="x", visible=False)
    _save(fig, out, "fig7_401k")


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None, help=".dta or .csv; omit to fetch via DoubleML")
    ap.add_argument("--splits", type=int, default=10)
    ap.add_argument("--learners", default=",".join(LEARNERS))
    a = ap.parse_args()

    df = load_data(a.data)
    n, share = len(df), df[D_COL].mean()
    print(f"Loaded {n:,} households; {share:.1%} eligible; mean net_tfa ${df[Y_COL].mean():,.0f}")
    os.makedirs(CHUNKS, exist_ok=True)
    seeds = [1000 + s for s in range(a.splits)]
    learners = a.learners.split(",")
    Parallel(n_jobs=-1, verbose=5)(delayed(run_or_load)(df, l, s) for l in learners for s in seeds)

    raw = pd.DataFrame([json.load(open(fn)) for fn in sorted(glob.glob(f"{CHUNKS}/*.json"))])
    raw = raw[raw.split_seed.isin(seeds) & raw.learner.isin(learners)]
    refs = references(df)
    summ = summarise(raw)
    raw.to_csv("outputs/app401k_raw.csv", index=False)
    summ.to_csv("outputs/app401k_summary.csv", index=False)
    md = markdown(summ, refs, n, share)
    open("outputs/app401k_tables.md", "w").write(md)
    figure(raw, refs)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summ.round(3).to_string(index=False))
    print("\n" + md)
