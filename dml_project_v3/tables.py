"""
tables.py -- the paper's tables as Markdown, from the summary CSVs.

    python tables.py                          # outputs/pilot_raw.csv (+ ablation if present)
    python tables.py outputs/main_raw.csv     # after the main run

Prints:
  Table 2  coverage, bias/sd and SE/sd by grid point and learner
  Table 3  median first-stage errors and R_nuis
  Table 4  decomposition of the bias: oracle / cross / second-order terms
  Table 5  robustness at DGP B, p = 10: baseline network vs no cross-fitting vs 16 units
  Table C  full results (appendix)
"""
import os
import sys

import numpy as np
import pandas as pd

from summarize import summarize

NAMES = {"oracle": "Oracle", "linear": "Linear", "spline": "Spline", "nn": "Network",
         "nn32_nocf": "Network, no cross-fitting", "nn16_cf": "Network, 16 units"}


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def f(v, d=2):
    return "" if pd.isna(v) else f"{v:.{d}f}"


def cell(df, dgp, n, p, lrn):
    q = df[(df.dgp == dgp) & (df.n == n) & (df.p == p) & (df.learner == lrn)]
    return None if q.empty else q.iloc[0]


def table2(s):
    rows = []
    for dgp in "AB":
        for n in (500, 2000):
            for p in (10, 50):
                row = {"DGP": dgp, "n": n, "p": p}
                for l in ["oracle", "linear", "spline", "nn"]:
                    c = cell(s, dgp, n, p, l)
                    row[NAMES[l]] = f"{c.coverage:.2f} ({c['bias/sd']:+.1f})"
                rows.append(row)
    return md(pd.DataFrame(rows))


def table3(s):
    rows = []
    for dgp in "AB":
        for n in (500, 2000):
            for p in (10, 50):
                row = {"DGP": dgp, "n": n, "p": p}
                for l in ["linear", "spline", "nn"]:
                    c = cell(s, dgp, n, p, l)
                    row[NAMES[l]] = f"{c.err_m:.2f} / {c.err_l:.2f} / {c.R_nuis:.1f}"
                rows.append(row)
    return md(pd.DataFrame(rows))


def table4(s):
    d = s[s.learner != "oracle"].copy()
    rows = []
    for l in ["linear", "spline", "nn"]:
        for dgp in "AB":
            q = d[(d.learner == l) & (d.dgp == dgp)]
            rows.append({
                "Learner": NAMES[l], "DGP": dgp,
                "Bias": f(q.bias.mean(), 3),
                "Oracle term": f(q.oracle_term.mean(), 3) if "oracle_term" in q else "",
                "Cross terms": f(q.cross_term.mean(), 3) if "cross_term" in q else "",
                "Second-order term": f(q.second_order.mean(), 3),
                "Cauchy-Schwarz bound": f(q["cs_bound/sd"].mul(q.sd).mean(), 3) if "cs_bound/sd" in q else "",
            })
    return md(pd.DataFrame(rows))


def table5(base, abl):
    rows = []
    for n in (500, 2000):
        for l, src in [("nn", base), ("nn32_nocf", abl), ("nn16_cf", abl)]:
            c = cell(src, "B", n, 10, l)
            if c is None:
                continue
            rows.append({"n": n, "Specification": NAMES[l], "Coverage": f(c.coverage),
                         "Bias": f(c.bias, 3), "SE/sd": f(c["se/sd"]),
                         "e_m (test)": f(c.err_m), "e_l (test)": f(c.err_l),
                         "Cross terms": f(c.cross_term, 3) if "cross_term" in c else "",
                         "Second-order term": f(c.second_order, 3)})
    return md(pd.DataFrame(rows))


def tableC(s):
    cols = ["dgp", "n", "p", "learner", "bias", "sd", "rmse", "coverage", "cov_mcse", "se/sd",
            "ci_len", "err_m", "err_l", "R_nuis", "second_order", "2nd_order/sd", "cov_pred"]
    t = s[[c for c in cols if c in s]].copy()
    t["learner"] = t.learner.map(NAMES)
    for c in t.columns:
        if t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda v: f(v, 3))
    return md(t)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "outputs/pilot_raw.csv"
    s = summarize(pd.read_csv(path))
    print("TABLE 2\n" + table2(s), "\n\nTABLE 3\n" + table3(s), "\n\nTABLE 4\n" + table4(s))
    ab = os.path.join(os.path.dirname(path) or ".", "ablation_summary.csv")
    if os.path.exists(ab):
        print("\n\nTABLE 5\n" + table5(s, pd.read_csv(ab)))
    print("\n\nTABLE C\n" + tableC(s))
