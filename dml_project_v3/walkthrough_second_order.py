"""
walkthrough_second_order.py -- one replication computed by hand, step by step.

    python walkthrough_second_order.py                 # DGP A, n=500, p=10, linear, replication 1
    python walkthrough_second_order.py B 2000 10 spline 3

It recomputes everything run_simulation.run_one() does for one replication,
WITHOUT relying on DoubleML for the numbers, prints every intermediate quantity,
and checks each result against (a) DoubleML and (b) the stored row in
outputs/main_raw.csv.

Step 0  simulate the sample, keep the truth (dgp.simulate)
Step 1  5-fold split (KFold with the replication seed)
Step 2  cross-fitted nuisance predictions m_hat, l_hat (learners.py)
Step 3  residuals D~, Y~
Step 4  theta_hat, J, psi_i, sigma^2, SE, CI from the orthogonal score
Step 5  orthogonality checked on this sample: E_n psi along a path eta0 + r*Delta
Step 6  exact decomposition theta_hat - theta0 = oracle + cross + second-order
Step 7  test-sample errors e_m, e_l and R_nuis
Step 8  what summarize.py does across the 50 replications of this cell
"""
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import clone
from sklearn.model_selection import KFold

import doubleml as dml

from config import THETA0, N_FOLDS, N_TEST, TEST_SEED, MASTER_SEED
from dgp import simulate, true_nuisance, make_test_X, replication_seeds
from learners import get_learner
from run_simulation import run_one, DGP_KEY

warnings.filterwarnings("ignore")
Z = 1.959963984540054
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def line(t=""):
    print("\n" + "=" * 78 + f"\n{t}\n" + "=" * 78)


def main(dgp="A", n=500, p=10, learner="linear", rep=1, R=50):
    seed = replication_seeds(MASTER_SEED, R, DGP_KEY[dgp], n, p)[rep - 1]
    th0 = THETA0

    # ------------------------------------------------------------------ Step 0
    line(f"Step 0  Simulate: DGP {dgp}, n={n}, p={p}, learner={learner}, replication {rep} (seed {seed})")
    s = simulate(dgp, n, p, seed)
    df = pd.DataFrame({"X1": s.X[:, 0], "X2": s.X[:, 1], "X3": s.X[:, 2], "X4": s.X[:, 3],
                       "m0": s.m0, "g0": s.g0, "l0": s.l0, "V": s.V, "U": s.U, "D": s.D, "Y": s.Y})
    print("First 5 observations (only X1..X4 enter m0, g0):")
    print(df.head().round(3).to_string())
    print(f"\nChecks: D = m0 + V -> {np.allclose(s.D, s.m0 + s.V)};  "
          f"Y = theta0*D + g0 + U -> {np.allclose(s.Y, th0 * s.D + s.g0 + s.U)};  "
          f"l0 = theta0*m0 + g0 -> {np.allclose(s.l0, th0 * s.m0 + s.g0)}")

    # ------------------------------------------------------------------ Step 1
    line("Step 1  Five folds (run_one: KFold(5, shuffle=True, random_state=seed))")
    folds = list(KFold(n_splits=N_FOLDS, shuffle=True, random_state=seed % 2 ** 31).split(s.X))
    for k, (tr, te) in enumerate(folds, 1):
        print(f"  fold {k}: train {len(tr)} obs, predict {len(te)} obs; first held-out ids {te[:5]}")

    # ------------------------------------------------------------------ Step 2
    line("Step 2  Cross-fitted nuisance predictions (fit on 4 folds, predict the 5th)")
    base = get_learner(learner, **({"random_state": seed % 2 ** 31} if learner == "nn" else {}))
    m_hat, l_hat = np.empty(n), np.empty(n)
    models_m, models_l = [], []
    for tr, te in folds:
        fm = clone(base).fit(s.X[tr], s.D[tr]); m_hat[te] = fm.predict(s.X[te]); models_m.append(fm)
        fl = clone(base).fit(s.X[tr], s.Y[tr]); l_hat[te] = fl.predict(s.X[te]); models_l.append(fl)
    print("  m_hat predicts D from X  (target of m0),  l_hat predicts Y from X  (target of l0 = E[Y|X])")
    print(pd.DataFrame({"m0": s.m0, "m_hat": m_hat, "l0": s.l0, "l_hat": l_hat}).head().round(3).to_string())

    # ------------------------------------------------------------------ Step 3
    line("Step 3  Residuals  D~ = D - m_hat(X),  Y~ = Y - l_hat(X)")
    Dt, Yt = s.D - m_hat, s.Y - l_hat
    print(pd.DataFrame({"D": s.D, "m_hat": m_hat, "D~": Dt, "Y": s.Y, "l_hat": l_hat, "Y~": Yt}).head().round(3).to_string())

    # ------------------------------------------------------------------ Step 4
    line("Step 4  Solve the orthogonal score  E_n[psi] = 0,  psi = (Y~ - theta D~) D~")
    print("  psi is linear in theta:  psi = psi_a*theta + psi_b  with  psi_a = -D~^2,  psi_b = Y~*D~")
    S_DY, S_DD = np.sum(Dt * Yt), np.sum(Dt ** 2)
    th = S_DY / S_DD
    J = -np.mean(-Dt ** 2)                      # = mean(D~^2); DoubleML stores J = mean(psi_a) < 0
    psi = (Yt - th * Dt) * Dt
    sigma2 = np.mean(psi ** 2) / J ** 2
    se = np.sqrt(sigma2 / n)
    print(f"  sum D~Y~ = {S_DY:.4f},  sum D~^2 = {S_DD:.4f}")
    print(f"  theta_hat = sum D~Y~ / sum D~^2 = {th:.6f}")
    print(f"  J_hat = mean(D~^2) = {J:.6f}")
    print(f"  mean(psi_i at theta_hat) = {np.mean(psi):.2e}   (zero by construction)")
    print(f"  sigma^2 = mean(psi_i^2) / J^2 = {np.mean(psi**2):.6f} / {J**2:.6f} = {sigma2:.6f}")
    print(f"  SE = sqrt(sigma^2 / n) = sqrt({sigma2:.6f} / {n}) = {se:.6f}")
    lo, hi = th - Z * se, th + Z * se
    print(f"  95% CI = theta_hat +/- 1.96 SE = [{lo:.4f}, {hi:.4f}]  -> covers 0.5? {lo <= th0 <= hi}")

    model = dml.DoubleMLPLR(dml.DoubleMLData.from_arrays(s.X, s.Y, s.D), clone(base), clone(base),
                            n_folds=N_FOLDS, score="partialling out", draw_sample_splitting=False)
    model.set_sample_splitting([(tr, te) for tr, te in folds])
    model.fit(store_predictions=True)
    print(f"\n  DoubleML: theta = {model.coef[0]:.6f}, SE = {model.se[0]:.6f}   "
          f"(difference from hand calculation: {abs(model.coef[0]-th):.1e}, {abs(model.se[0]-se):.1e})")
    print(f"  DoubleML predictions equal ours: m {np.allclose(model.predictions['ml_m'][:,0,0], m_hat)}, "
          f"l {np.allclose(model.predictions['ml_l'][:,0,0], l_hat)}")

    # ------------------------------------------------------------------ Step 5
    line("Step 5  Neyman orthogonality on this sample: E_n psi(theta0; eta0 + r*Delta), Delta = eta_hat - eta0")
    dm, dl = m_hat - s.m0, l_hat - s.l0            # Delta_m, Delta_l
    dg = dl - th0 * dm                              # implied Delta_g  (l = theta m + g)

    def orth(r):   # orthogonal score at theta0 with nuisances m0 + r*dm, l0 + r*dl
        return np.mean((s.Y - (s.l0 + r * dl) - th0 * (s.D - (s.m0 + r * dm))) * (s.D - (s.m0 + r * dm)))

    def naive(r):  # non-orthogonal plug-in score (Y - theta D - g(X)) D at theta0, g = g0 + r*dg
        return np.mean((s.Y - th0 * s.D - (s.g0 + r * dg)) * s.D)

    print("   r     E_n psi_orth   E_n psi_naive")
    for r in [-1, -0.5, 0, 0.5, 1]:
        print(f"  {r:+.1f}   {orth(r):+.6f}     {naive(r):+.6f}")
    h = 1e-4
    print(f"\n  derivative at r=0 (finite difference):  orthogonal {(orth(h)-orth(-h))/(2*h):+.5f}   "
          f"naive {(naive(h)-naive(-h))/(2*h):+.5f}")
    print("  Theory: orthogonal  d/dr = -E[U dm] - E[V (dl - theta0 dm)]  -> 0 in the population "
          f"(here {-np.mean(s.U*dm) - np.mean(s.V*(dl-th0*dm)):+.5f}, sample noise of order n^-1/2)")
    print(f"          naive       d/dr = -E[dg * D]   ->  -E[dg * m0] != 0   (here {-np.mean(dg*s.D):+.5f})")
    print(f"  Curvature term of the orthogonal score: E_n[dm (dl - theta0 dm)] = {np.mean(dm*(dl-th0*dm)):+.6f}")

    # ------------------------------------------------------------------ Step 6
    line("Step 6  Exact decomposition (run_simulation.score_decomposition)")
    a, b = s.m0 - m_hat, s.l0 - l_hat               # a = m0 - m_hat, b = l0 - l_hat
    rr = b - th0 * a                                # = g0 - g_hat
    print("  D~ = V + a,   Y~ - theta0 D~ = U + (b - theta0 a)   ->   theta_hat - theta0 = E_n[D~ (Y~ - theta0 D~)] / J")
    print(f"  check D~ = V + a: {np.allclose(Dt, s.V + a)};  check Y~ - theta0 D~ = U + b - theta0 a: "
          f"{np.allclose(Yt - th0*Dt, s.U + rr)}")
    t_VU, t_aU, t_Vr, t_ar = np.mean(s.V * s.U), np.mean(a * s.U), np.mean(s.V * rr), np.mean(a * rr)
    print(f"\n  E_n[V U]          = {t_VU:+.6f}   -> oracle term       = {t_VU/J:+.6f}")
    print(f"  E_n[a U]          = {t_aU:+.6f}")
    print(f"  E_n[V (b-th0 a)]  = {t_Vr:+.6f}   -> cross terms       = {(t_aU+t_Vr)/J:+.6f}")
    print(f"  E_n[a (b-th0 a)]  = {t_ar:+.6f}   -> second-order term = {t_ar/J:+.6f}")
    tot = (t_VU + t_aU + t_Vr + t_ar) / J
    print(f"\n  sum of the three terms = {tot:+.6f}")
    print(f"  theta_hat - theta0     = {th - th0:+.6f}     difference {abs(tot-(th-th0)):.1e}")
    cs = np.sqrt(np.mean(a**2)) * np.sqrt(np.mean(rr**2)) / J
    print(f"  Cauchy-Schwarz bound ||a|| ||b - th0 a|| / J = {np.sqrt(np.mean(a**2)):.4f} x "
          f"{np.sqrt(np.mean(rr**2)):.4f} / {J:.4f} = {cs:.6f}  >= |second-order| = {abs(t_ar/J):.6f}")
    print(f"  corr(a, b - th0 a) = {np.corrcoef(a, rr)[0,1]:+.3f}   (alignment of the two errors)")

    # ------------------------------------------------------------------ Step 7
    line("Step 7  Test-sample errors and the remainder proxy (eq. 6)")
    Xt = make_test_X(N_TEST, p, TEST_SEED); tn = true_nuisance(dgp, Xt)
    e_m = np.sqrt(np.mean([np.mean((f.predict(Xt) - tn["m0"]) ** 2) for f in models_m]))
    e_l = np.sqrt(np.mean([np.mean((f.predict(Xt) - tn["l0"]) ** 2) for f in models_l]))
    Rn = np.sqrt(n) * e_m * (e_m + e_l)
    print(f"  e_m = ||m_hat - m0|| on {N_TEST:,} test points (5 fold models pooled) = {e_m:.4f}")
    print(f"  e_l = ||l_hat - l0||                                           = {e_l:.4f}")
    print(f"  R_nuis = sqrt(n) e_m (e_m + e_l) = sqrt({n}) x {e_m:.4f} x {e_m+e_l:.4f} = {Rn:.3f}")

    out = run_one(dgp, n, p, learner, seed, Xt)
    print(f"\n  run_one() gives: theta {out['theta']:.6f}, se {out['se']:.6f}, second_order "
          f"{out['second_order']:+.6f}, err_m {out['err_m']:.4f}, err_l {out['err_l']:.4f}, R_nuis {out['R_nuis']:.3f}")
    try:
        raw = pd.read_csv("outputs/main_raw.csv")
        row = raw[(raw.dgp == dgp) & (raw.n == n) & (raw.p == p) & (raw.learner == learner) & (raw.seed == seed)]
        if len(row):
            r0 = row.iloc[0]
            print(f"  stored in outputs/main_raw.csv: theta {r0.theta:.6f}, se {r0.se:.6f}, "
                  f"second_order {r0.second_order:+.6f}")
    except FileNotFoundError:
        pass

    # ------------------------------------------------------------------ Step 8
    line("Step 8  Across the replications of this cell (summarize.py)")
    try:
        g = raw[(raw.dgp == dgp) & (raw.n == n) & (raw.p == p) & (raw.learner == learner)]
    except NameError:
        return
    bias, sd = g.theta.mean() - th0, g.theta.std(ddof=1)
    b2, mse = g.second_order.mean(), g.se.mean()
    cov = g.cover.mean()
    pred = norm.cdf((Z * mse - b2) / sd) - norm.cdf((-Z * mse - b2) / sd)
    print(f"  R = {len(g)} replications")
    print(f"  bias = mean(theta_hat) - 0.5           = {bias:+.4f}")
    print(f"  mean second-order term b2              = {b2:+.4f}   (bias and b2 nearly equal)")
    print(f"  sd(theta_hat) = {sd:.4f},  mean SE = {mse:.4f},  SE/sd = {mse/sd:.2f}")
    print(f"  standardised bias b2 / sd              = {b2/sd:+.2f}")
    print(f"  coverage observed                      = {cov:.2f}")
    print(f"  coverage predicted  Phi((1.96 SE - b2)/sd) - Phi((-1.96 SE - b2)/sd) = {pred:.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0] if len(a) > 0 else "A", int(a[1]) if len(a) > 1 else 500, int(a[2]) if len(a) > 2 else 10,
         a[3] if len(a) > 3 else "linear", int(a[4]) if len(a) > 4 else 1)
