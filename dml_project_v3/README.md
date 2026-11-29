# ECON472 — DML nuisance structure Monte Carlo

Python code for the partially linear model experiment in the research proposal.

## Install

```
pip install numpy pandas scikit-learn matplotlib joblib doubleml
```
Tested with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9, DoubleML 0.11.4.

## Files

| File | What it does |
|---|---|
| `config.py` | All seeds, grid points, replication counts and learner hyperparameters |
| `dgp.py` | DGP A (smooth additive) and DGP B (interactive/composite); true `m0`, `g0`, `l0 = θ0·m0 + g0`; seed streams |
| `check_dgp.py` | Unit tests, signal strength, how much an additive/linear model can represent, oracle DML check |
| `learners.py` | Linear, additive cubic spline + RidgeCV, small ReLU net (tuned inside training folds) |
| `run_simulation.py` | `run_one()` = one replication via `DoubleMLPLR`; nuisance L2 errors on a test sample; remainder proxy; `run_grid()` |
| `summarize.py` | Grid-point table: bias, RMSE, coverage ± MC SE, SE/sd, CI length, nuisance errors, `R_nuis` |
| `pilot.py` | Pilot driver over the 8 core grid points |
| `figures.py` | Fig 1 coverage, Fig 2 nuisance errors, Fig 3 coverage vs `R_nuis` |
| `remainder.py` | Fig 4 bias vs exact second-order term, Fig 5 coverage vs `R_nuis` and vs second-order term; `remainder_summary.csv` |
| `orthogonality_demo.py` | Fig 6: bias of the orthogonal vs a naive plug-in score as the nuisance error grows |
| `run_checkpointed.py` | Resumable grid run (each block saved as it finishes); `merge` combines blocks; also runs the ablation |
| `ablation.py` | H4 / network-size checks (non-resumable version) |
| `tables.py` | Paper Tables 2–5 and C1 as Markdown from a raw CSV |
| `application_401k.py` | 401(k) application: 3 learners (+ wide-alpha network), 5-fold cross-fitting x 10 splits, resumable |
| `app401k_diagnostic.py` | Decomposes the linear-vs-flexible gap in the 401(k) estimate; misfit by income decile |
| `walkthrough_second_order.py` | One replication computed by hand, step by step (paper Appendix E) |
| `extras/` | α-grid checks for the neural network (`alpha_curve.py`, `cv_compare.py`) |

## Run order

```
python check_dgp.py          # ~10 s, must print "all unit tests passed"
python pilot.py 5 --quick    # smoke test, n=500, p=10 only
python run_checkpointed.py main 1 50 && python run_checkpointed.py merge main outputs/main_raw.csv
python run_checkpointed.py ablation 1 50 && python run_checkpointed.py merge ablation outputs/ablation_raw.csv
python tables.py outputs/main_raw.csv
python application_401k.py --data outputs/PVW_data.dta    # Section 6, ~25 min on 2 cores
python app401k_diagnostic.py --data outputs/PVW_data.dta  # Section 6.3, ~2 min
python figures.py            # figures from outputs/pilot_summary.csv
python remainder.py          # second-order analysis from outputs/pilot_raw.csv
python orthogonality_demo.py # ~10 s, independent of the simulation results
```

## Design notes

* **Common random numbers.** At a given (DGP, n, p, replication) all learners see the
  same simulated sample and the same 5-fold split, so learner comparisons are paired.
* **No leakage.** Scaling, spline knots, Ridge penalty, NN tuning and early stopping are
  all inside the estimator, which DoubleML refits on each training fold.
* **Two error measures.** `err_m`, `err_l` use an independent test sample (N = 20,000,
  fixed seed) averaged over the 5 fold models — this is eq. (12). `err_*_oof` are the
  out-of-fold errors on the estimation sample, which are what actually enter the score.
* **Score decomposition.** With a = m0 − m̂, b = l0 − l̂ (out of fold) and J = mean(D̃²),
  every replication stores the exact identity
  θ̂ − θ0 = `oracle_term` + `cross_term` + `second_order`, where
  `oracle_term` = mean(VU)/J, `cross_term` = [mean(aU) + mean(V(b − θ0a))]/J and
  `second_order` = mean(a(b − θ0a))/J; `decomp_check` (≈1e-15) verifies it.
  The cross terms are first order in the errors but mean zero thanks to orthogonality +
  cross-fitting; the second-order term is the bias. `cs_bound` is its Cauchy–Schwarz
  bound ‖a‖·‖b − θ0a‖/J, the quantity `R_nuis` approximates.
* **`cov_pred`** (summary) = Φ((1.96·SE − b₂)/sd) − Φ((−1.96·SE − b₂)/sd) with b₂ the mean
  second-order term: the coverage the second-order bias alone would produce.
* **NN penalty grid.** sklearn adds (α / 2·batch)·‖W‖² to each mini-batch loss (batch = 200),
  so α ≤ 0.01 is effectively unregularised and the network overfits the weak-signal DGP B;
  the penalty does not weaken as n grows. `extras/` shows the optimum lies in 3–30. The grid is
  α ∈ {1, 3, 10, 30, 100}, chosen by 3-fold CV inside each training fold.
