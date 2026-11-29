"""
ablation.py -- the two limited robustness checks of proposal Section 5.6.

    python ablation.py            # R = 50
    python ablation.py 20         # custom R

At DGP B (the design where the network is meant to help), p = 10 and
n in {500, 2000}, it re-runs the ReLU network under two changes:

  * no cross-fitting (nuisances fitted and evaluated on the same sample)  -> H4
  * 16 instead of 32 nodes per hidden layer                               -> size sensitivity

Replication seeds are the same as in pilot.py, so each row is paired with the
baseline network (32-32, 5-fold cross-fitting) of the pilot run.
Writes outputs/ablation_raw.csv and outputs/ablation_summary.csv.
"""
import os
import sys
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import pandas as pd
from joblib import Parallel, delayed

from config import MASTER_SEED, N_TEST, TEST_SEED, R_PILOT
from dgp import make_test_X, replication_seeds
from run_simulation import run_one, DGP_KEY
from summarize import summarize

CONFIGS = {
    "nn32_nocf": dict(learner_kwargs=None, cross_fit=False),
    "nn16_cf": dict(learner_kwargs={"hidden_layer_sizes": (16, 16)}, cross_fit=True),
}
POINTS = [("B", 500, 10), ("B", 2000, 10)]


def task(dgp, n, p, seed, X_test, cfg_name):
    cfg = CONFIGS[cfg_name]
    out = run_one(dgp, n, p, "nn", seed, X_test, learner_kwargs=cfg["learner_kwargs"],
                  cross_fit=cfg["cross_fit"])
    out["learner"] = cfg_name
    return out


if __name__ == "__main__":
    R = int(sys.argv[1]) if len(sys.argv) > 1 else R_PILOT
    tasks = []
    for dgp, n, p in POINTS:
        X_test = make_test_X(N_TEST, p, TEST_SEED)
        for sd in replication_seeds(MASTER_SEED, R, DGP_KEY[dgp], n, p):
            tasks += [(dgp, n, p, sd, X_test, c) for c in CONFIGS]
    raw = pd.DataFrame(Parallel(n_jobs=-1, verbose=5)(delayed(task)(*t) for t in tasks))
    raw.to_csv("outputs/ablation_raw.csv", index=False)
    # summarize() orders learners by a fixed list; ablation labels are kept as plain strings
    rows = []
    for (dgp, n, p, lrn), g in raw.groupby(["dgp", "n", "p", "learner"]):
        g = g.assign(learner="nn")
        s = summarize(g).iloc[0].to_dict()
        s["learner"] = lrn
        rows.append(s)
    summ = pd.DataFrame(rows)
    summ.to_csv("outputs/ablation_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ[["dgp", "n", "p", "learner", "coverage", "bias", "sd", "se/sd", "err_m", "err_l",
                "second_order", "cross_term"]].round(3).to_string(index=False))
