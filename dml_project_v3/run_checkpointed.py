"""
run_checkpointed.py -- resumable version of the grid run.

Each (DGP, n, p, learner) block is written to outputs/chunks/ as soon as it
finishes; re-running the same command skips blocks that already exist, so a
killed run resumes where it stopped.

    python run_checkpointed.py main 21 50     # replications 21..50 of the core grid
    python run_checkpointed.py main 1 300     # the main experiment (R = 300)
    python run_checkpointed.py ablation 1 50  # H4 / network-size checks (DGP B, p = 10)
    python run_checkpointed.py merge main outputs/main_raw.csv [extra_raw.csv ...]

Replication r always uses the r-th seed of replication_seeds(...), whatever the
total R, so replications 1..20 of a 50-replication run are identical to a
20-replication run with the same code.
"""
import glob
import os
import sys
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ.setdefault("PYTHONWARNINGS", "ignore")
warnings.filterwarnings("ignore")

import pandas as pd
from joblib import Parallel, delayed

from config import DGPS, N_GRID, P_GRID, MASTER_SEED, N_TEST, TEST_SEED
from dgp import make_test_X, replication_seeds
from run_simulation import run_one, DGP_KEY

CHUNKS = "outputs/chunks"
LEARNERS = ["oracle", "linear", "spline", "nn"]
ABLATION = {
    "nn32_nocf": dict(learner="nn", learner_kwargs=None, cross_fit=False),
    "nn16_cf": dict(learner="nn", learner_kwargs={"hidden_layer_sizes": (16, 16)}, cross_fit=True),
}


def _task(dgp, n, p, label, spec, rep, seed, X_test):
    warnings.filterwarnings("ignore")
    out = run_one(dgp, n, p, spec["learner"], seed, X_test,
                  learner_kwargs=spec.get("learner_kwargs"), cross_fit=spec.get("cross_fit", True))
    out["learner"] = label
    out["rep"] = rep
    return out


def blocks(mode):
    if mode == "main":
        for dgp in DGPS:
            for p in P_GRID:
                for n in N_GRID:
                    for l in LEARNERS:
                        yield dgp, n, p, l, {"learner": l}
    else:
        for n in N_GRID:
            for label, spec in ABLATION.items():
                yield "B", n, 10, label, spec


def run(mode, r0, r1):
    os.makedirs(CHUNKS, exist_ok=True)
    tests = {}
    for dgp, n, p, label, spec in blocks(mode):
        fn = f"{CHUNKS}/{mode}_{dgp}_n{n}_p{p}_{label}_r{r0}-{r1}.csv"
        if os.path.exists(fn):
            continue
        if p not in tests:
            tests[p] = make_test_X(N_TEST, p, TEST_SEED)
        seeds = replication_seeds(MASTER_SEED, r1, DGP_KEY[dgp], n, p)
        t = time.time()
        res = Parallel(n_jobs=-1)(delayed(_task)(dgp, n, p, label, spec, r, seeds[r - 1], tests[p])
                                  for r in range(r0, r1 + 1))
        pd.DataFrame(res).to_csv(fn + ".tmp", index=False)
        os.replace(fn + ".tmp", fn)          # atomic: a half-written block never counts as done
        print(f"{os.path.basename(fn)}  {time.time() - t:6.0f}s", flush=True)
    print("all blocks done", flush=True)


def merge(mode, out, extra):
    parts = [pd.read_csv(f) for f in sorted(glob.glob(f"{CHUNKS}/{mode}_*.csv"))]
    for e in extra:                           # e.g. an earlier run covering replications 1..20
        parts.append(pd.read_csv(e))
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates(subset=["dgp", "n", "p", "learner", "seed"], keep="first")
    df.to_csv(out, index=False)
    print(df.groupby(["dgp", "n", "p", "learner"]).size().describe())


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
