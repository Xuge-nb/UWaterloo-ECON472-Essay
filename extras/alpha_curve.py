import os, sys, warnings, itertools, time
# Usage: python extras/alpha_curve.py extras/alpha_curve.csv   (test-sample error of the NN for alpha in 0.1..1000)
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["PYTHONWARNINGS"] = "ignore"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from dgp import simulate, true_nuisance, make_test_X
from learners import make_neural_net

ALPHAS = [0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
def job(dgp, n, p, r):
    warnings.filterwarnings("ignore")
    Xt = make_test_X(20000, p, 7); tn = true_nuisance(dgp, Xt)
    s = simulate(dgp, n, p, 900 + r)
    out = []
    for tgt, y, f0 in [("m", s.D, tn["m0"]), ("l", s.Y, tn["l0"])]:
        for a in ALPHAS:
            net = make_neural_net(random_state=r, tune=False)
            net.set_params(regressor__mlp__alpha=a)
            t = time.perf_counter(); net.fit(s.X, y)
            e = float(np.sqrt(np.mean((net.predict(Xt) - f0) ** 2)))
            out.append(dict(dgp=dgp, n_train=n, p=p, rep=r, target=tgt, alpha=a, err=e,
                            sd_f=float(np.std(f0)), secs=time.perf_counter() - t))
    return out
tasks = [(d, n, p, r) for d in "AB" for n in (400, 1600) for p in (10, 50) for r in range(3)]
res = Parallel(n_jobs=2, verbose=5)(delayed(job)(*t) for t in tasks)
df = pd.DataFrame([x for o in res for x in o])
df.to_csv(sys.argv[1], index=False)
print("done")
