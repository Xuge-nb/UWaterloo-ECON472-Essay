import os, sys, warnings
# Usage: python extras/cv_compare.py extras/cv_compare.csv   (inner-CV tuning: current alpha grid vs a finer x2 grid)
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["PYTHONWARNINGS"] = "ignore"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV
from dgp import simulate, true_nuisance, make_test_X
from learners import make_neural_net
GRIDS = {"current {1,3,10,30,100}": [1, 3, 10, 30, 100],
         "x2 {2,4,8,16,32,64}": [2, 4, 8, 16, 32, 64]}
def job(dgp, n, p, r):
    warnings.filterwarnings("ignore")
    Xt = make_test_X(20000, p, 7); tn = true_nuisance(dgp, Xt); s = simulate(dgp, n, p, 1000 + r)
    out = []
    for tgt, y, f0 in [("m", s.D, tn["m0"]), ("l", s.Y, tn["l0"])]:
        for gname, grid in GRIDS.items():
            gs = GridSearchCV(make_neural_net(random_state=r, tune=False), {"regressor__mlp__alpha": grid},
                              cv=3, scoring="neg_mean_squared_error").fit(s.X, y)
            e = float(np.sqrt(np.mean((gs.predict(Xt) - f0) ** 2)))
            out.append(dict(dgp=dgp, n_train=n, p=p, rep=r, target=tgt, grid=gname, err=e,
                            chosen=gs.best_params_["regressor__mlp__alpha"]))
    return out
tasks = [(d, n, p, r) for d in "AB" for n in (400, 1600) for p in (10, 50) for r in range(5)]
res = Parallel(n_jobs=2)(delayed(job)(*t) for t in tasks)
pd.DataFrame([x for o in res for x in o]).to_csv(sys.argv[1], index=False); print("done")
