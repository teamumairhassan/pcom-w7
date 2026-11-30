"""5-fold cross-validation, split by COMPLETE packages (packages sharing an npm scope stay together).
Compares the final model against the 'always predict 0' baseline."""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import GroupKFold
from predictor import make_model
from features import TARGETS

HERE = os.path.dirname(os.path.abspath(__file__))
t = pd.read_csv(os.path.join(HERE, "data", "package_table.csv"))
T = TARGETS[:4]                       # 'unknown' never occurs -> always 0
X = t.drop(columns=["name"] + TARGETS).fillna(-1)
Y = t[T].values
grp = t.name.str.extract(r"^(@[^/]+)")[0].fillna(t.name)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
u = grp.unique(); perm = dict(zip(u, np.random.RandomState(seed).permutation(len(u))))
P = np.zeros_like(Y, dtype=float)
for tr, te in GroupKFold(5).split(X, Y, grp.map(perm)):
    for j in range(4):
        if Y[tr, j].sum() == 0:
            continue
        P[te, j] = np.clip(make_model(seed).fit(X.iloc[tr], Y[tr, j]).predict(X.iloc[te]), 0, None)
def report(name, P):
    mae = np.abs(P - Y).mean(0); rmse = np.sqrt(((P - Y) ** 2).mean(0))
    print(f"{name:12s} MAE {mae.mean():.4f}  RMSE {np.sqrt((rmse**2).mean()):.4f}  per-severity RMSE {np.round(rmse,3)}")
report("always 0", np.zeros_like(Y, dtype=float))
report("model", P)
