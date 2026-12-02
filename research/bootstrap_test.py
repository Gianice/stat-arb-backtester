import pandas as pd, numpy as np
from arch.bootstrap import StationaryBootstrap
from paths import VARIANTS_DIR

r = pd.read_csv(VARIANTS_DIR / "test_returns_A_5bp.csv", index_col=0).iloc[:, 0]

def ann_sharpe(x):
    return x.mean() / x.std() * np.sqrt(252)

bs = StationaryBootstrap(20, r.values)          # block length 20
ci = bs.conf_int(ann_sharpe, reps=5000, method="percentile", size=0.95)
print("point:", ann_sharpe(r.values))
print("95% CI:", ci.ravel())