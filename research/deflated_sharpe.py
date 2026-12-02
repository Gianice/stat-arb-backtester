import numpy as np, pandas as pd
from scipy.stats import norm, skew, kurtosis
from paths import VARIANTS_DIR

r = pd.read_csv(VARIANTS_DIR / "test_returns_A_5bp.csv", index_col=0).iloc[:, 0].values
T, N, g = len(r), 5, 0.5772156649

sr = r.mean() / r.std()                     # daily Sharpe of A on test
sk = skew(r)
ku = kurtosis(r, fisher=False)              # non-excess

# selection-period net Sharpes (5 bp) of v0, A, B, C, D -> daily
sel = np.array([-0.289, -0.050, -0.168, -0.462, -1.376]) / np.sqrt(252)
V = sel.var(ddof=1)

sr0 = np.sqrt(V) * ((1 - g) * norm.ppf(1 - 1/N) + g * norm.ppf(1 - 1/(N*np.e)))
z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk*sr + (ku - 1)/4 * sr**2)

print(f"daily SR {sr:.4f} | skew {sk:.2f} | kurt {ku:.2f}")
print(f"SR0 (luck benchmark) daily {sr0:.4f} = annual {sr0*np.sqrt(252):.2f}")
print(f"DSR = {norm.cdf(z):.3f}")