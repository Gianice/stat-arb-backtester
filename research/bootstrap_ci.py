# research/bootstrap_ci.py
# run from repo root:  py -m research.bootstrap_ci
# first:  py -m pip install arch
import numpy as np
from arch.bootstrap import StationaryBootstrap
from research.regime_analysis import load_strategy_returns, ANN


def sharpe_arr(x):
    """Sharpe of a numpy array of daily returns (arch passes arrays, not Series)"""
    return x.mean() / x.std() * np.sqrt(ANN)


def main():
    strat_ret, _ = load_strategy_returns(cost_bps=0)
    ret = strat_ret.dropna().values

    print("point Sharpe:", sharpe_arr(ret))        # should be ~0.21

    for block in (10, 20, 40):                     # check CI isn't sensitive to block size
        bs = StationaryBootstrap(block, ret)        # average block length
        ci = bs.conf_int(func=sharpe_arr, reps=2000, method="percentile", size=0.95)
        print(f"block {block}: 95% CI = [{ci[0, 0]:.2f}, {ci[1, 0]:.2f}]")


if __name__ == "__main__":
    main()