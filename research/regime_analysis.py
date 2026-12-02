# research/regime_analysis.py
# run from repo root:  py -m research.regime_analysis
import numpy as np
import pandas as pd
from data.wide import load_wide_cached, load_open_prices
from engine.backtest_statistical_arbitrage import (
    run_portfolio_backtest)
from paths import VARIANTS_DIR


ANN = 252


def sharpe(x):
    """annualised Sharpe of a daily return series"""
    x = x.dropna()
    return x.mean() /x.std() * np.sqrt(ANN)    


def load_strategy_returns(cost_bps=0):
    """real (unshuffled) v0 strategy: daily returns as a Series indexed by date"""
    prices, returns = load_wide_cached()
    opens = load_open_prices(returns.index).fillna(prices).ffill()
    weights = pd.read_parquet(VARIANTS_DIR / "weights_v0.parquet")
    opens = opens.loc[weights.index[0]:]
    equity_curves, _ = run_portfolio_backtest(opens, weights, cost_bps=cost_bps)
    ec = pd.DataFrame(equity_curves).set_index("real_date")
    print(ec.columns)                         # check the equity column name
    strat_ret = ec["todays_value"].pct_change()
    return strat_ret, returns


def label_vol_regime(returns, window=60):
    """high/low vol label per day, known at yesterday's close"""
    mkt = returns.mean(axis=1)                # equal-weight market return
    vol = mkt.rolling(window).std().shift(1)  # trailing vol

    regime = pd.Series(np.where(vol > vol.median(), "high_vol", "low_vol"),
                       index=vol.index)
    regime[vol.isna()] = np.nan
    return regime


def report(df, by, title):
    """
    Print Sharpe, mean daily return and number of days for each group.

    df    : DataFrame with one row per day and two columns:
              "ret"    = the strategy's daily return that day
              "regime" = the high_vol / low_vol label for that day
            Its index is the date.
    by    : how to split df into groups. One label per row (same length as df).
              df["regime"]            -> groups "high_vol" / "low_vol"
              df.index.year           -> groups 2020, 2021, ...
              df.index < "2022-01-01" -> groups True (pre-2022) / False (post)
    title : text printed above the table, so you can tell the three
            reports apart (e.g. "by calendar year").
    """

    g = df.groupby(by)["ret"]          # one bucket of daily returns per group
    out = pd.DataFrame({"sharpe": g.agg(sharpe),     # sharpe() runs once per group
                        "mean_ret": g.mean(),        # average daily return per group
                        "n_days": g.count()})        # number of days per group
    print(f"\n=== {title} ===")
    print(out)
    return out

def main():
    strat_ret, returns = load_strategy_returns(cost_bps=0)

    # sanity check: should be close to the known 0 bp Sharpe 0.21
    print("overall Sharpe:", sharpe(strat_ret))

    regime = label_vol_regime(returns)
    df = pd.DataFrame({"ret": strat_ret, "regime": regime}).dropna()

    report(df, df["regime"],              "high vs low vol")
    report(df, df.index.year,             "by calendar year")
    report(df, df.index < "2022-01-01",   "pre-2022 (True) vs post-2022 (False)")

    # optional: save for the README
    # out.to_csv("regime_results.csv")


if __name__ == "__main__":
    main()