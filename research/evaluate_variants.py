import numpy as np
import pandas as pd
from data.wide import load_wide_cached, load_open_prices
from engine.backtest_statistical_arbitrage import run_portfolio_backtest
from paths import VARIANTS_DIR

SEL_START, SEL_END = "2021-01-01", "2024-12-31"   # the only date range in this file
ANN = 252
prices, returns = load_wide_cached()
opens_all = load_open_prices(returns.index)


def sharpe(r):
    return r.mean()/ r.std() * np.sqrt(ANN)

def run_backtest(weights, cost_bps):
    

    opens = opens_all.loc[weights.index[0]:]; 
    px = prices.loc[opens.index]
    opens = opens.fillna(px).ffill()
    equity_curves, weight_log = run_portfolio_backtest(opens, weights, cost_bps=cost_bps)
    return pd.DataFrame(equity_curves).set_index("real_date")

def summarise(name):
    weights = pd.read_parquet(VARIANTS_DIR / f"weights_{name}.parquet")
    row = {"variant": name}
    for bps in (0, 5):
        ec = run_backtest(weights, bps)
        r = ec["todays_value"].pct_change().loc[SEL_START:SEL_END]   # slice AFTER the backtest
        row[f"sharpe_{bps}bp"] = sharpe(r.dropna())
        if bps == 5:
            sel = ec.loc[SEL_START:SEL_END]
            row["annual_turnover"] = sel["turnover"].sum() / (len(sel) / ANN)
    w_sel = weights.loc[SEL_START:SEL_END]
    row["zero_weight_days"] = int((w_sel.abs().sum(axis=1) == 0).sum())
    return row


if __name__ == "__main__":
    names = sorted(p.stem.replace("weights_", "") for p in VARIANTS_DIR.glob("weights_*.parquet")
                   if "old" not in p.stem)
    df = pd.DataFrame([summarise(n) for n in names]).set_index("variant")
    print(df.round(3))
    df.to_csv(VARIANTS_DIR / "selection_summary.csv")