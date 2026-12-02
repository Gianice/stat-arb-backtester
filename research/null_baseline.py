import os
import numpy as np
import pandas as pd
from data.wide import load_wide_cached, load_open_prices
from research.pipeline import generate_weights
from engine.backtest_statistical_arbitrage import (
    run_portfolio_backtest, compute_portfolio_stats)
from paths import NULL_DIR


def make_order(n_days, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_days)
    return order

def apply_order(df, order):
    shuffle = df.iloc[order]
    shuffle.index = df.index
    return shuffle


def fake_opens_from(opens, order):
    open_ret = opens.pct_change().fillna(0)
    fake_ret = apply_order(open_ret, order)
    #use the same open price, but the open return shuffle, so use comprod to generate all return at once
    return opens.iloc[0] * (1 + fake_ret).cumprod()



def run_one(returns, opens, seed, shuffle=True, cost_bps=0):
    order = make_order(len(returns), seed) if shuffle else np.arange(len(returns))
    fake_return = apply_order(returns, order)
    fake_opens = fake_opens_from(opens, order)
    weights      = generate_weights(fake_return, progress_every=None)
    fake_opens   = fake_opens.loc[weights.index[0]:]
    equity_curves, weight_log = run_portfolio_backtest(fake_opens, weights, cost_bps=cost_bps)
    stats = compute_portfolio_stats(equity_curves, weight_log)
    ec = pd.DataFrame(equity_curves).set_index('real_date')
    annual_turnover = ec['turnover'].sum() / (len(ec) / 252.0)
    return {'seed': seed, 'sharpe': stats['sharpe'],
        'avg_gross': stats['avg_gross'], 'annual_turnover': annual_turnover}
    
    
    

def run_mc(n_runs, out_csv, start_seed=1):
    prices, returns = load_wide_cached()
    opens = load_open_prices(returns.index)
    opens = opens.fillna(prices).ffill()

    # sanity check: unshuffled data must reproduce v0
    base = run_one(returns, opens, 0, shuffle=False)
    print(base, flush=True)
    assert abs(base["sharpe"] - 0.21) < 0.01, "does not reproduce v0, stop"

    # resume: skip seeds already in the CSV
    done = set()
    if os.path.exists(out_csv):
        done = set(pd.read_csv(out_csv)["seed"])

    for seed in range(start_seed, start_seed + n_runs):
        if seed in done:
            continue
        try:
            res = run_one(returns, opens, seed)
        except Exception as e:
            print(f"seed {seed} FAILED: {e}", flush=True)
            continue
        pd.DataFrame([res]).to_csv(out_csv, mode="a",
                                   header=not os.path.exists(out_csv), index=False)
        print(seed, res["sharpe"], flush=True)


if __name__ == "__main__":
    run_mc(n_runs=80, out_csv=str(NULL_DIR / "null_results.csv"), start_seed=21)
