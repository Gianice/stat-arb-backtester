import pandas as pd
from data.wide import load_wide_cached, load_open_prices
from engine.backtest_statistical_arbitrage import (
    run_portfolio_backtest, compute_portfolio_stats)
from paths import VARIANTS_DIR

weights_df = pd.read_parquet(VARIANTS_DIR / "weights_v0.parquet")

prices, returns = load_wide_cached()
opens = load_open_prices(returns.index)

# ---- the NaN code goes HERE ----
opens = opens.loc[weights_df.index[0]:]
prices = prices.loc[opens.index]

print("NaN opens before fill:", opens.isna().sum().sum())
opens = opens.fillna(prices).ffill()
print("NaN opens after fill: ", opens.isna().sum().sum())
# --------------------------------

for cost_bps in [0, 5]:
    equity_curves, weight_log = run_portfolio_backtest(opens, weights_df, cost_bps=cost_bps)
    stats = compute_portfolio_stats(equity_curves, weight_log)
    print(f"1. Cost BPS: {cost_bps}\n"
      f"2. Sharpe: {stats['sharpe']:.2f}\n"
      f"3. Avg Gross: {stats['avg_gross']:.2f}\n"
      f"4. Avg Net: {stats['avg_net']:.4f}\n"
      f"5. Drawdown: {stats['drawdown']:.1%}")
    
        
    ec = pd.DataFrame(equity_curves).set_index('real_date')
    print(f'6.total cost: {ec['cost'].sum()}\n'
          f'7. mean turnover: {ec['turnover'].mean():.2f}\n'
          f'8. annual turnover: {ec['turnover'].sum()/(len(ec) / 252.0):.2f}\n'
          f'9. mean_n_traded {ec['n_traded'].mean():.2f}')
    # TODO 9: ec = pd.DataFrame(equity_curves).set_index('real_date')
    #         print total cost, mean turnover, annual turnover
    #         (sum of turnover / number of years), mean n_traded
    
    