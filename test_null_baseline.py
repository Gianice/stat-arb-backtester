import numpy as np
from data.wide import load_wide_cached, load_open_prices
from research.null_baseline import make_order, apply_order, fake_opens_from
from research.null_baseline import run_one


prices, returns = load_wide_cached()
opens = load_open_prices(returns.index)
opens = opens.fillna(prices).ffill()          # same fill as your backtest script

# Test 1: same seed -> same order, different seed -> different order
# print(make_order(5, 0))
# print(make_order(5, 0))
# print(make_order(5, 1))

# # Test 2: identity order changes nothing
# ident = np.arange(len(returns))
# print(apply_order(returns, ident).equals(returns))

# # Test 3: identity order gives back the original opens
# print(np.allclose(fake_opens_from(opens, ident), opens))

# # Bonus: a real shuffle gives valid prices
# fo = fake_opens_from(opens, make_order(len(opens), 0))
# print(fo.shape == opens.shape, fo.isna().sum().sum(), (fo > 0).all().all())
# print(returns.index.equals(opens.index))



res = run_one(returns, opens, seed=0, shuffle=True, cost_bps=0)
print(res)