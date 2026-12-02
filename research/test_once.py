"""
research/test_once.py: the out-of-sample test, run once.

Variant A was chosen on 2021-2024 (see the selection commit). This script
reads the 2025-2026 slice of the saved weights and reports the result.
It refuses to run twice, so the number is looked at once.
"""
import sys
import pandas as pd
from research.evaluate_variants import run_backtest, sharpe, ANN
from paths import VARIANTS_DIR

TEST_START, TEST_END = "2025-01-01", "2026-06-23"
CHOSEN = "A"          # fixed by the selection commit, not decided here
OUT = VARIANTS_DIR / "test_result.csv"


def test_metrics(name, save_returns=False):
    weights = pd.read_parquet(VARIANTS_DIR / f"weights_{name}.parquet")
    row = {"variant": name}

    for bps in (0, 5):
        ec = run_backtest(weights, bps)
        # returns computed on the full curve, then cut to the test window
        r = ec["todays_value"].pct_change().loc[TEST_START:TEST_END].dropna()
        row[f"sharpe_{bps}bp"] = sharpe(r)

        if bps == 5:
            sel = ec.loc[TEST_START:TEST_END]
            equity = (1 + r).cumprod()
            row["total_return"] = float(equity.iloc[-1] - 1)
            row["max_drawdown"] = float((equity / equity.cummax() - 1).min())
            row["annual_turnover"] = float(sel["turnover"].sum() / (len(sel) / ANN))
            row["n_days"] = int(len(r))
            if save_returns:
                # kept for the bootstrap CI
                r.to_csv(VARIANTS_DIR / f"test_returns_{name}_5bp.csv")

    w = weights.loc[TEST_START:TEST_END]
    row["avg_gross"] = float(w.abs().sum(axis=1).mean())
    row["zero_weight_days"] = int((w.abs().sum(axis=1) == 0).sum())
    return row


if __name__ == "__main__":
    if OUT.exists():
        print(f"{OUT} already exists: the test has been run. Not running again.")
        sys.exit(0)

    chosen = test_metrics(CHOSEN, save_returns=True)
    baseline = test_metrics("v0")
    baseline["variant"] = "v0 (baseline only)"

    df = pd.DataFrame([chosen, baseline]).set_index("variant")
    print(df.round(3).T)
    df.to_csv(OUT)
    print(f"saved {OUT}")