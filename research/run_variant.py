import sys
import pandas as pd
from data.wide import load_wide_cached
from research.pipeline import generate_weights
from research.variants import VARIANTS
from paths import VARIANTS_DIR


def main(name, n_days=None):
    out = VARIANTS_DIR / f"weights_{name}.parquet"

    if out.exists() and n_days is None:
        print('skip')
        return

    _, returns = load_wide_cached()

    cfg = VARIANTS[name]
    weights = generate_weights(returns, n_days=n_days, **cfg)

    if n_days is None:
        VARIANTS_DIR.mkdir(parents=True, exist_ok=True)
        weights.to_parquet(out)

    zero_days = (weights.abs().sum(axis=1) == 0).sum()
    print(f'weight shape: {weights.shape} | zero weight days: {zero_days}')


if __name__ == "__main__":
    name = sys.argv[1]
    n_days = int(sys.argv[2]) if len(sys.argv) > 2 else None
    main(name, n_days)