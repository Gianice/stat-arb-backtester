import pandas as pd
from data.wide import load_wide_cached
from research.pipeline import generate_weights
from paths import VARIANTS_DIR

if __name__ == "__main__":
    prices, returns = load_wide_cached()
    weights_df = generate_weights(returns)
    VARIANTS_DIR.mkdir(parents=True, exist_ok=True)
    weights_df.to_parquet(VARIANTS_DIR / "weights_v0.parquet")
    print(weights_df.shape)

    
    
    
    
    
    