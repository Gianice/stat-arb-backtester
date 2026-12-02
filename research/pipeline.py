import pandas as pd
from data.wide import load_wide_cached
from research.factors import extract_factors, PCA_WINDOW
from research.residuals import compute_residuals
from research.ou import fit_ou
from research.signals import update_positions
from research.sizing import size_positions



def run_one_date(returns, date, prev_pos=None, k=1, sizing = 'rescale', s_close_long = 0.5, s_close_short = 0.75, pca_window = PCA_WINDOW):
    ''' 
    prev_pos: pd.Series -> prev position for all stock 
    '''

    # 1. window ending at T (nothing after T)
    win = returns.loc[:date].tail(pca_window)
    # print("window:", win.index[0], "->", win.index[-1], win.shape)

    # 2. factors, then keep only the tickers it kept
    F, loadings, w, k_info = extract_factors(win, k)
    win = win.loc[:, loadings.index]
    # print("F:", F.shape, "| tickers kept:", win.shape[1], "| k_info:", k_info)

    # 3. residuals
    alpha, betas, residual, cumres = compute_residuals(win, F)
    # print("betas:", betas.shape, "| cumres:", cumres.shape)

    # 4. OU
    ou = fit_ou(cumres)
    # print("tradeable:", ou["tradeable"].sum(), "/", len(ou))

    # 5. positions (first day, so nothing held yet)
    if prev_pos is None:
        prev_pos = pd.Series(0.0, index = cumres.columns)
    pos = update_positions(prev_pos.reindex(cumres.columns, fill_value =0.0), ou["s"], ou["tradeable"], s_close_long=s_close_long, s_close_short=s_close_short)
    # print(pos.value_counts())

    # 6. weights
    weights = size_positions(pos, betas, sizing = sizing)
    # print("sum w:", weights.sum(), "| gross:", weights.abs().sum())
    # print(weights[weights != 0])
    return pos, weights, int(ou["tradeable"].sum())
  
  
def generate_weights(returns, n_days=None, progress_every=50, k=1, sizing = 'rescale', s_close_long = 0.5, s_close_short = 0.75, pca_window = PCA_WINDOW):
    """
    returns : (dates x tickers) DataFrame of daily returns
    n_days  : if set, only run the first n_days decision dates (for testing)

    Returns (dates x tickers) target weights, decided at each date's close.
    """
    dates = returns.index[pca_window - 1:]        # first full window onward
    if n_days is not None:
        dates = dates[:n_days]

    rows = {}
    prev_pos = None
    for i, d in enumerate(dates):
        pos, weights, _ = run_one_date(returns, d, prev_pos, k=k, sizing = sizing, s_close_long = s_close_long, s_close_short=s_close_short, pca_window=pca_window)
        rows[d] = weights
        prev_pos = pos
        if progress_every and i % progress_every == 0:
            print(f"{i}/{len(dates)}  {d.date()}", flush=True)

    weights_df = pd.DataFrame(rows).T
    weights_df = weights_df.reindex(columns=returns.columns).fillna(0.0)
    return weights_df