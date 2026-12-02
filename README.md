# Systematic Strategy Backtesting & Risk Analytics Engine

A modular backtesting engine for systematic equity strategies, built from the data layer up. The emphasis is on **making the numbers trustworthy** — realistic fills, explicit transaction costs, and no look-ahead — rather than on finding alpha.

## Two strategies

| | Strategy 1 — Moving-average crossover | Strategy 2 — PCA residual statistical arbitrage |
|---|---|---|
| **Type** | Long-only trend following, per ticker | Long/short, dollar- and market-neutral portfolio (one factor in v0) |
| **Signal** | 20/50-day MA crossover with a volatility-regime filter | Mean reversion of each stock's residual after removing common factors (Avellaneda & Lee, 2010) |
| **Engine** | `engine/backtest.py` — per-ticker loop, buy/sell signals | `engine/backtest_statistical_arbitrage.py` — signed target weights, costs on turnover |
| **Status** | ✅ Complete, with results | 🚧 In progress — full pipeline runs end to end; first untuned result (v0) recorded; shuffled-returns null baseline run (N = 100), regime split and bootstrap CI done for v0; four pre-registered variants (A–D) run and variant A selected on 2021–2024 and tested once out of sample on 2025–26 (net Sharpe 0.31, 95% CI [−0.98, 1.63], deflated Sharpe 0.35: not distinguishable from luck); walk-forward not done |
| **Section** | [Results](#strategy-1--moving-average-crossover-results) | [Pipeline](#strategy-2--pca-residual-statistical-arbitrage-in-progress) |

**Strategy 1 headline:** it **captures 36% of the return available from buy-and-hold, and beats it on 13 of 87 tickers**. That is reported up front rather than buried, because the purpose of the harness is to produce numbers you can defend.

**Strategy 2** is a different kind of strategy on the same data layer: it holds long and short positions at once, so it is meant to make money whether the market rises or falls. Results will be reported against a shuffled-returns baseline, so a number only counts if it beats what the pipeline produces on pure noise.

**Strategy 2 headline (v0, untuned, first run):** gross Sharpe **0.21**, falling to **−0.32** at 5 bp of cost. The gross edge is small and not yet distinguishable from noise (t-stat ≈ 0.5), and turnover is about **116× per year**, so costs turn a small positive into a clear loss. In a 100-run shuffled-returns test the real Sharpe sat inside the distribution produced by noise (p = 0.22), so v0 is **not distinguishable from luck**. A block-bootstrap 95% CI on the Sharpe is **[−0.56, 1.00]**, which includes zero, and the result is concentrated in one year (2023). Reported as found; see [v0 result](#strategy-2--v0-result-first-untuned-run). Four pre-registered variants were then run on 2021–2024 only; the best (A, Marchenko–Pastur K) was still negative after 5 bp of cost on that period. A was then tested once on 2025–2026: net Sharpe **0.31** at 5 bp, bootstrap 95% CI **[−0.98, 1.63]**, deflated Sharpe **0.35**. The point estimate is positive, but it cannot be separated from zero or from selection luck (see [Variant log](#variant-log)).

---

## Why this exists

Most student backtests report a flattering Sharpe ratio produced by three bugs: trading at prices the strategy couldn't have known, ignoring transaction costs, and tuning parameters on the same data used to evaluate them.

This project is an attempt to build the harness that makes those mistakes hard to make — and to measure how much performance disappears once you stop making them.

---

## Data

| | |
|---|---|
| **Source** | Bloomberg terminal export (OHLCV) |
| **Universe** | Nasdaq-100 constituents (current membership) |
| **Fields** | `PX_OPEN`, `PX_HIGH`, `PX_LOW`, `PX_LAST`, `PX_VOLUME` |
| **Period** | 2 Jan 2020 – 23 Jun 2026 (1,626 trading days; the export's 1,691 rows include market holidays and a placeholder final row) |
| **Tickers after cleaning** | 101 → 88, of which 87 tradeable (`NDX Index` held out as benchmark) |
| **Rows** | 148,808 in `cleaned_data.csv` (88 × 1,691); 147,117 after `NDX Index` is held out |
| **Availability** | The Bloomberg export and the files derived from it are not distributed with this repository |

Raw data is a wide Excel sheet with a two-level column header (ticker × field). The pipeline reshapes it to a long `MultiIndex(real_date, ticker)` frame.

---

## The data pipeline (`data/datalayer.py`)

Nine steps, each addressing a specific way real market data is dirty:

1. **Load** the multi-header Excel export.
2. **Parse and validate dates** — coerce to datetime, report unparseable rows, sort chronologically, drop duplicates, set as index.
3. **Reshape wide → long** so each row is one ticker on one date.
4. **Coerce types** — force price and volume columns to numeric, and report how many values were lost to coercion. A silent string-to-NaN conversion is how bad data gets into a model.
5. **Drop non-universal tickers** — any ticker with under 50% coverage in any year is removed. Thirteen names went this way (ABNB, ALAB, APP, ARM, CEG, CRWV, DASH, FER, GEHC, PLTR, RKLB, SNDK, WBD), all recent listings without full history.
6. **Align dates across tickers** — keep only dates where every surviving ticker reports, so cross-sectional comparisons are like-for-like.
7. **Flag impossible prices and outlier volume** — rows violating `low ≤ open, close ≤ high` are nulled; volume more than 3 standard deviations from the ticker's mean is nulled. Gaps are forward-filled with a **limit of 3 days**, so a long outage stays visible as missing rather than being invented. After the fill, 187 volume values remain missing; prices have none.
8. **Add derived series** — simple and log returns, computed per ticker.
9. **Validate** — residual NaNs, mismatched row counts, negative prices, and share of flat closes. Failures are reported, not silently swallowed.

Output: `cleaned_data.csv`, indexed on `(real_date, ticker)`.

### A bug worth recording

The OHLC sanity check originally used strict inequalities (`low < open < high`). That nulls any bar where a stock **closes at its high or opens at its low** — which is common on trend days, and precisely the bars a momentum strategy cares about. Nulled bars were then forward-filled, producing a flat close and a fabricated 0.00% return.

Measured by the share of bars whose close equals the previous close:

| | Flat closes | Share |
|---|---|---|
| Strict `<` | 15,020 / 148,808 | 10.09% |
| Inclusive `<=` | 6,585 / 147,117 | **4.48%** |

**8,435 bars recovered.** The residual 4.48% is still worth investigating — part of it traces to one ticker (see *Known limitations*).

The count excludes each ticker's first bar, whose return is set to zero because there is no previous close. Counting raw zeros instead gives 6,672 (4.54%) — exactly 87 more, one per ticker.

### Wide format for cross-sectional work (`data/wide.py`)

The backtest loop works ticker by ticker on the long panel; PCA needs every ticker side by side. `load_wide()` pivots the panel into two `days × tickers` frames — prices and simple returns — drops `NDX Index` (a benchmark, not a tradeable name), and removes days on which every ticker's return is exactly zero (market holidays carried through by the date alignment).

Result: **1,626 days × 87 tickers, no missing values, 2 Jan 2020 – 23 Jun 2026.** 65 all-zero days removed. Most are US market holidays, but the last is not: **24 June 2026 is a placeholder row in the vendor export**, with all 88 series carrying the previous close — every return that day is exactly zero, on a normal Wednesday. The export was most likely pulled before that day's close.

`load_wide_cached()` writes both frames to parquet and reuses them, rebuilding automatically whenever the source CSV is newer than the cache — so a fix to the cleaning pipeline can never be silently masked by stale cached data. Paths are anchored to the file's own location rather than the working directory.

---

## Anomaly detection (`data/quality.py`)

An Isolation Forest flags unusual bars on six scale-free features: return, absolute return, intraday range as a share of price, log volume, change in log volume, and the residual of absolute return regressed on log volume.

Four design choices, all deliberate:

- **Flag, don't delete.** Downstream code decides what to do. Nulling rows destroys the evidence and makes it impossible to count what was caught.
- **Fit per ticker.** A normal day for a volatile small-cap is an extreme event for a mega-cap.
- **Engineer away the diagonal.** Isolation Forest splits on one feature at a time, so its decision boundaries are axis-parallel and it approximates a diagonal relationship poorly. Large moves arrive on large volume — a diagonal in (`abs_ret`, `log_volume`) space. Regressing one on the other and handing the model the residual turns that diagonal into a single column one cut can isolate. The residual is uncorrelated with the regressor by construction.
- **`contamination` is an assumption, not a discovery.** It fixes where the threshold falls, not what the scores are.

### What it found

1,496 of 148,808 bars flagged (1.01% — by construction, not a finding; the count includes `NDX Index`, which is scored alongside the stocks). Because the model is fit per ticker on equal-length histories, every ticker is flagged the same number of times, so tickers are ranked by their single worst score instead. The count is not the result; the review is:

**Every one of the ten highest-scoring bars is a genuine event, not a data error.**

- **Seven are the March 2020 COVID crash** — EXC +18.0% on 17 March, CSCO +13.4% and PEP +10.5% on 13 March, and further moves in PEP and XEL between 12 and 20 March.
- **One is the 9 November 2020 vaccine rotation** — ROST +15.6%.
- **One is the 9 April 2025 tariff reversal** — ADI +18.4%.
- **One is stock-specific** — VRTX −20.6% on 5 August 2025.

The first nine share dates *across tickers*, which is the signature of a market-wide event. VRTX is the exception: one ticker on one day, the pattern a data error would also produce. So it was checked: the price stepped from 472 to 375 and stayed there, trading between 366 and 388 for the following week. A bad print jumps and snaps back; this is a level shift, consistent with company news that day, and is treated as genuine.

So the flag is an **extreme day** marker, not a **bad data** marker, and the cleaning pipeline passes: no fat fingers, stale prints or missed split adjustments among the worst-scoring rows. Rows are flagged, never dropped — deleting March 2020 would remove precisely the days that determine whether a strategy survives.

**The per-ticker fit shows up in who ranks highest.** By worst single day, the top of the list is utilities and defensives — EXC, XEL, PEP, PAYX — not the high-volatility names. `NVDA` does not appear. An 18% day is genuinely stranger for a utility than for a semiconductor name; a pooled fit would have ranked it the other way round.

Ranking by *mean* score inverts the list — NVDA, MU, TSLA, CRWD, STX lead — but the spread across tickers is 0.439–0.442, too narrow to mean anything. Mean score is not used.

---

## Architecture

```
data/
  datalayer.py            load → clean → validate → cleaned_data.csv
  quality.py              Isolation Forest anomaly flagging
  wide.py                 long panel → wide prices/returns, parquet cache; load_open_prices() for open-price fills

strategy/
  base.py                 Strategy ABC — the contract every strategy implements
  ma_crossover.py         20/50 moving-average crossover

risk/
  filters.py              volatility-regime overlay (blocks entries, never exits)

engine/
  backtest.py                         Strategy 1: per-ticker loop, fill pricing, costs
  backtest_statistical_arbitrage.py   Strategy 2: long/short portfolio, target weights, turnover costs

research/
  metrics.py              performance and risk metrics
  factors.py              Strategy 2: rolling PCA factor extraction
  residuals.py            Strategy 2: factor regression and cumulative residuals
  ou.py                   Strategy 2: OU fit and ADF stationarity filter
  signals.py              Strategy 2: s-score → positions (+1 / −1 / 0)
  sizing.py               Strategy 2: positions → dollar- and factor-neutral weights (QP)
  pipeline.py             Strategy 2: one trade date, factors → residuals → OU → positions → weights; generate_weights() loops over all dates
  null_baseline.py        Strategy 2: shuffled-returns Monte Carlo (shuffle → fake opens → full pipeline → backtest → Sharpe)
  diagnostics.py          Strategy 2: residual cross-correlation check
  regime_analysis.py      Strategy 2: Sharpe by volatility regime, calendar year and pre/post-2022 (v0 weights, 0 bp)
  bootstrap_ci.py         Strategy 2: stationary block-bootstrap 95% CI on the v0 Sharpe
  variants.py             Strategy 2: config for v0 and variants A–D (one dict entry per variant)
  run_variant.py          Strategy 2: generates and saves weights for one variant → results/variants/weights_NAME.parquet
  evaluate_variants.py    Strategy 2: backtests every saved variant and reports the selection period (2021–2024) only
  test_once.py            Strategy 2: the out-of-sample test (2025–26) for the chosen variant, run once; refuses to run twice
  bootstrap_test.py       Strategy 2: stationary block-bootstrap 95% CI on the test-period Sharpe
  deflated_sharpe.py      Strategy 2: deflated Sharpe for the chosen variant (N = 5 trials)

tests/
  test_backtest_statistical_arbitrage.py   long/short engine checks (Strategy 2 engine)
  test_sizing.py                           sizing checks (neutrality, sign, degenerate books)

main.py                   wiring only (Strategy 1)
paths.py                  output folders (results/null, results/variants, results/validation)
scratch_loop.py           Strategy 2: calls generate_weights over every date → results/variants/weights_v0.parquet
run_backtest_stat_arb.py  Strategy 2: weights + open prices → backtest at 0 and 5 bp
analyse_null.py           Strategy 2: reads results/null/null_results.csv, prints N, mean, std and the p-value, draws the histogram

results/                  generated files (git-ignored): null/ (Monte Carlo runs), variants/ (weights per variant), validation/ (regime and CI tables)
```

The separation is the point. `engine/backtest.py` contains no reference to moving averages; `strategy/ma_crossover.py` contains no reference to cash or fills. A new strategy is one file implementing one method, and it inherits the entire evaluation harness — same costs, same metrics, same tests — which is what makes two strategies **comparable**.

---

## Backtest conventions

Stated explicitly, because these choices are what separate a plausible backtest from a misleading one:

- **Timing.** Decide on bar *t−1*'s close → fill at bar *t*'s close → mark to market at bar *t*'s close. The execution lag is applied by the engine, not the strategy, so a strategy author cannot introduce look-ahead by accident. Filling at *t*'s **open** would be more realistic; filling at *t*'s close is conservative in the sense that it uses no information the signal didn't have, but it does assume a fill at a price observed at the end of the day. Strategy 1 fills at the close. **Strategy 2 fills at the open** (`PX_OPEN`): weights decided on day *t*'s close are executed at day *t+1*'s open (`execution_lag=1`).
- **Costs.** One `cost_bps` parameter per fill: buys fill above the reference price, sells below. A round trip therefore pays the cost twice. It collapses half-spread, commission and market impact into a single figure — the honest resolution available from daily bars.
- **Position sizing.** All-in / all-out, one position per ticker, each ticker on its own full capital. This is **not a portfolio backtest**; a portfolio allocation layer is on the roadmap.
- **Volatility filter.** Blocks new entries when realised volatility is unusually elevated; never blocks exits. During the warm-up period, when the regime is unknown, entries are permitted — "I don't know yet" is treated differently from "conditions are dangerous."
- **Correctness check.** `tests/test_backtest_statistical_arbitrage.py` and `tests/test_sizing.py` assert hand-computed values on toy cases: long/short engine P&L, and sizing neutrality, sign and degenerate books. Every engine bug found during development was caught by a three-bar toy test, never by reading the code.

---

## Strategy 1 — Moving-average crossover (results)

20/50 moving-average crossover with a 60-day volatility filter, 87 tickers, Jan 2020 – Jun 2026.

**2,909 signals fired** — 1,320 entries, 1,589 exits. More exits than entries is expected: the volatility filter blocks entries but never exits. Median 30 trades per ticker over 6.5 years.

### Headline: the strategy loses to doing nothing

| | |
|---|---|
| Tickers where the strategy beat buy-and-hold | **13 of 87** (15%) |
| Median total return — strategy | +45.3% |
| Median total return — buy-and-hold | **+137.1%** |
| Median edge | **−88.1 pp** |
| **Capture ratio** (Σ strategy ÷ Σ buy-and-hold) | **36.2%** |
| Median Sharpe, gross | 0.333 |
| Median Sharpe, net of 5 bp | 0.322 |
| Buy-and-hold `NDX Index` | +236.0% |

**The strategy captured just over a third of the return available from buying once and holding.** On 85% of the universe, doing nothing was better.

The index itself (8,733 → 29,347) beat the median constituent by about 100 points. That gap is cap-weighting: the index return was carried by a few very large winners, while the typical stock did much less.

This is the expected failure mode of a long-only trend-following rule during a sustained uptrend: the system sits in cash whenever the short average is below the long one, and each whipsaw exits near a local low and re-enters higher. The 2020–2026 Nasdaq-100 was close to the worst possible environment for it.

A median Sharpe of 0.333 is not an investable result. It is reported because a harness that only produces flattering numbers is not a harness.

### One row that explains the whole result

`NVDA` ranked **4th best by Sharpe (1.06)** of all 87 tickers — and returned **+786% against buy-and-hold's +3,301%**.

Both numbers are correct, and they disagree because they measure different things. Sharpe rewarded the strategy for sitting out NVDA's drawdowns; total return shows what sitting out cost — roughly 2,500 percentage points. Any evaluation that reported only risk-adjusted performance would have called this a success.

### The "wins" are mostly downside avoidance, not alpha

Of the 13 tickers where the strategy beat buy-and-hold, four are cases where **buy-and-hold lost money and the strategy lost less** (INTU, CMCSA, PYPL, KHC), and two more are names where buy-and-hold made under 16% (TRI, PAYX). Only three — WDC, META, PDD — are wins on a stock that rose strongly.

| Ticker | Strategy | Buy-and-hold | Edge |
|---|---|---|---|
| WDC | +1630% | +957% | +674 pp |
| META | +315% | +174% | +141 pp |
| PDD | +202% | +102% | +100 pp |
| INTU | +62.9% | −1.5% | +64 pp |
| TRI | +62.0% | +7.0% | +55 pp |
| CMCSA | +0.9% | −49.3% | +50 pp |
| PAYX | +60.8% | +15.2% | +46 pp |
| PYPL | −17.8% | −61.4% | +44 pp |
| KHC | −6.4% | −30.1% | +24 pp |
| CTAS | +167% | +151% | +16 pp |

And the losses are concentrated in the biggest winners:

| Ticker | Strategy | Buy-and-hold | Edge |
|---|---|---|---|
| NVDA | +786% | +3301% | −2514 pp |
| STX | +101% | +1646% | −1544 pp |
| KLAC | +127% | +1272% | −1145 pp |
| TSLA | +143% | +1268% | −1125 pp |
| CRWD | +233% | +1265% | −1033 pp |
| MU | +825% | +1856% | −1030 pp |
| LRCX | +320% | +1170% | −850 pp |
| AMD | +358% | +1034% | −675 pp |

**Four of the 15 best tickers by Sharpe — NVDA, MU, LRCX and AMD — are also among the 10 worst by edge.** NVDA is not an isolated case: on the strongest trends, a high Sharpe and a large shortfall against buy-and-hold come together.

The honest characterisation is therefore: **this is a drawdown-avoidance overlay, not a return generator.** On names that fell it lost less; on names that rose it captured a fraction. Whether that trade is worth making depends entirely on the objective — but it is not what "a profitable strategy" means.

### Cost sensitivity

| Cost (bps) | Median Sharpe | Median total return |
|---|---|---|
| 0 | 0.333 | +45.34% |
| 2 | 0.329 | +44.18% |
| 5 | 0.322 | +42.47% |
| 10 | 0.311 | +39.88% |
| 20 | 0.289 | +36.56% |
| 50 | 0.224 | +26.60% |

**The strategy is largely cost-insensitive.** At a realistic 5 bp it loses 3% of its Sharpe, and survives to 0.224 even at 50 bp. The reason is visible in the trade count — at a median of 30 trades over 6.5 years there is very little to tax.

This is the one genuinely favourable property the test found, and it is a property of the *turnover*, not of the signal.

### Where it worked, and why that's a warning

| Ticker | Total return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| WDC | +1630% | 1.32 | −50.1% | 21 |
| AVGO | +606% | 1.11 | −26.1% | 20 |
| MU | +825% | 1.06 | −42.6% | 25 |
| NVDA | +786% | 1.06 | −41.3% | 34 |
| GOOGL | +242% | 0.94 | −30.4% | 24 |

The top of the table is almost entirely **semiconductors and semiconductor equipment** — WDC, AVGO, MU, NVDA, TER, MRVL, AMAT, LRCX, AMD, ASML, LITE. Moving-average crossover works where there are long sustained trends, and that is where the trends were. This is not a general edge; it is a bet on trend persistence, and the table shows exactly which names happened to supply it.

Drawdowns of 40–60% across the leaders are worth naming too. The volatility filter blocks *entries* during turbulent regimes but has no exit rule, so it cannot protect against a drawdown that begins while a position is already open.

`WDC` tops both the Sharpe ranking and the edge ranking, which is the usual signature of a data problem — so it was checked. Its five largest daily moves are 28.7%, 20.4%, 18.3%, 17.7% and 16.8%, with no 2× or 0.5× discontinuity of the kind an unadjusted split or spinoff produces. The 10.6× price ratio is built from many moves rather than one jump, so the figure appears genuine.

---

## Strategy 2 — PCA residual statistical arbitrage (in progress)

Remove the part of each stock's return explained by common factors, then bet that the leftover drift reverts. Follows Avellaneda & Lee (2010).

### A. Steps

Notation: $N$ = stocks (87), $T$ = window length (252 days), $K$ = factors kept, $t$ = day, $i$ = stock, $k$ = factor.

**1. Rolling returns** — `load_wide_cached()` (`data/wide.py`), rolling loop in `research/factors.py`

For each trade date, take the previous $T$ days of returns, excluding the trade date (no look-ahead):

$$R = [\,r_{i,t}\,] \in \mathbb{R}^{T \times N}$$

- $r_{i,t}$ = simple return of stock $i$ on day $t$

**2. Standardise** — `extract_factors()` (`research/factors.py`)

$$Rs_{i,t} = \frac{r_{i,t} - \bar{r}_i}{\sigma_i}$$

- $\bar{r}_i$, $\sigma_i$ = mean and std of stock $i$ *within the window*
- Every stock gets mean 0, std 1, so volatile names don't dominate.

**3. Correlation matrix** — `extract_factors()`

$$C = \frac{Rs^\top Rs}{T-1} \in \mathbb{R}^{N \times N}$$

- $C_{ij}$ = correlation between stocks $i$ and $j$ (covariance of standardised returns)

**4. Eigendecomposition** — `extract_factors()`

$$C\,v_k = \lambda_k\,v_k$$

- $v_k$ = eigenvector: weights across all stocks (a factor portfolio); $\lambda_k$ = variance it explains, $\sum_k \lambda_k = N$
- Sorted descending; signs fixed each window so a factor can't flip day to day.

**5. Choose K** — `choose_k()` (`research/factors.py`)

$$\text{keep } \lambda_k > \lambda_{\max} = \left(1 + \sqrt{N/T}\right)^2 \approx 2.52 \quad \text{(Marchenko–Pastur)}$$

- $\lambda_{\max}$ = the largest eigenvalue pure noise can produce with $N$ stocks and $T$ days.
- Factor returns: $F = Rs \, v_{1..K} \in \mathbb{R}^{T \times K}$

**6. Factor regression → residual** — `compute_residuals()` (`research/residuals.py`)

$$r_i = \alpha_i + F\beta_i + \varepsilon_i$$

- $\alpha_i$ = intercept; $\beta_i \in \mathbb{R}^K$ = stock $i$'s exposure to each factor; $\varepsilon_i$ = residual, the stock-specific return
- Solved for all stocks at once: $R = [\mathbf{1}, F]\,\text{coef}$, with $\text{coef} \in \mathbb{R}^{(1+K) \times N}$

**7. Cumulative residual** — `compute_residuals()`

$$X_{i,t} = \sum_{s \le t} \varepsilon_{i,s}$$

- $X$ = how far the stock has drifted from where the factors say it should be.

**8. OU fit, ADF and score** — `fit_ou()` (`research/ou.py`)

$$X_{t+1} = a + b\,X_t + \zeta_t \qquad \text{(AR(1), discrete form of } dX = \kappa(m - X)\,dt + \sigma\,dW)$$

| Quantity | Formula | Meaning |
|---|---|---|
| $\kappa$ | $-\ln(b) \times 252$ | speed of reversion (needs $0 < b < 1$) |
| half-life | $\ln 2 \,/\, (-\ln b)$ days | days for the gap to halve |
| $m$ | $a \,/\, (1 - b)$ | equilibrium level $X$ reverts to |
| $\sigma_{eq}$ | $\sqrt{\text{Var}(\zeta) \,/\, (1 - b^2)}$ | typical distance of $X$ from $m$ |
| $s$ | $(X_t - m) \,/\, \sigma_{eq}$ | how stretched $X$ is, in $\sigma$ units |

- **ADF test:** $H_0$: random walk ($b = 1$). Trade only if $p < 0.05$ **and** half-life is 1–30 days (`tradeable`).

### B. Positions — `update_positions()` (`research/signals.py`)

| Yesterday | Condition | Today |
|---|---|---|
| flat | tradeable and $s < -1.25$ | long (+1) |
| flat | tradeable and $s > +1.25$ | short (−1) |
| long | $s > -0.50$ | close |
| short | $s < +0.75$ | close (earlier: borrow cost) |
| any | not tradeable | close |

No direct long↔short flip; positions pass through flat.

### C. Sizing and hedging — `size_positions()`, `hedge_qp()` (`research/sizing.py`)

The positions above choose *direction*, but the mix of names can carry hidden market or factor exposure (e.g. long mostly high-$\beta$ stocks). Sizing removes it, so P&L comes only from the residuals.

Notation (one day, **all $n = 87$ tickers**): $y \in \{+1,0,-1\}^n$ = positions (0 = no signal), $B \in \mathbb{R}^{n \times K}$ = betas, $w \in \mathbb{R}^n$ = weights.

$$\min_{w} \; \lVert w - y \rVert^2$$

$$\text{subject to} \quad \sum_i w_i = 0 \;\;\text{(dollar-neutral)}, \qquad B^\top w = 0 \;\;\text{(factor-neutral: the hedge)}, \qquad y_i w_i \ge 0 \;\;\text{(keep the signal's sign, or } w_i = 0)$$

- A quadratic program, solved with `cvxpy`. Without the sign constraint it equals the regression residual of $y$ on $[\mathbf{1}, B]$, i.e. $w = y - Z(Z^\top Z)^{-1}Z^\top y$ with $Z = [\mathbf{1}, B]$ (shown via Lagrange multipliers). The sign constraint stops the hedge from betting against a stock's own signal.
- Then scaled to 1× gross: $w \leftarrow w \,/\, \sum_i \lvert w_i \rvert$.
- **Hedge with the whole universe.** The first version solved the QP over active names only (those with $y_i \neq 0$). With only a few active names there is almost nothing to hedge with, and the hedge cancelled the whole book: only 3.3% of days ended up with a position. Including all 87 tickers fixes this, because a flat name ($y_i = 0$) has no sign constraint ($y_i w_i \ge 0$ is trivially true) and can take either sign to repair the neutrality, while the objective pulls it back toward 0. Days with a hedged book rose from 3.3% to 88.3%. The consequence is that flat tickers now carry small nonzero weights (the hedge basket): on thin days only about half of gross sits in the signal names.
- **Guard (solver noise):** the solver returns values near 1e-9 rather than exact zeros. If the book is degenerate ($\sum_i \lvert w_i \rvert < 10^{-4}$), return zeros instead of rescaling, because dividing by a tiny gross amplifies noise into fake weights.
- **Book P&L:** $\sum_i w_i(\beta_i^\top F + \varepsilon_i) = \sum_i w_i \varepsilon_i$, since $\sum_i w_i \beta_i = 0$.
- Toy check: $y = [+1,-1,+1,-1]$, $\beta = [1.2, 0.8, 0.9, 1.1]$ → $w \approx [+0.17, -0.17, +0.33, -0.33]$; $\sum w = 0$, $\sum w\beta = 0$, $\sum \lvert w \rvert = 1$.

### D. Findings so far (one 252-day window)

- **K:** Marchenko–Pastur keeps 3–4 factors across 1,374 windows; the paper's 55%-variance rule wants 9 (range 3–15), mostly noise.
- **PC1** is the market with a tilt: 74 of 87 load positively; the 13 that don't are defensives with small loadings.
- **Residual:** 3 factors explain ~60% of a typical stock's variance (residual std / raw std = 0.63).
- **K in v0 is 1, not 3–4.** The v0 backtest removes a single market-like factor, so the residuals still contain sector moves. The Marchenko–Pastur K (3–4) is a planned variant, not what v0 used.
- **Mean reversion is weak so far:** all 87 have $b < 1$ (forced by $X$ ending at 0), but only 11 pass ADF vs ~4 expected by chance; only WDC and TRI pass strongly.

### Strategy 2 — v0 result (first untuned run)

Recorded before any tuning, so later changes can be compared against it honestly. **One run, one parameter set.** Variants tried after v0: four, all pre-registered (A–D, see the [variant log](#variant-log)). Code state: git tag `v0-baseline`.

**Setup:** 87 tickers; 252-day PCA window, **K = 1** (a single market factor, fixed for all windows; the Marchenko–Pastur rule gives 3–4 and is a planned variant); OU/ADF filter (p < 0.05, half-life 1–30 days); open at |s| > 1.25, close at s > −0.50 (long) / s < +0.75 (short); hedge over all 87 tickers; rescaled to 1× gross daily; 20% no-trade band; decisions on day *t*'s close, filled at day *t+1*'s open. The first 251 days are warm-up, so weights run 30 Dec 2020 – 23 Jun 2026 (1,375 days).

| | 0 bp | 5 bp |
|---|---|---|
| Sharpe | 0.21 | −0.32 |
| Total return | +9.9% | −19.9% |
| Max drawdown | −15.9% | −28.2% |
| Total cost paid | $0 | ≈ $29k |

Book shape (same in both runs): average gross 0.90 (below 1 because some days hold no position), average net ≈ 0, mean daily turnover 0.46, **annual turnover ≈ 116×**, about 81 tickers traded per day.

**How to read it**

- **The gross edge is small.** A Sharpe of 0.21 over about 5.5 years gives a t-stat of roughly 0.21 × √5.5 ≈ 0.5, far from the ~2 needed to call it real. Whether it can be told apart from luck is tested in the next section.
- **Costs make it worse, but they are not the whole story.** Annual turnover of 116× means a 5 bp cost drags about 116 × 0.0005 ≈ 5.8% of equity per year. The gross return is roughly 1.8% per year, so the strategy only survives costs below about 1.5 bp per dollar traded. Even at 0 bp the result is weak, so cutting turnover cannot create an edge that is not there.
- **Why turnover is so high.** On days when the set of signal names changes (about 52% of days), the target book moves by a median of 0.67 of equity. On days when it does not change (about 35%), the median move is 0.003. The hedge basket drifting from day to day is *not* the cause. The book is concentrated (about 2–3 signal names at a time) and is rescaled to 1× gross every day, so any name opening or closing resizes every other name, even when its own signal did not change.

### Strategy 2 — v0 validation: shuffled-returns null baseline

**Question:** would this pipeline produce a Sharpe of 0.21 on data with no time-series signal? There is no formula for the null distribution of a whole pipeline (PCA, OU fits, a QP per day, a backtest), so it is built by simulation (a permutation Monte Carlo test).

**Method**

- **H0:** there is no mean reversion in time. Shuffling the days makes H0 true by construction.
- **Shuffle:** the rows (dates) of the returns table are reordered with one random order shared by all 87 tickers, so which stocks move together on a day is kept and only the time order is destroyed.
- **Fake prices:** the engine trades at the open, so the open prices are rebuilt from the same shuffle applied to open-to-open returns (`cumprod` from the real first open). Real opens would be unrelated to the shuffled weights.
- **Everything else identical to v0:** same code, same settings, 0 bp. Each run uses a recorded seed; results are appended to `results/null/null_results.csv`.
- **Test statistic and p-value:** the Sharpe at 0 bp, and p = (number of fake Sharpes ≥ real + 1) / (N + 1).
- **Safety check:** every run of `research/null_baseline.py` first runs the unshuffled data and asserts that it reproduces the v0 Sharpe.

**Result (100 runs):** the real Sharpe (0.214) lies inside the distribution of shuffled-data Sharpes: 21 of 100 fake runs were at or above it, so p = (21 + 1) / (100 + 1) = **0.22** (standard error about 0.04). v0 is not distinguishable from noise.

Fake Sharpe: mean **−0.10**, standard deviation **0.39**, range −1.13 to +0.92. Fake-run annual turnover averages **106×** against 116× for the real run, so the shuffled runs trade about as much as the real one. The real Sharpe is about 0.8 standard deviations above the fake mean, which is not enough to rule out luck. The fake mean is slightly negative, so the pipeline tends to lose a little on data with no time-series structure.

**How to read it**

- **A high p-value does not prove there is no edge.** The standard error of an annualised Sharpe over about 5.5 years is roughly 0.43 (the fake runs show 0.39), so only a large edge (Sharpe around 0.85 or more) would stand out at the 5% level. This test cannot see a modest real edge.
- **What the null does and does not test.** Shuffling days removes serial dependence, volatility clustering and regimes, so it tests "no mean reversion in time", not "no signal of any kind".
- **p has its own error:** about sqrt(p(1−p)/N). With N = 100 and p = 0.22 that is about 0.04, which is enough when p is clearly large and too noisy near a threshold such as 0.05 (more runs would be needed there).

### Strategy 2 — v0 robustness: regime split and bootstrap CI

Both checks use the v0 strategy as run, at 0 bp (the signal itself), on `weights_v0.parquet`. Neither involves any tuning.

**Regime split** (`research/regime_analysis.py`). The strategy's daily returns come from the equity curve. Each day is labelled by the market's recent volatility: trailing 60-day standard deviation of the equal-weight average return of the 87 stocks, **lagged one day** so a day's label uses only information known at the previous close, split at the median. Sharpe is mean ÷ std of daily returns × √252 within each group.

| Regime | Sharpe | Mean daily return | Days |
|---|---|---|---|
| High volatility | 0.35 | 0.0136% | 591 |
| Low volatility | 0.13 | 0.0059% | 783 |

| Year | Sharpe | Days |
|---|---|---|
| 2021 | 0.19 | 252 |
| 2022 | −0.02 | 251 |
| **2023** | **0.93** | 250 |
| 2024 | 0.25 | 252 |
| 2025 | −0.02 | 250 |
| 2026 (to 23 Jun) | −0.01 | 118 |

(2020 holds a single day, because weights start after the 252-day PCA warm-up, so it has no Sharpe.)

**Block-bootstrap confidence interval** (`research/bootstrap_ci.py`). The daily returns are resampled in blocks of consecutive days (stationary bootstrap, `arch` package, 2,000 resamples), a Sharpe is computed for each resampled history, and the 2.5th and 97.5th percentiles give the 95% interval. Point estimate: 0.214.

| Mean block length (days) | 95% CI for Sharpe |
|---|---|
| 10 | [−0.54, 0.96] |
| 20 | [−0.56, 1.00] |
| 40 | [−0.49, 0.95] |

**How to read it**

- **The interval includes zero at every block size**, and the answer does not depend on the block length. About 5.5 years of data cannot separate this Sharpe from zero, which agrees with the shuffled-returns test.
- **The strategy is not stable across years.** 2023 (0.93) carries the overall 0.21; 2022, 2025 and 2026 are about zero, and 2021 and 2024 are modest. This is a statement about where the performance came from, not about which years will work.
- **High volatility looks better than low (0.35 vs 0.13), but this is descriptive only.** Each bucket covers about three years, so its Sharpe has a standard error of roughly 0.5 or more, and a gap of 0.22 is well inside that. The median cut-off is computed over the full sample, which is also not available in real time. Trading only in high-volatility regimes would be a new variant and would have to be logged, tested on the hold-out and counted in the deflated Sharpe.
- **The sample starts in 2021.** The COVID crash of March 2020 falls inside the PCA warm-up, so it is not part of the traded period, and a "pre-2022 vs post-2022" split is effectively 2021 (0.19) against 2022 onward (0.22).
- **What the bootstrap does not cover.** It measures sampling noise on this one run. It does not account for the choices made to get here, which is what the deflated Sharpe is for.

### Variant log

**Pre-registration** (written 2 Dec 2026, before any variant was run).

- **Split.** Selection uses 2021-01-01 to 2024-12-31 only. The test period is 2025-01-01 to 2026-06-23 and is evaluated once, for one chosen variant. v0's year-by-year Sharpe for 2025 and 2026 was seen earlier (about 0), so the test period is not blind for v0. No variant is chosen using it.
- **Variants** (one change each from v0, capped at four):
  - A: factors K from the Marchenko–Pastur rule (3–4) instead of K = 1.
  - B: fixed per-name sizing. Each signal name gets weight ±0.05 and the QP hedge runs without the daily rescale to gross 1.
  - C: wider close band. Close long at s > −0.25 and short at s < +0.25.
  - D: 126-day PCA / OU window instead of 252.
- **Selection rule.** Highest net Sharpe at 5 bp on the selection period. If two variants are within 0.05 Sharpe, the lower annual turnover wins. If no variant beats v0 on the selection period, v0 is the chosen one.
- **Test.** The chosen variant's net Sharpe at 5 bp on the test period, a stationary block-bootstrap 95% CI (block 20), and a deflated Sharpe with N = 5 trials (four variants plus v0). Pass criterion: net Sharpe above 0 on the test period. A pass with a CI that includes 0 is reported as "not significant", not as an edge.
- **Walk-forward.** Fold 1: choose on 2021–2022, test 2023. Fold 2: choose on 2021–2023, test 2024. Fold 3: choose on 2021–2024, test 2025–26. The test periods are concatenated and one Sharpe is reported.
- **Logging.** Every variant is logged below, including the ones that fail.
- **Not done in this round.** The selection-aware null rerun (the shuffled-data test with the same selection applied to each fake dataset): it needs every variant run on every fake dataset, so it is planned.

| Variant | Change from v0 | Sharpe 0 bp | Sharpe 5 bp | Annual turnover |
|---|---|---|---|---|
| v0 | K = 1, gross rescaled to 1 daily, open 1.25 / close 0.50–0.75 | 0.21 | −0.32 | ≈ 116× |

The v0 row above is the full period (Dec 2020 – Jun 2026), recorded before pre-registration. The table below is the **selection period only (2021-01-01 to 2024-12-31)**, which is what the selection rule uses. Weights are generated for every date, then the backtest returns are cut to the selection window before any metric is computed; a weight at date t uses only data up to t, so the later dates do not change the selection numbers.

**Selection result** (2 Dec 2026, 2021–2024 only):

| Variant | Change from v0 | Sharpe 0 bp | Sharpe 5 bp | Annual turnover | Zero-weight days |
|---|---|---|---|---|---|
| v0 | K = 1, gross rescaled to 1, close −0.50 / +0.75, 252-day window | 0.328 | −0.289 | 122× | 89 |
| **A** | K from Marchenko–Pastur (3–4) | **0.665** | **−0.050** | 125× | 63 |
| B | fixed ±0.05 per name, no rescale | 0.335 | −0.168 | 24× | 89 |
| C | close long at s > −0.25, short at s < +0.25 | 0.097 | −0.462 | 113× | 68 |
| D | 126-day PCA / OU window | −0.728 | −1.376 | 154× | 148 |

**Selected: A.** It has the highest net Sharpe at 5 bp, 0.24 above v0 and 0.12 above B, so the 0.05 tie band and the turnover tie-break did not apply. Nothing was tuned after seeing these numbers, and the selection rule is unchanged from the pre-registration.

**How to read it**

- **Every variant is still negative after 5 bp of cost on the selection period, including the best one.** A beating the others is a ranking among four negative net results, not an edge. The differences between variants are small relative to the sampling noise of a Sharpe over four years (the v0 bootstrap interval was about ±0.8 over 5.5 years), so the ranking itself is weak evidence.
- **B's turnover is not comparable to the others.** Turnover is a fraction of equity, and B's fixed 0.05 sizing holds a smaller book than v0 on most days, so its turnover is lower mostly because it holds less. Its pre-cost Sharpe (0.335) is the same as v0's (0.328), and its cost drag in Sharpe terms (0.50 against 0.62 for v0) is similar, not five times smaller. Dividing turnover by average gross would be the fair comparison; this is not yet computed.
- **C holds positions longer, not shorter.** Its thresholds are closer to s = 0, so a long waits for s to rise above −0.25 instead of −0.50, and a short waits for s to fall below +0.25 instead of +0.75. Turnover fell slightly (113× against 122×), and the pre-cost Sharpe fell from 0.33 to 0.10. A plausible reading is that waiting for the last part of the reversion adds exposure time without adding return; this was not tested.
- **D is much worse.** With half the data, its pre-cost Sharpe is negative, it has the most zero-weight days (148 against 89) and the highest turnover. A plausible reason is noisier PCA and OU estimates and fewer names passing the ADF and half-life filter; this was not tested.
- **The pre-registered "wider close band" wording for C** meant the thresholds listed above (−0.25 and +0.25). The pre-registration text is left as written.

**Variants and the number of trials.** Five configurations were run (v0, A, B, C, D), so N = 5 for the deflated Sharpe. No other variant was tried.

### Out-of-sample test (2025-01-01 to 2026-06-23, run once)

Variant A was selected on 2021–2024 and committed before the test window was touched. It was then evaluated once, as set out in the pre-registration. v0 is shown as a baseline only; it was not a candidate. The weights for both were generated over the full history, the backtest was run, and the returns were cut to the test window afterwards (a weight at date t uses only data up to t).

| | A | v0 (baseline only) |
|---|---|---|
| Sharpe, 0 bp | 0.876 | −0.018 |
| Sharpe, 5 bp (net) | **0.311** | −0.400 |
| Total return, 5 bp | +3.9% | −8.4% |
| Max drawdown, 5 bp | −8.1% | −19.2% |
| Annual turnover | 114× | 99× |
| Average gross | 0.98 | 0.88 |
| Zero-weight days | 6 | 46 |
| Days | 368 | 368 |

- **Pass rule (net Sharpe at 5 bp above 0): met on the point estimate.**
- **Bootstrap CI.** Stationary block bootstrap (mean block 20 days, 5,000 resamples), 95% CI for A's net Sharpe: **[−0.98, 1.63]**. It includes zero.
- **Deflated Sharpe.** With N = 5 trials (v0, A, B, C, D) the deflated Sharpe is **0.35**, well below the usual 0.95 threshold. The luck benchmark was a Sharpe of 0.63 (annual), computed from the spread of the five selection-period net Sharpes. That spread rests on only five numbers and is inflated by D, so the figure is indicative, not exact. Test-period skew was 0.55 and kurtosis 5.61.

**How to read it**

- **A beats v0 on this window, but there is no statistical evidence of a net edge.** About 1.5 years of data cannot separate a Sharpe of 0.31 from zero, and the deflated Sharpe says the result is about what picking the best of five would produce by chance.
- **A's Sharpe moved from −0.05 on the selection period to +0.31 on the test.** A shift of that size is within what sampling noise alone produces, so it should not be read as robustness.
- **Costs remove most of the gross edge.** The Sharpe falls from 0.88 at 0 bp to 0.31 at 5 bp, at about 114× annual turnover. Reducing turnover is the obvious next step; a larger variant search is not.
- **The test is not fully blind for v0.** v0's yearly Sharpes for 2025 and 2026 were seen before pre-registration. A was chosen before any test-period number for A was computed, and the test was run once.
- **Not done:** the walk-forward folds from the pre-registration, and the selection-aware null rerun.

### E. Next

- Variants A–D as pre-registered above (done, see the variant log; A selected on 2021–2024)
- Deflated Sharpe and block-bootstrap confidence interval for A (done, see the out-of-sample test above)
- Hold-out evaluation of A on 2025-01-01 to 2026-06-23, run once (done); regime split of the final variant (done for v0 only)
- Validation: beat a simple 5-day reversal, cost break-even, walk-forward (not done), selection-aware null rerun (not done)
- Reduce turnover (about 114× per year is the main drag)

### Limitations specific to this strategy

- Survivorship bias matters more: PCA on today's survivors finds cleaner factors.
- Turnover is the main cost risk (about 116× per year in v0); short borrow not modelled.
- Daily bars and flat costs only; fills at the open assume the whole order trades at that price.
- If a ticker is dropped from a window by `extract_factors` (for example zero variance), a held position in it would silently be lost for that day. Not yet checked or handled.
- GOOG and GOOGL are near-duplicate residuals; one should be dropped.
- Residual cross-correlation check (`research/diagnostics.py`) not yet run.
- The traded sample starts at the end of 2020, so the March 2020 crash is not in the strategy's results, and the regime buckets are small (about three years each).
- Any parameter choice made after seeing v0 is in-sample selection on the same 2020–2026 data, so the null baseline has to repeat the same selection.

---

## Known limitations

Listed because they bound what the numbers above are worth.

1. **Survivorship bias — the most serious.** The universe is *current* Nasdaq-100 membership pulled back to 2020. Companies removed from the index between 2020 and 2026 are absent from the source export entirely. Every result is therefore computed on names successful enough to still be in the index in 2026, which inflates returns for both the strategy and the benchmark. Fixing it requires point-in-time index membership, which the current data source does not provide.
2. **In-sample only.** Parameters (20/50 windows, 60-day volatility lookback, z-threshold 1.5) were chosen by judgement rather than search, so there is no explicit overfitting — but there is also no out-of-sample evidence. A walk-forward harness is the next build.
3. **Flat transaction costs.** `cost_bps` is independent of order size. Real impact grows roughly with the square root of order size relative to average daily volume. Fine at this position scale; wrong for anything larger.
4. **Not a portfolio.** Each ticker runs independently on full capital, so the 87 results cannot be aggregated into a portfolio return, and there is no diversification, no risk budget and no correlation handling.
5. **The volume filter is destructive.** Bars with |z| > 3 on volume are nulled and forward-filled. A market panic day is by definition a >3σ volume day, so March 2020 volume is replaced by a stale value from a calm day — and `quality.py` computes its volume features from that. 187 volume values remain missing where the nulled run outlasted the 3-day fill limit. Extreme volume is information, not an error; catching the real defect (`volume <= 0`) would be better.
6. **`NBIS US Equity` is not a real price series.** It has a full 1,691-row history from 2020 with zero nulls, but 734 of those rows (43.4%) have a zero return. The company did not trade under that ticker for most of the period; the earlier rows are carried-forward placeholders in the vendor export. `drop_non_universal` misses it precisely because there are no nulls to count. It accounts for about one in nine of the 6,585 flat closes in the universe — a real contributor, but most of the residual 4.48% is spread across the other 86 tickers. The stat arb factor layer works around it by dropping zero-variance tickers per window, but the series itself is still wrong.
7. **`GOOG` and `GOOGL` are both in the universe.** They are two share classes of one company and move almost identically, so Alphabet is counted twice in every median above. For the stat arb strategy it matters more: the pair is close to perfectly correlated, which gives PCA a near-duplicate column and means one company carries double weight in the factors.
8. **Zero-return days are still in the Strategy 1 panel.** `wide.py` removes the 65 all-zero days (market holidays plus the 24 June 2026 placeholder), but `datalayer.py` does not, so the MA backtest runs on 1,691 days of which 65 have no price change. Padding a return series with zeros understates Sharpe slightly; the fix is to drop all-zero dates in `datalayer.py` so both strategies share one calendar.
9. **The anomaly model sees the full history.** Fitting on all data to judge whether a given day is unusual is look-ahead. Defensible for a one-off cleaning pass, not for anything used in a live signal.

---

## Roadmap

- [x] Data pipeline with validation
- [x] MA crossover signal layer with volatility overlay
- [x] Backtest loop with explicit execution timing
- [x] Transaction-cost model and sensitivity sweep
- [x] Performance metrics — Sharpe, max drawdown, VaR, hit rate, turnover
- [x] Isolation Forest anomaly detection on price and volume
- [x] Wide-format loader with parquet cache
- [x] PCA residual stat arb — rolling factor extraction, K by Marchenko–Pastur vs 55% variance
- [x] PCA residual stat arb — residuals and OU fit with ADF filter
- [x] PCA residual stat arb — positions with memory, and factor-neutral sizing (QP)
- [x] PCA residual stat arb — daily loop and portfolio backtest (v0 result recorded)
- [x] PCA residual stat arb — validation against a shuffled-returns null baseline (N = 100, p = 0.22)
- [x] PCA residual stat arb — v0 regime split and block-bootstrap confidence interval
- [x] PCA residual stat arb — variants with a logged count (K from Marchenko–Pastur, fixed per-name sizing, close band, 126-day window; A selected on 2021–2024)
- [x] PCA residual stat arb — out-of-sample test of A (run once), bootstrap CI and deflated Sharpe
- [ ] Walk-forward out-of-sample harness and parameter sensitivity grid
- [ ] Portfolio allocation layer — single capital pool, position sizing, mean-variance optimiser
- [ ] Risk attribution — marginal contribution to portfolio volatility
- [ ] Event-driven refactor (`Portfolio` / `ExecutionHandler` over an event queue)
- [ ] Size-dependent cost model and implementation-shortfall TCA
- [ ] Point-in-time index membership to remove survivorship bias

---

## Running it

```bash
pip install -r requirements.txt

python data/datalayer.py      # builds cleaned_data.csv from the Excel export
python data/quality.py        # flags anomalous bars
python main.py                # runs the MA backtest, prints results and the cost sweep

python data/wide.py           # builds and caches the wide price/return frames
python -m research.factors    # rolling PCA; prints K by each rule across 1,374 windows

python scratch_loop.py        # Strategy 2: weights for every date → results/variants/weights_v0.parquet
python run_backtest_stat_arb.py  # Strategy 2: backtest at 0 and 5 bp, prints Sharpe, drawdown, turnover, cost

python -m research.null_baseline  # Strategy 2: shuffled-returns Monte Carlo, appends to results/null/null_results.csv (about 1 minute per run; restarts skip finished seeds)
python analyse_null.py            # prints N, mean, std, p-value; draws the histogram

python -m research.run_variant A      # Strategy 2: generate weights for one variant (v0, A, B, C or D) → results/variants/weights_A.parquet; skips if the file exists
python -m research.evaluate_variants  # Strategy 2: backtest every saved variant, report 2021–2024 only → results/variants/selection_summary.csv

python -m research.test_once          # Strategy 2: out-of-sample test of the chosen variant, run once → results/variants/test_result.csv (refuses to run twice)
python -m research.bootstrap_test     # Strategy 2: block-bootstrap 95% CI on the test-period Sharpe
python -m research.deflated_sharpe    # Strategy 2: deflated Sharpe for the chosen variant (N = 5)

python -m research.regime_analysis  # Strategy 2: Sharpe by volatility regime, year and pre/post-2022
python -m research.bootstrap_ci     # Strategy 2: block-bootstrap 95% CI on the Sharpe (needs `pip install arch`)

python -m pytest tests/       # P&L, PCA and sizing checks
```

`research.factors` and `research.null_baseline` must be run as modules (`-m`) from the repository root so that `from data.wide import ...` resolves. Likewise use `python -m pytest` rather than plain `pytest`, which cannot find the `engine` package. The parquet cache needs `pyarrow`; on Windows use `py -m` in place of `python -m`.

---

## Notes

Built as a self-directed project to develop practical quantitative research skills: data engineering, signal construction, backtest methodology, and execution-cost analysis.

by Gianice Lim Kai Qing