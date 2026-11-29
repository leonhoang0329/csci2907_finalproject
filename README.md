# Two-Phase Portfolio Optimization: Data Guide

This folder holds the data for a two-phase linear optimization:

1. **Phase 1, asset allocation:** choose weights for 7 asset classes under constraints the investor sets.
2. **Phase 2, stock selection by index tracking:** fill the large-cap equity allocation with a small set of S&P 500 stocks that track the S&P 500 index as closely as possible.

| File | Phase | Shape | What it contains |
|---|---|---|---|
| `asset_returns.csv` | 1 (and the Phase 2 benchmark) | 120 rows × 7 assets | Monthly returns of the 7 asset classes |
| `correlation.csv` | 1 | 7 × 7 | Correlation matrix of the 7 asset classes |
| `stock_returns.csv` | 2 | 120 rows × 466 stocks | Monthly returns of the S&P 500 stocks |

All three files come from `Asset_Returns_Workbook_v3.xlsx`, and every value was checked against the workbook's formulas.

---

## 1. The data, common to all files

- **Source:** FactSet, field `FG_PRICE` (closing price), sampled on the last NYSE trading day of each month.
- **Period:** prices run from 2016-10-31 to 2026-10-30, which gives **120 monthly returns** from 2016-11-30 to 2026-10-30.
- **Return definition:** a simple monthly *price* return, `r_t = P_t / P_(t-1) - 1`.
- **Units:** decimals, so `0.0342` means +3.42% for that month. The returns are monthly, not annualized.
- **`Date` column:** the month-end on which the return period *ends*. The row dated `2016-11-30` is the return from 2016-10-31 to 2016-11-30.
- **No missing values.** Stocks without all 121 monthly prices were removed (see the workbook's `Removed` tab). Only one share class per company is kept (GOOG, NWS).

### ⚠️ Price returns exclude dividends and interest
`FG_PRICE` ignores distributions. That hardly matters for gold, and only a little for stocks (about 1.5–2% a year). But bond and cash ETFs pay out nearly all of their return as income, so their price returns are close to zero or negative:

| Asset | Annualized arithmetic mean | Annualized geometric mean | Annualized volatility |
|---|---|---|---|
| LargeCap_SP50 | 13.95% | 13.56% | 15.33% |
| SmallCap_IWM | 10.80% | 8.95% | 20.95% |
| CorpBonds_LQD | −1.14% | −1.48% | 8.31% |
| Treasuries_IEF | −1.60% | −1.80% | 6.66% |
| RealEstate_VNQ | 3.01% | 1.40% | 17.88% |
| Gold_GLD | 11.96% | 11.30% | 15.63% |
| Cash_BIL | 0.02% | 0.02% | 0.36% |

An optimizer that maximizes return will give bonds and cash **zero weight** unless a constraint forces them in. Either re-pull the ETFs with FactSet's total-return price, or state this limitation in the report. Phase 2 is not affected: the stocks and the benchmark (the S&P 500 *price* index) are measured the same way.

---

## 2. File details

### `asset_returns.csv`

```
Date,LargeCap_SP50,SmallCap_IWM,CorpBonds_LQD,Treasuries_IEF,RealEstate_VNQ,Gold_GLD,Cash_BIL
2016-11-30,0.0341744468,0.1106329114,-0.0342205323,...
```

| Column | Asset class | Proxy |
|---|---|---|
| `LargeCap_SP50` | Large-cap US equity | S&P 500 price index (FactSet `SP50`) |
| `SmallCap_IWM` | Small-cap US equity | iShares Russell 2000 ETF |
| `CorpBonds_LQD` | Corporate bonds | iShares iBoxx $ Investment Grade Corporate Bond ETF |
| `Treasuries_IEF` | US Treasuries | iShares 7–10 Year Treasury Bond ETF |
| `RealEstate_VNQ` | Real estate | Vanguard Real Estate ETF (REITs) |
| `Gold_GLD` | Gold | SPDR Gold Shares |
| `Cash_BIL` | Cash & equivalents | SPDR Bloomberg 1–3 Month T-Bill ETF |

**How the code uses it**
- **Expected returns (μ):** the column means. Annualize with `mu = returns.mean() * 12`. For a more conservative figure, use the geometric mean `(1 + r).prod() ** (12/120) - 1`. Say in the report which one you used.
- **Volatilities (σ):** `sigma = returns.std() * sqrt(12)`. Combined with `correlation.csv`, these give the covariance matrix.
- **Scenarios:** the 120 rows are 120 historical scenarios. Linear risk measures (MAD, CVaR) use them directly.
- **Phase 2 benchmark:** `LargeCap_SP50` is the target series that the stock portfolio tracks.

### `correlation.csv`

```
Asset,LargeCap_SP50,SmallCap_IWM,...,Cash_BIL
LargeCap_SP50,1.0000000000,0.8589916085,...
```

The 7 × 7 Pearson correlation matrix of the monthly returns over all 120 months. Rows and columns follow the same order as `asset_returns.csv`.

**How the code uses it**
- **Covariance matrix:** `Sigma = D @ C @ D`, where `D = diag(sigma)` holds the annualized volatilities from `asset_returns.csv`. This equals `returns.cov() * 12`.
- **Portfolio risk:** for weights `w`, volatility = `sqrt(w @ Sigma @ w)`. This is **quadratic** in `w`, so in a *linear* program it can't be the objective or a constraint. Use it in one of two ways:
  1. **Report it:** solve the LP, then compute and report the portfolio's volatility (recommended), or
  2. **Use a linear stand-in during optimization:** limit MAD or CVaR built from the scenario rows (Section 3), then report volatility from `Sigma` afterwards.
- **"Risky portfolio":** the non-cash part of the allocation (every class except `Cash_BIL`). Its volatility is `sqrt(w_r @ Sigma_r @ w_r)`, using the 6 × 6 block without cash and the risky weights rescaled to sum to 1.
- Use the matrix for analysis too, for example "gold's low correlation with stocks (0.14) is why it earns weight."

### `stock_returns.csv`

```
Date,MMM,AOS,ABT,ABBV,ACN,...
2016-11-30,0.0389594311,0.0765995130,...
```

- 466 columns, one per S&P 500 ticker, in the order of the original FactSet screen (alphabetical by company name).
- The same `Date` index as `asset_returns.csv`, so join the two on `Date` to line each stock up with the benchmark.
- 37 tickers were removed: 34 for incomplete history (including FOX), GOOGL and NWSA as duplicate share classes, and FOXA, which was both.

### Loading the files

```python
import numpy as np
import pandas as pd

assets = pd.read_csv("asset_returns.csv", index_col="Date", parse_dates=True)
corr   = pd.read_csv("correlation.csv", index_col="Asset")
stocks = pd.read_csv("stock_returns.csv", index_col="Date", parse_dates=True)

assert list(corr.index) == list(assets.columns)      # same asset order
assert assets.index.equals(stocks.index)             # same 120 months

mu    = assets.mean() * 12                           # annualized expected returns
sigma = assets.std() * np.sqrt(12)                   # annualized volatilities
Sigma = np.diag(sigma) @ corr.values @ np.diag(sigma)  # annualized covariance

bench = assets["LargeCap_SP50"]                      # Phase 2 benchmark
```

---

## 3. Phase 1: asset-class allocation

**Goal:** choose weights `w_i` for the 7 classes that give the highest expected return within the investor's constraints and risk tolerance.

### Investor inputs (keep them in one config block)

```python
investor = {
    "portfolio_value": 1_000_000,
    "min_equity": 0.50,            # LargeCap + SmallCap >= 50%
    "max_cash": 0.20,              # Cash <= 20%
    "max_single_asset": 0.60,      # cap on any one class (optional)
    "min_bonds": 0.00,             # CorpBonds + Treasuries >= x (optional)
    "max_mad": 0.025,              # monthly mean absolute deviation cap (risk tolerance)
}
```

### Linear formulation (mean–MAD model)

Decision variables: `w_i ≥ 0` for each asset `i`, and `d_t ≥ 0` for each month `t` (T = 120).

```
maximize    Σ_i  mu_i * w_i                                   (annualized expected return)

subject to  Σ_i  w_i = 1                                      (fully invested)
            w_LargeCap + w_SmallCap        ≥ min_equity
            w_Cash                         ≤ max_cash
            w_i                            ≤ max_single_asset
            d_t ≥   Σ_i w_i (r_ti − m_i)      for every t        (m_i = monthly mean of asset i)
            d_t ≥ − Σ_i w_i (r_ti − m_i)      for every t
            (1/T) Σ_t d_t                  ≤ max_mad              (risk limit, linear)
            w_i ≥ 0                                           (no short selling)
```

Every expression is linear, so `scipy.optimize.linprog` or PuLP solves it in milliseconds. Without the MAD constraint, the LP puts as much as the caps allow into the highest-return asset. The risk limit is what produces a diversified mix.

**Efficient frontier (recommended):** solve the LP repeatedly for a range of `max_mad` values, from the smallest feasible upward, and record each solution's return and volatility. That traces the trade-off curve and shows where the investor's choice sits on it.

**Sensitivity check (recommended):** shift each `mu_i` by ±1–2% and re-solve. Weights that swing widely are a sign that the result depends heavily on noisy return estimates. Discuss this in the report.

### Phase 1 output

Print a table the reader can understand without the code, and save it to `phase1_weights.csv`:

```
PHASE 1 — ASSET ALLOCATION        Portfolio value: $1,000,000
Investor constraints: equity >= 50%, cash <= 20%, MAD <= 2.50%/month

Asset class          Proxy   Weight    Amount ($)   Exp. return   Volatility
------------------------------------------------------------------------------
Large-cap equity     SP50     xx.x%    $xxx,xxx        xx.x%         xx.x%
Small-cap equity     IWM      xx.x%    $xxx,xxx        xx.x%         xx.x%
...
------------------------------------------------------------------------------
Portfolio                    100.0%  $1,000,000
  Expected return (annual):  xx.x%
  Volatility (annual):       xx.x%    <- sqrt(w' Σ w), from correlation.csv
  Risky-portfolio volatility: xx.x%   <- excluding cash
  MAD (monthly):             x.xx%
  Sharpe ratio:              x.xx     <- (return − Cash_BIL mean) / volatility
Binding constraints: equity >= 50%, MAD limit
```

Add a chart of the efficient frontier with the chosen portfolio highlighted, plus a pie or bar chart of the weights.

---

## 4. Phase 2: stock selection (index tracking)

**Goal:** pick **K stocks** (for example 30) and their weights so the portfolio's monthly returns stay as close as possible to the S&P 500's (`LargeCap_SP50`). This answers "which stocks?" without a DCF or any return forecast. The model only needs past co-movement.

### Inputs
- `stock_returns.csv`: `r_tj` for stock `j` in month `t`
- `asset_returns.csv`, column `LargeCap_SP50`: benchmark return `b_t`
- From Phase 1: the large-cap weight × portfolio value = **dollars to invest in stocks**. The small-cap allocation stays in IWM.
- No risk-free rate is needed: it would cancel out of the tracking difference.

### Train/test split (important)
- **Training (fit the model):** 2016-11-30 to 2023-12-29, 86 months
- **Testing (out-of-sample check):** 2024-01-31 to 2026-10-30, 34 months

Choose the stocks using only the training months, then measure how well they track in the test months. That shows whether the portfolio really tracks the index or just fits the past.

### Mixed-integer linear formulation

Decision variables: weight `w_j ≥ 0`, selection flag `z_j ∈ {0,1}` for each stock, and `u_t, v_t ≥ 0` for each training month.

```
minimize    (1/T) Σ_t (u_t + v_t)                         (mean absolute tracking difference)

subject to  u_t − v_t = Σ_j w_j r_tj − b_t     for every t   (portfolio minus benchmark, split into + and − parts)
            Σ_j w_j = 1                                    (weights within the stock sleeve)
            w_j ≤ w_max * z_j                              (only selected stocks get weight; e.g. w_max = 0.10)
            w_j ≥ w_min * z_j                              (no tiny positions; e.g. w_min = 0.005)
            Σ_j z_j = K                                    (exactly K stocks; or ≤ K)
            z_j ∈ {0,1},  w_j ≥ 0
```

**Solver notes:** PuLP with its default solver (CBC) works. 466 yes/no variables can take a while, so set a time limit (for example `PULP_CBC_CMD(timeLimit=300)`) and accept a near-optimal answer, or pre-screen to the 100–150 stocks most correlated with the index first. Optional extras:
- **Sector bounds:** each sector's weight within ±x points of the S&P 500's. This needs a GICS sector per stock from FactSet.
- **Beta close to 1:** `Σ_j w_j * beta_j` between 0.95 and 1.05. Betas are on the workbook's `Summary` tab.

**Try several K values** (10, 20, 30, 50) and show how tracking error falls as K grows. That shows the cost of holding fewer stocks.

### Phase 2 output

Print the holdings and the tracking statistics, and save the holdings to `phase2_holdings.csv`:

```
PHASE 2 — S&P 500 TRACKING PORTFOLIO (K = 30)
Stock sleeve: xx.x% of portfolio = $xxx,xxx

Rank  Ticker  Company                 Weight in sleeve   % of total portfolio   Amount ($)
-----------------------------------------------------------------------------------------
  1   AAPL    Apple Inc.                    x.x%                 x.x%            $xx,xxx
  2   MSFT    Microsoft Corporation         x.x%                 x.x%            $xx,xxx
...
-----------------------------------------------------------------------------------------
                              Training (2016–2023)   Test (2024–2026)
Tracking error (annual):            x.xx%                 x.xx%      <- std(port − bench) * sqrt(12)
Mean abs. difference (monthly):     x.xx%                 x.xx%
Correlation with S&P 500:           0.99x                 0.99x
Annualized return, portfolio:       xx.x%                 xx.x%
Annualized return, S&P 500:         xx.x%                 xx.x%
```

Add a chart of cumulative growth of $1 for the portfolio vs the S&P 500, with the train/test boundary marked, and a table or chart of tracking error against K.

---

## 5. Putting it together: the final summary

End with one combined table showing where every dollar goes:

```
FINAL PORTFOLIO — $1,000,000
Large-cap equity (30 stocks)   xx.x%   $xxx,xxx   -> see phase2_holdings.csv
Small-cap equity (IWM)         xx.x%   $xxx,xxx
Corporate bonds (LQD)          xx.x%   $xxx,xxx
US Treasuries (IEF)            xx.x%   $xxx,xxx
Real estate (VNQ)              xx.x%   $xxx,xxx
Gold (GLD)                     xx.x%   $xxx,xxx
Cash (BIL)                     xx.x%   $xxx,xxx
Expected return xx.x% | Volatility xx.x% | Sharpe x.xx
```

The `xx.x%` values are placeholders. The code fills them in.

## 6. Limitations to state in the report

1. **Price returns, not total returns:** bonds, cash and REITs are understated (Section 1).
2. **Historical means are noisy estimates of future returns:** 10 years of data gives a wide margin of error on each mean. The sensitivity check addresses this.
3. **Survivorship bias:** the stocks are today's S&P 500 members with 10 full years of history. Companies that dropped out of the index, and recent listings such as PLTR and UBER, aren't included.
4. **Transaction costs, taxes and rebalancing** are not modeled.
