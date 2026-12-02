# Two-Phase Portfolio Optimization

This project builds a portfolio in two steps:

1. **Phase 1** decides how much to put in each asset class.
2. **Phase 2** decides which S&P 500 stocks to buy with the large-cap stock share chosen in Phase 1.

Both phases use the same linear model: maximize expected return while keeping risk below a limit the investor chooses.

---

## 1. The datasets

All data comes from FactSet. It covers monthly closing prices on the last trading day of each month, from October 2016 to October 2026. That gives **120 monthly returns**, from November 2016 to October 2026. A return is the percentage change in price from one month-end to the next, stored as a decimal (0.034 = +3.4%).

| File | What it contains |
|---|---|
| `asset_returns.csv` | Monthly returns for the 7 asset classes (120 rows × 7 columns). |
| `correlation.csv` | How closely each pair of asset classes moves together (7 × 7). Used to report portfolio volatility. |
| `stock_returns.csv` | Monthly returns for 466 S&P 500 stocks (120 rows × 466 columns). |

**The 7 asset classes and the fund or index that stands for each:**

| Asset class | Represented by |
|---|---|
| Large-cap stocks | S&P 500 index (SP50) |
| Small-cap stocks | iShares Russell 2000 ETF (IWM) |
| Corporate bonds | iShares Investment Grade Corporate Bond ETF (LQD) |
| US Treasuries | iShares 7–10 Year Treasury Bond ETF (IEF) |
| Real estate | Vanguard Real Estate ETF (VNQ) |
| Gold | SPDR Gold Shares (GLD) |
| Cash | SPDR 1–3 Month T-Bill ETF (BIL) |

**How the stock list was built:** we started from today's S&P 500 members and removed 37 tickers. Most were missing some of the 10 years (they listed or were spun off after 2016). The rest were duplicate share classes of the same company; only GOOG and NWS are kept.

**Things to keep in mind:**
- **Price returns only.** Returns leave out dividends and interest. Bond, cash and real-estate returns are therefore understated: LQD, IEF and BIL show roughly zero or negative returns over the 10 years.
- **Survivorship bias.** The stocks are companies that are in the S&P 500 today and existed for all 10 years. Companies that failed or dropped out of the index aren't included.
- **Historical averages.** Expected returns are past averages, which are only rough guides to the future.

---

## 2. Phase 1: asset-class allocation (`phase1.py`)

**Question it answers:** what share of the portfolio should go into each of the 7 asset classes?

**What the user enters:** the program asks for each value, starting from a preset (Conservative, Balanced or Aggressive) or from custom values.
- Portfolio value
- Minimum in stocks (large cap + small cap)
- Maximum in cash
- Maximum in any single asset class
- Minimum in bonds (corporate + Treasuries)
- Optional minimum and maximum for each asset class
- Risk limit: the largest acceptable MAD

The program checks the limits before solving. If they contradict each other, it explains why and asks again.

**How it decides:** it chooses the weights with the **highest expected return** (each asset's average monthly return × 12), subject to every limit above. Risk is measured by **MAD (mean absolute deviation)**: the average size of the portfolio's monthly swing away from its normal return. MAD keeps the model linear, and because it's calculated from the actual monthly returns, it still credits diversification: assets that move in opposite directions cancel out in the same month. Before asking for the risk limit, the program shows the range that works with your other limits, from lowest-risk to highest-return.

**What it produces:**
- **An allocation table:** weight, dollar amount, expected return and volatility for each asset class. Plus the portfolio's expected return, volatility (calculated with the correlation matrix), MAD and Sharpe ratio (using cash as the risk-free rate), and which limits are binding.
- **A sensitivity check:** how much the weights change if each asset's expected return is 2 points higher or lower.
- **An efficient-frontier chart:** the best return available at each risk level, with the chosen portfolio marked.
- **Saved files:** `phase1_weights_<scenario>.csv` and `phase1_frontier_<scenario>.png`.
- **For multiple scenarios:** a comparison table and a bar chart of the weights, `phase1_weights.png`.

---

## 3. Phase 2: stock selection (`phase2.py`)

**Question it answers:** which S&P 500 stocks should fill the large-cap share chosen in Phase 1?

**How it connects to Phase 1:** it reads the large-cap weight and portfolio value from a Phase 1 results file, so a 56.9% large-cap weight on $1,000,000 becomes $569,194 to invest in stocks. The small-cap share stays in IWM.

**What the user enters:**
- Number of stocks to hold (K), and whether that means exactly K or at most K
- Maximum and minimum weight per stock
- Shrinkage (optional): pulls each stock's expected return toward the average stock's to make the forecast more realistic. It doesn't change which stocks are chosen.
- Risk limit: MAD as a multiple of the S&P 500's MAD (1.0 = the same risk as the index). The program shows the lowest-risk and highest-return options first.

**How it decides:** it uses the same model as Phase 1, applied to the 466 stocks: maximize expected return with MAD below the limit. Each stock gets a yes/no choice variable, so the portfolio holds exactly (or at most) K stocks.

**Training and testing:** the stocks are chosen using only **2016–2023** (86 months). Their performance is then measured on **2024–2026** (34 months), which the model never saw. That shows whether the choices worked or only looked good on past data.

**What it produces:**
- **A holdings table:** each stock's weight, share of the total portfolio, dollar amount, expected return and volatility.
- **A training-vs-test comparison** of the portfolio against the S&P 500 and an equal-weighted basket of all 466 stocks: annual return, volatility, MAD and Sharpe ratio.
- **An expected-vs-realized check:** what the model expected compared with what the stocks delivered in the test years.
- **Binding constraints,** for example how many stocks sit at their maximum or minimum weight.
- **A growth chart** of $1 in the portfolio vs the S&P 500, with the training/test boundary marked.
- **Optionally, a comparison of K = 10, 20, 30 and 50:** expected vs realized return and test volatility for each.
- **Saved files:** `phase2_holdings.csv`, `phase2_growth.png`, `phase2_k_sweep.csv` and `phase2_k_sweep.png`.

**Example result** (K = 30, at most 10% per stock, risk equal to the S&P 500's): in the test years the portfolio returned 28.7% a year against 17.8% for the S&P 500. Its volatility was also higher, 19.7% against 11.7%, so return per unit of risk was about the same as the index's. The model also expected more return than the stocks delivered. Both points are worth discussing in the report.

---

## 4. The final program: `optimize.py`
 
**What it is:** a single program that runs Phase 1 and Phase 2 back to back and prints the finished portfolio. It imports `phase1.py` and `phase2.py` (so we keep those two files and the three CSV files in the same folder), but don't need to run `phase1.py` or `phase2.py` first.
 
**How it runs:**
1. **Phase 1 questions:** the same as `phase1.py`. Pick a preset or custom values, then enter the portfolio value, the stock, bond and cash limits, any per-asset limits, and the risk limit (MAD). The program checks that the limits can all be met and shows the risk range before asking for the MAD limit.
2. **Phase 1 is solved,** giving the weight of each asset class.
3. **Phase 2 questions,** for the dollars Phase 1 put into large-cap stocks: the number of stocks (K), the maximum and minimum weight per stock, shrinkage, and the risk limit as a multiple of the S&P 500's MAD.
4. **Phase 2 is solved,** giving the stocks and their weights within the large-cap share. If Phase 1 puts nothing in large-cap stocks, this step is skipped.
5. **The final table is printed.**
**What the output looks like:** one table listing every asset class with its dollar amount and percentage of the total. The large-cap row is followed by the selected stocks, indented. A summary line shows the portfolio's expected return, volatility and Sharpe ratio at the asset-class level.
 
```
Portfolio Value: $1,000,000
Expected return 12.4%  |  Volatility 11.1%  |  Sharpe 1.11   (asset-class level, annual)
Asset                                             Amount ($)    % of total
Large-cap stocks                                    $569,194         56.9%
    DELL   Dell Technologies, Inc. Class C           $56,919         5.69%
    CBOE   Cboe Global Markets Inc                   $56,919         5.69%
    ...    (one line per selected stock)
Small-cap stocks (IWM)                                    $0          0.0%
Corporate bonds (LQD)                                     $0          0.0%
US Treasuries (IEF)                                       $0          0.0%
Real estate (VNQ)                                         $0          0.0%
Gold (GLD)                                          $371,102         37.1%
Cash (BIL)                                           $59,704          6.0%
Total                                             $1,000,000        100.0%
```
 
(Example with the Balanced preset and the default Phase 2 settings.)
 
**How to read it:**
- Every percentage is a share of the **whole portfolio**. The stock percentages add up to the large-cap total.
- Asset classes at 0% are still listed, so it's clear what the optimizer left out.
- Company names come from `Asset_Returns_Workbook_v3.xlsx` if it's in the folder. Without it, only tickers are shown.
**How it differs from running the phases separately:**
- **Stocks are chosen using all 10 years (120 months),** because this is the portfolio to hold now. `phase2.py` instead chooses stocks on 2016–2023 and tests them on 2024–2026, which checks whether the method works.
- **No files or charts are written.** Everything appears on screen. When called from other Python code, `optimize()` also returns the table (asset, ticker, dollar amount, percentage).
---

## Requirements

Python 3 with `numpy`, `pandas`, `matplotlib` and `pulp` (version 2.x, which includes the CBC solver). Run the programs from the folder that contains the CSV files: `phase1.py` first, then `phase2.py`.
