"""
Two-phase portfolio optimizer: runs Phase 1 and Phase 2 together and prints one final table.

Phase 1 (phase1.py): choose the weight of each of the 7 asset classes.
Phase 2 (phase2.py): fill the large-cap weight with K S&P 500 stocks.

Both phases maximize expected return with risk (MAD) below a limit the user chooses.
Nothing is written to disk: the final table is printed and returned as a DataFrame.

Needs phase1.py and phase2.py in the same folder as the CSV files.
"""
import os
import sys

sys.dont_write_bytecode = True      # importing phase1/phase2 should not create any files

import numpy as np
import pandas as pd

import phase1
import phase2

LARGE_CAP = "LargeCap_SP50"

CLASS_LABELS = {
    "LargeCap_SP50": "Large-cap stocks",
    "SmallCap_IWM": "Small-cap stocks (IWM)",
    "CorpBonds_LQD": "Corporate bonds (LQD)",
    "Treasuries_IEF": "US Treasuries (IEF)",
    "RealEstate_VNQ": "Real estate (VNQ)",
    "Gold_GLD": "Gold (GLD)",
    "Cash_BIL": "Cash (BIL)",
}


############################################################
# Phase 1: asset-class weights
############################################################

def run_phase1(data_dir="."):
    assets, corr, mu, sigma, Sigma = phase1.load_data(data_dir)

    print("PHASE 1 - ASSET-CLASS ALLOCATION")
    _, p, _ = phase1.prompt_investor(assets, mu, Sigma, ask_name=False)

    weights = phase1.solve_allocation(
        assets, mu,
        min_equity=p["min_equity"],
        max_cash=p["max_cash"],
        max_single_asset=p["max_single_asset"],
        min_bonds=p["min_bonds"],
        max_mad=p["max_mad"],
        asset_bounds=p.get("asset_bounds"),
    )
    if weights is None:
        raise ValueError("Phase 1 found no portfolio that meets these limits.")

    stats = phase1.compute_stats(weights, assets, mu, Sigma)
    return pd.Series(weights, index=assets.columns), p["portfolio_value"], stats


############################################################
# Phase 2: stocks inside the large-cap weight
############################################################

def run_phase2(large_cap_dollars, data_dir="."):
    """
    Chooses the stocks using all 120 months, because this builds the portfolio to hold now.
    (phase2.py is where the stocks are chosen on 2016-2023 and tested on 2024-2026.)
    """
    stocks = pd.read_csv(os.path.join(data_dir, "stock_returns.csv"), index_col="Date", parse_dates=True)
    assets = pd.read_csv(os.path.join(data_dir, "asset_returns.csv"), index_col="Date", parse_dates=True)
    bench = assets[LARGE_CAP]
    all_months = np.ones(len(stocks), dtype=bool)

    print(f"\nPHASE 2 - STOCK SELECTION for ${large_cap_dollars:,.0f} of large-cap stocks")
    s = phase2.prompt_settings(stocks.shape[1])
    mu = phase2.expected_returns(stocks, all_months, s["shrink"])

    while True:
        max_mad = phase2.prompt_mad_cap(stocks, bench, all_months, mu, s)
        print(f"  Solving for {s['K']} stocks...")
        result = phase2.solve_stocks(stocks, all_months, mu, s["K"], s["w_max"], s["w_min"],
                                     s["exact_K"], max_mad=max_mad, time_limit=s["time_limit"])
        if result is not None:
            break
        print("  No portfolio found under that cap; please choose a higher MAD multiple.")

    holdings, info = result
    if not info["proven_optimal"]:
        print("  Note: best portfolio found within the time limit (not proven optimal).")
    return holdings


############################################################
# Final table
############################################################

def build_table(class_weights, holdings, portfolio_value, names):
    """One row per asset class; the large-cap row is followed by its stocks (indented)."""
    rows = []
    for col, wt in class_weights.items():
        rows.append({
            "Asset": CLASS_LABELS.get(col, col),
            "Ticker": "",
            "Amount_USD": wt * portfolio_value,
            "Percent": wt * 100,
            "Level": "class",
        })
        if col == LARGE_CAP and holdings is not None:
            for ticker, sw in holdings.items():
                rows.append({
                    "Asset": names.get(ticker, ""),
                    "Ticker": ticker,
                    "Amount_USD": sw * wt * portfolio_value,
                    "Percent": sw * wt * 100,
                    "Level": "stock",
                })
    return pd.DataFrame(rows)


def print_table(table, portfolio_value, stats):
    width = 74
    print()
    print("=" * width)
    print(f"Portfolio Value: ${portfolio_value:,.0f}")
    print(f"Expected return {stats['exp_ret'] * 100:.1f}%  |  Volatility {stats['vol'] * 100:.1f}%  |  "
          f"Sharpe {stats['sharpe']:.2f}   (asset-class level, annual)")
    print("=" * width)
    print(f"{'Asset':<44}{'Amount ($)':>16}{'% of total':>14}")
    print("-" * width)
    for _, r in table.iterrows():
        amount = "$" + format(r["Amount_USD"], ",.0f")
        if r["Level"] == "class":
            print(f"{r['Asset']:<44}{amount:>16}{r['Percent']:13.1f}%")
        else:
            label = f"    {r['Ticker']:<7}{str(r['Asset'])[:31]}"
            print(f"{label:<44}{amount:>16}{r['Percent']:13.2f}%")
    print("-" * width)
    total = table.loc[table["Level"] == "class", "Amount_USD"].sum()
    print(f"{'Total':<44}{'$' + format(total, ',.0f'):>16}{100:13.1f}%")
    print("=" * width)


############################################################
# Main
############################################################

def optimize(data_dir="."):
    class_weights, portfolio_value, stats = run_phase1(data_dir)

    large_cap_dollars = class_weights[LARGE_CAP] * portfolio_value
    holdings = None
    if large_cap_dollars > 0.5:
        holdings = run_phase2(large_cap_dollars, data_dir)
    else:
        print("\nPhase 1 put nothing in large-cap stocks, so Phase 2 is skipped.")

    names = phase2.load_company_names(data_dir)
    table = build_table(class_weights, holdings, portfolio_value, names)
    print_table(table, portfolio_value, stats)
    return table[["Asset", "Ticker", "Amount_USD", "Percent"]]


if __name__ == "__main__":
    optimize()