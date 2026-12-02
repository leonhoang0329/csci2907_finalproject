import glob
import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pulp as plp


############################################################
# Configuration
############################################################

TRAIN_END = "2023-12-31"      # training: 2016-11-30 .. 2023-12-29 (86 months) -> choose the stocks
TEST_START = "2024-01-01"     # testing:  2024-01-31 .. 2026-10-30 (34 months) -> check how they did
BENCH_COL = "LargeCap_SP50"
CASH_COL = "Cash_BIL"
WORKBOOK = "Asset_Returns_Workbook_v3.xlsx"   # optional: only used for company names

DEFAULTS = {
    "K": 30,              # number of stocks to hold
    "exact_K": True,      # exactly K stocks (False = at most K)
    "w_max": 0.10,        # max weight of one stock within the stock sleeve
    "w_min": 0.005,       # min weight of a selected stock (no tiny positions)
    "shrink": 0.0,        # 0 = each stock's own average return; 0.5 = halfway to the all-stock average
                          # (rescales expected returns; the chosen stocks stay the same)
    "mad_mult": 1.00,     # MAD cap as a multiple of the S&P 500's training MAD (1.0 = same risk as the index)
    "time_limit": 120,    # seconds per solve
    "k_sweep": [10, 20, 30, 50],
}


############################################################
# Load Data and Split Train/Test
############################################################

def load_data(data_dir="."):
    stocks = pd.read_csv(os.path.join(data_dir, "stock_returns.csv"), index_col="Date", parse_dates=True)
    assets = pd.read_csv(os.path.join(data_dir, "asset_returns.csv"), index_col="Date", parse_dates=True)

    if not stocks.index.equals(assets.index):
        raise ValueError("stock_returns.csv and asset_returns.csv do not cover the same months")

    train = stocks.index <= TRAIN_END
    test = stocks.index >= TEST_START
    print(f"Training: {stocks.index[train][0].date()} to {stocks.index[train][-1].date()} "
          f"({train.sum()} months) -> choose the stocks")
    print(f"Testing:  {stocks.index[test][0].date()} to {stocks.index[test][-1].date()} "
          f"({test.sum()} months) -> check how they did")

    return stocks, assets[BENCH_COL], assets[CASH_COL], train, test


def load_company_names(data_dir="."):
    """Ticker -> company name from the workbook's Summary tab (blank names if not found)."""
    path = os.path.join(data_dir, WORKBOOK)
    if not os.path.exists(path):
        return {}
    try:
        summary = pd.read_excel(path, sheet_name="Summary", usecols=["Ticker", "Name"])
        return dict(zip(summary["Ticker"], summary["Name"]))
    except Exception:
        return {}


def expected_returns(stocks, train, shrink):
    """Annualized expected return per stock from training months, optionally shrunk toward the average stock."""
    mu = stocks[train].mean() * 12
    return (1 - shrink) * mu + shrink * mu.mean()


############################################################
# Link to Phase 1: Size of the Stock Sleeve
############################################################

def read_phase1(path):
    """Large-cap weight and portfolio value from a phase1_weights_<name>.csv file."""
    table = pd.read_csv(path)
    row = table[table["Asset"] == BENCH_COL]
    if row.empty:
        raise ValueError(f"{path} has no {BENCH_COL} row")
    return float(row["Weight"].iloc[0]), float(table["Amount_USD"].sum())


############################################################
# Mean-MAD Mixed-Integer Program (Phase 1 model + stock count)
############################################################

def solve_stocks(stocks, train, mu, K, w_max, w_min, exact_K=True,
                 max_mad=None, minimize_mad=False, time_limit=120):
    """
    maximize    sum_j mu_j w_j                       (or minimize MAD if minimize_mad)
    subject to  sum_j w_j = 1
                w_min z_j <= w_j <= w_max z_j,  z_j in {0,1}
                sum_j z_j = K   (or <= K)
                d_t >= +/- sum_j w_j (r_tj - m_j)    for every training month t
                (1/T) sum_t d_t <= max_mad
    """
    tickers = list(stocks.columns)
    R = stocks[train]
    dev = (R - R.mean()).values                      # r_tj - m_j, training months only
    T, N = dev.shape

    sense = plp.LpMinimize if minimize_mad else plp.LpMaximize
    prob = plp.LpProblem("phase2_stock_selection", sense)

    w = [plp.LpVariable(f"w_{j}", 0, w_max) for j in range(N)]
    z = [plp.LpVariable(f"z_{j}", cat=plp.LpBinary) for j in range(N)]
    d = [plp.LpVariable(f"d_{t}", 0) for t in range(T)]

    mad_expr = plp.lpSum(d) * (1.0 / T)
    if minimize_mad:
        prob.setObjective(mad_expr)
    else:
        prob.setObjective(plp.lpSum(float(mu[tickers[j]]) * w[j] for j in range(N)))

    prob.addConstraint(plp.lpSum(w) == 1, "budget")

    for j in range(N):
        prob.addConstraint(w[j] <= w_max * z[j], f"wmax_{j}")
        prob.addConstraint(w[j] >= w_min * z[j], f"wmin_{j}")

    if exact_K:
        prob.addConstraint(plp.lpSum(z) == K, "num_stocks")
    else:
        prob.addConstraint(plp.lpSum(z) <= K, "num_stocks")

    # Absolute deviation of the portfolio's monthly return from its average, for each month
    for t in range(T):
        port_dev = plp.lpSum(float(dev[t, j]) * w[j] for j in range(N))
        prob.addConstraint(d[t] >= port_dev, f"dev_pos_{t}")
        prob.addConstraint(d[t] >= -port_dev, f"dev_neg_{t}")

    if max_mad is not None and not minimize_mad:
        prob.addConstraint(mad_expr <= max_mad, "max_mad")

    start = time.time()
    prob.solve(plp.PULP_CBC_CMD(msg=False, timeLimit=time_limit))
    seconds = time.time() - start

    # sol_status: 1 = proven optimal, 2 = good solution found but not proven optimal (time limit)
    sol = getattr(prob, "sol_status", prob.status)
    if sol not in (1, 2):
        return None

    weights = np.array([w[j].varValue or 0.0 for j in range(N)])
    weights[weights < 1e-6] = 0.0
    weights = weights / weights.sum()
    holdings = pd.Series(weights, index=tickers)
    holdings = holdings[holdings > 0].sort_values(ascending=False)
    return holdings, {"proven_optimal": sol == 1, "seconds": seconds}


def mad_reference_points(stocks, bench, train, mu, s):
    """Training MADs that help the user choose a cap: lowest found, S&P 500, highest-return portfolio."""
    b = bench[train]
    bench_mad = float(np.mean(np.abs(b - b.mean())))

    low = solve_stocks(stocks, train, mu, s["K"], s["w_max"], s["w_min"], s["exact_K"],
                       minimize_mad=True, time_limit=min(30, s["time_limit"]))
    high = solve_stocks(stocks, train, mu, s["K"], s["w_max"], s["w_min"], s["exact_K"],
                        max_mad=None, time_limit=min(30, s["time_limit"]))
    low_mad = portfolio_mad(stocks, train, low[0]) if low else None
    high_mad = portfolio_mad(stocks, train, high[0]) if high else None
    return bench_mad, low_mad, high_mad


############################################################
# Portfolio Statistics
############################################################

def portfolio_returns(stocks, holdings):
    """Monthly portfolio returns, rebalanced to the chosen weights every month."""
    return pd.Series(stocks[holdings.index].values @ holdings.values, index=stocks.index)


def portfolio_mad(stocks, mask, holdings):
    r = portfolio_returns(stocks, holdings)[mask]
    return float(np.mean(np.abs(r - r.mean())))


def period_stats(r, cash):
    r = np.asarray(r)
    ann_ret = float(np.prod(1 + r) ** (12 / len(r)) - 1)
    vol = float(np.std(r, ddof=1) * np.sqrt(12))
    cash_ret = float(np.prod(1 + np.asarray(cash)) ** (12 / len(cash)) - 1)
    return {
        "ret": ann_ret,
        "vol": vol,
        "mad": float(np.mean(np.abs(r - r.mean()))),
        "sharpe": (ann_ret - cash_ret) / vol if vol > 0 else 0.0,
    }


def evaluate(stocks, bench, cash, train, test, holdings, mu):
    port = portfolio_returns(stocks, holdings)
    ew = stocks.mean(axis=1)
    out = {"port": port, "ew": ew, "expected": float((holdings * mu[holdings.index]).sum()),
           "realized_test": float(port[test].mean() * 12)}   # same measure as expected: avg monthly x 12
    for name, series in (("portfolio", port), ("sp500", bench), ("equal_weight", ew)):
        out[name] = {
            "train": period_stats(series[train], cash[train]),
            "test": period_stats(series[test], cash[test]),
        }
    return out


def binding_constraints(holdings, stats, s, max_mad, tol=1e-4):
    binding = []
    if abs(stats["portfolio"]["train"]["mad"] - max_mad) < tol:
        binding.append(f"MAD <= {max_mad * 100:.2f}%/month")
    at_cap = [t for t, wt in holdings.items() if abs(wt - s["w_max"]) < tol]
    if at_cap:
        binding.append(f"{len(at_cap)} stocks at the {s['w_max'] * 100:g}% cap")
    at_floor = [t for t, wt in holdings.items() if abs(wt - s["w_min"]) < tol]
    if at_floor and s["w_min"] > 0:
        binding.append(f"{len(at_floor)} stocks at the {s['w_min'] * 100:g}% minimum")
    if s["exact_K"]:
        binding.append(f"exactly {s['K']} stocks")
    return binding


############################################################
# Printed Output
############################################################

def print_report(holdings, ev, names, mu, stocks, train, s, max_mad, sleeve_weight, portfolio_value, info):
    sleeve_dollars = sleeve_weight * portfolio_value
    vols = stocks[train].std() * np.sqrt(12)

    print()
    print(f"PHASE 2 - STOCK SELECTION (K = {s['K']})")
    print(f"Stock sleeve: {sleeve_weight * 100:.1f}% of portfolio = ${sleeve_dollars:,.0f}")
    print(f"Constraints: max {s['w_max'] * 100:g}% per stock, min {s['w_min'] * 100:g}% if held, "
          f"MAD <= {max_mad * 100:.2f}%/month ({s['mad_mult']:g}x S&P 500)"
          + (f", returns shrunk {s['shrink'] * 100:g}% toward average" if s["shrink"] > 0 else ""))
    status = "proven optimal" if info["proven_optimal"] else "best found within the time limit (not proven optimal)"
    print(f"Solver: {status}, {info['seconds']:.0f}s")
    print()

    header = (f"{'Rank':>4}  {'Ticker':<6}  {'Company':<28} {'Weight':>7} {'% of total':>11} "
              f"{'Amount ($)':>11} {'Exp. return':>12} {'Volatility':>11}")
    print(header)
    print("-" * len(header))
    for rank, (ticker, wt) in enumerate(holdings.items(), 1):
        name = str(names.get(ticker, ""))[:28]
        amount = "$" + format(wt * sleeve_dollars, ",.0f")
        print(f"{rank:>4}  {ticker:<6}  {name:<28} {wt * 100:6.1f}% {wt * sleeve_weight * 100:10.2f}% "
              f"{amount:>11} {mu[ticker] * 100:11.1f}% {vols[ticker] * 100:10.1f}%")
    print("-" * len(header))
    print("Expected return and volatility per stock: training months, annualized.")

    p, b, e = ev["portfolio"], ev["sp500"], ev["equal_weight"]
    print()
    print(f"{'':30}{'---- Training (2016-2023) ----':>32}   {'------ Test (2024-2026) ------':>32}")
    print(f"{'':30}{'Portfolio':>11}{'S&P 500':>11}{'Eq-wt 466':>11}   {'Portfolio':>11}{'S&P 500':>11}{'Eq-wt 466':>11}")
    rows = [("Annualized return", "ret", "%"), ("Volatility (annual)", "vol", "%"),
            ("MAD (monthly)", "mad", "%"), ("Sharpe ratio", "sharpe", "x")]
    for label, key, kind in rows:
        line = f"{label:30}"
        for period in ("train", "test"):
            for series in (p, b, e):
                v = series[period][key]
                line += f"{v * 100:10.2f}%" if kind == "%" else f"{v:11.2f}"
            line += "   "
        print(line)
    print(f"\nExpected return (model, average monthly x 12): {ev['expected'] * 100:.1f}%  |  "
          f"realized in test, same measure: {ev['realized_test'] * 100:.1f}%  |  "
          f"difference: {(ev['realized_test'] - ev['expected']) * 100:+.1f} points")
    print(f"Test vs S&P 500: {(p['test']['ret'] - b['test']['ret']) * 100:+.1f} points of return, "
          f"{(p['test']['vol'] - b['test']['vol']) * 100:+.1f} points of volatility")
    print("Sharpe ratio uses BIL (cash) as the risk-free rate for each period.")


def holdings_table(holdings, names, mu, stocks, train, sleeve_weight, portfolio_value):
    vols = stocks[train].std() * np.sqrt(12)
    return pd.DataFrame({
        "Rank": range(1, len(holdings) + 1),
        "Ticker": holdings.index,
        "Company": [names.get(t, "") for t in holdings.index],
        "Weight_in_Sleeve": holdings.values,
        "Pct_of_Total_Portfolio": holdings.values * sleeve_weight,
        "Amount_USD": holdings.values * sleeve_weight * portfolio_value,
        "Expected_Return_Train": mu[holdings.index].values,
        "Volatility_Train": vols[holdings.index].values,
    })


############################################################
# Charts
############################################################

def plot_growth(ev, bench, K, out_dir="."):
    start = bench.index[0] - pd.offsets.MonthEnd(1)    # $1 invested on 2016-10-31

    def growth(r):
        g = (1 + r).cumprod()
        return pd.concat([pd.Series([1.0], index=[start]), g])

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(growth(bench).index, growth(bench).values, color="black", linewidth=2, label="S&P 500 (SP50)")
    ax.plot(growth(ev["ew"]).index, growth(ev["ew"]).values, color="gray", linewidth=1.3,
            linestyle=":", label="Equal-weight, all 466 stocks")
    ax.plot(growth(ev["port"]).index, growth(ev["port"]).values, color="crimson", linewidth=1.8,
            label=f"Selected portfolio (K = {K})")
    ax.set_yscale("log")
    boundary = pd.Timestamp(TEST_START)
    ax.axvline(boundary, color="gray", linestyle="--", linewidth=1)
    top = ax.get_ylim()[1]
    ax.text(boundary, top * 0.93, "  test period ->", va="top", fontsize=9, color="gray")
    ax.text(boundary, top * 0.93, "<- training  ", va="top", ha="right", fontsize=9, color="gray")
    ax.set_ylabel("Growth of $1 (log scale)")
    ax.set_title("Phase 2: Selected Stocks vs S&P 500")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper left")
    fig.tight_layout()
    path = os.path.join(out_dir, "phase2_growth.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_k_sweep(sweep, bench_test_ret, out_dir="."):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(sweep["K"], sweep["Expected_%"], marker="o", color="navy", label="Expected return (training)")
    ax.plot(sweep["K"], sweep["Test_avg_x12_%"], marker="o", color="crimson", label="Realized return (test)")
    ax.plot(sweep["K"], sweep["Test_vol_%"], marker="s", color="darkorange", linestyle="--", label="Volatility (test)")
    ax.axhline(bench_test_ret * 100, color="black", linewidth=1, linestyle=":", label="S&P 500 return (test)")
    ax.set_xlabel("Number of stocks (K)")
    ax.set_ylabel("Annualized (%)")
    ax.set_title("Phase 2: Expected vs Realized by Number of Stocks")
    ax.set_xticks(sweep["K"])
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(out_dir, "phase2_k_sweep.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


############################################################
# User Input Prompts
############################################################

def ask_number(question, default, low=None, high=None, integer=False):
    while True:
        shown = f"{default:,.0f}" if abs(default) >= 1000 else f"{default:g}"
        answer = input(f"  {question} [{shown}]: ").strip().replace("%", "").replace(",", "").replace("$", "")
        if answer == "":
            value = default
        else:
            try:
                value = float(answer)
            except ValueError:
                print("    Please enter a number.")
                continue
        if integer and value != int(value):
            print("    Please enter a whole number.")
            continue
        if low is not None and value < low:
            print(f"    Must be at least {low:g}.")
            continue
        if high is not None and value > high:
            print(f"    Must be at most {high:g}.")
            continue
        return int(value) if integer else value


def ask_yes_no(question, default="n"):
    while True:
        answer = input(f"  {question} (y/n) [{default}]: ").strip().lower() or default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("    Please answer y or n.")


def prompt_sleeve(data_dir="."):
    """Size of the stock sleeve, from a Phase 1 output file or typed in."""
    files = sorted(glob.glob(os.path.join(data_dir, "phase1_weights_*.csv")), key=os.path.getmtime)
    if files:
        latest = files[-1]
        print(f"Phase 1 results found: {', '.join(os.path.basename(f) for f in files)}")
        answer = input(f"  Phase 1 file to use (Enter = {os.path.basename(latest)}, or 'manual'): ").strip()
        if answer.lower() != "manual":
            path = latest if answer == "" else os.path.join(data_dir, answer)
            try:
                lc_weight, value = read_phase1(path)
                print(f"  Large-cap weight {lc_weight * 100:.1f}% of ${value:,.0f}")
                return lc_weight, value
            except Exception as err:
                print(f"  Could not read it ({err}); enter the values instead.")
    else:
        print("No phase1_weights_*.csv found; enter the Phase 1 result.")
    value = ask_number("Portfolio value, $", 1_000_000, low=1)
    lc_weight = ask_number("Large-cap equity weight from Phase 1, %", 50, 0, 100) / 100
    return lc_weight, value


def prompt_settings(n_stocks):
    s = dict(DEFAULTS)
    print("\nModel settings (Enter keeps the value in brackets):")
    while True:
        s["K"] = ask_number("Number of stocks to hold (K)", s["K"], 1, n_stocks, integer=True)
        s["exact_K"] = ask_yes_no("Exactly K stocks? (n = at most K)", "y" if s["exact_K"] else "n")
        s["w_max"] = ask_number("Max weight per stock, % of sleeve", s["w_max"] * 100, 0.1, 100) / 100
        s["w_min"] = ask_number("Min weight per selected stock, % of sleeve", s["w_min"] * 100, 0, 100) / 100
        problems = []
        if s["K"] * s["w_max"] < 1 - 1e-9:
            problems.append(f"{s['K']} stocks x {s['w_max'] * 100:g}% max only reach "
                            f"{s['K'] * s['w_max'] * 100:.0f}%; raise K or the max weight")
        if s["exact_K"] and s["K"] * s["w_min"] > 1 + 1e-9:
            problems.append(f"{s['K']} stocks x {s['w_min'] * 100:g}% min exceed 100%; lower the min weight")
        if s["w_min"] > s["w_max"]:
            problems.append("min weight is above max weight")
        if not problems:
            break
        print("  These settings can't all hold:")
        for p in problems:
            print("   - " + p)

    print("  Shrinkage pulls each stock's expected return toward the average stock's (0 = none, 50 = halfway).")
    print("  It makes the reported expected return more realistic; it does not change which stocks are")
    print("  chosen, because every stock is pulled toward the same average.")
    s["shrink"] = ask_number("Shrinkage, %", s["shrink"] * 100, 0, 100) / 100
    s["time_limit"] = ask_number("Solver time limit per run, seconds", s["time_limit"], 5, 3600, integer=True)
    return s


def prompt_mad_cap(stocks, bench, train, mu, s):
    print("\n  Finding the risk range for these settings...")
    bench_mad, low_mad, high_mad = mad_reference_points(stocks, bench, train, mu, s)
    print("  Risk limit: MAD of the portfolio's monthly returns (months used to choose the stocks).")
    print(f"    S&P 500:                    {bench_mad * 100:.2f}%  (1.00x)")
    if low_mad is not None:
        print(f"    Lowest-risk portfolio:      {low_mad * 100:.2f}%  ({low_mad / bench_mad:.2f}x)")
    if high_mad is not None:
        print(f"    Highest-return portfolio:   {high_mad * 100:.2f}%  ({high_mad / bench_mad:.2f}x)"
              f"  <- caps above this have no effect")
    lowest = 0.0 if low_mad is None else np.ceil(low_mad / bench_mad * 100) / 100
    default = max(s["mad_mult"], lowest)
    s["mad_mult"] = ask_number("MAD cap as a multiple of the S&P 500's", default, low=lowest)
    return s["mad_mult"] * bench_mad


############################################################
# Main Script Execution
############################################################

def main(data_dir=".", out_dir="."):
    print("=" * 96)
    print("PHASE 2 - STOCK SELECTION (mean-MAD mixed-integer program, same model as Phase 1)")
    print("=" * 96)
    stocks, bench, cash, train, test = load_data(data_dir)
    names = load_company_names(data_dir)
    print()

    sleeve_weight, portfolio_value = prompt_sleeve(data_dir)
    s = prompt_settings(stocks.shape[1])
    mu = expected_returns(stocks, train, s["shrink"])

    while True:
        max_mad = prompt_mad_cap(stocks, bench, train, mu, s)
        print(f"\nSolving K = {s['K']} over all {stocks.shape[1]} stocks (time limit {s['time_limit']}s)...")
        result = solve_stocks(stocks, train, mu, s["K"], s["w_max"], s["w_min"], s["exact_K"],
                              max_mad=max_mad, time_limit=s["time_limit"])
        if result is not None:
            break
        print("  No portfolio found under that cap; please choose a higher MAD multiple.")
    holdings, info = result

    ev = evaluate(stocks, bench, cash, train, test, holdings, mu)
    print_report(holdings, ev, names, mu, stocks, train, s, max_mad, sleeve_weight, portfolio_value, info)
    binding = binding_constraints(holdings, ev, s, max_mad)
    print("Binding constraints: " + ("; ".join(binding) if binding else "none"))

    table = holdings_table(holdings, names, mu, stocks, train, sleeve_weight, portfolio_value)
    holdings_path = os.path.join(out_dir, "phase2_holdings.csv")
    table.to_csv(holdings_path, index=False)
    print(f"\nSaved: {holdings_path}")
    print(f"Saved: {plot_growth(ev, bench, s['K'], out_dir)}")

    if not ask_yes_no(f"\nAlso compare K = {', '.join(map(str, s['k_sweep']))} with the same MAD cap?", "y"):
        return
    rows = []
    for K in s["k_sweep"]:
        if K * s["w_max"] < 1 - 1e-9 or (s["exact_K"] and K * s["w_min"] > 1 + 1e-9):
            print(f"Skipping K = {K}: not possible with these weight limits")
            continue
        if K == s["K"]:
            h, inf, e = holdings, info, ev
        else:
            print(f"Solving K = {K}...")
            res = solve_stocks(stocks, train, mu, K, s["w_max"], s["w_min"], s["exact_K"],
                               max_mad=max_mad, time_limit=s["time_limit"])
            if res is None:
                print(f"  K = {K}: no portfolio meets the MAD cap")
                continue
            h, inf = res
            e = evaluate(stocks, bench, cash, train, test, h, mu)
        p = e["portfolio"]
        rows.append({
            "K": K,
            "Expected_%": round(e["expected"] * 100, 1),
            "Test_avg_x12_%": round(e["realized_test"] * 100, 1),
            "Test_return_%": round(p["test"]["ret"] * 100, 1),
            "Test_vol_%": round(p["test"]["vol"] * 100, 1),
            "Test_Sharpe": round(p["test"]["sharpe"], 2),
            "Proven_optimal": inf["proven_optimal"],
        })
    if rows:
        sweep = pd.DataFrame(rows)
        bt = ev["sp500"]["test"]
        print(f"\nEXPECTED vs REALIZED BY NUMBER OF STOCKS  (S&P 500 test: return {bt['ret'] * 100:.1f}%, "
              f"volatility {bt['vol'] * 100:.1f}%, Sharpe {bt['sharpe']:.2f})")
        print(sweep.to_string(index=False))
        sweep_csv = os.path.join(out_dir, "phase2_k_sweep.csv")
        sweep.to_csv(sweep_csv, index=False)
        print(f"\nSaved: {sweep_csv}")
        bench_test_avg = float(bench[test].mean() * 12)
        print(f"Saved: {plot_k_sweep(sweep, bench_test_avg, out_dir)}")


if __name__ == "__main__":
    main()