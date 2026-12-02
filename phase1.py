import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pulp as plp


############################################################
# Configuration and Investor Profiles
############################################################

ASSET_INFO = {
    "LargeCap_SP50": ("Large-cap equity", "SP50"),
    "SmallCap_IWM": ("Small-cap equity", "IWM"),
    "CorpBonds_LQD": ("Corporate bonds", "LQD"),
    "Treasuries_IEF": ("US Treasuries", "IEF"),
    "RealEstate_VNQ": ("Real estate", "VNQ"),
    "Gold_GLD": ("Gold", "GLD"),
    "Cash_BIL": ("Cash & equivalents", "BIL"),
}

# Presets the user can start from; every value can be changed at the prompts
PRESETS = {
    "Conservative": {
        "portfolio_value": 1000000,
        "min_equity": 0.50,
        "max_cash": 0.20,
        "max_single_asset": 0.60,
        "min_bonds": 0.00,
        "max_mad": 0.0195,
    },
    "Balanced": {
        "portfolio_value": 1000000,
        "min_equity": 0.50,
        "max_cash": 0.20,
        "max_single_asset": 0.60,
        "min_bonds": 0.00,
        "max_mad": 0.0250,
    },
    "Aggressive": {
        "portfolio_value": 1000000,
        "min_equity": 0.50,
        "max_cash": 0.20,
        "max_single_asset": 0.60,
        "min_bonds": 0.00,
        "max_mad": 0.0280,
    },
}

PCT_FIELDS = [
    # (key, question, lowest allowed, highest allowed)  values entered in percent
    ("min_equity", "Minimum in stocks (large cap + small cap), %", 0, 100),
    ("max_cash", "Maximum in cash, %", 0, 100),
    ("max_single_asset", "Maximum in any single asset class, %", 1, 100),
    ("min_bonds", "Minimum in bonds (corporate + Treasuries), %", 0, 100),
]


############################################################
# Load Returns and Compute Annualized Statistics
############################################################

def load_data(data_dir="."):
    assets_path = data_dir + "/asset_returns.csv"
    corr_path = data_dir + "/correlation.csv"

    assets = pd.read_csv(assets_path, index_col="Date", parse_dates=True)
    corr = pd.read_csv(corr_path, index_col="Asset")

    if list(corr.index) != list(assets.columns):
        raise ValueError("Asset order in correlation.csv does not match asset_returns.csv")

    mu = assets.mean() * 12
    sigma = assets.std() * np.sqrt(12)

    # Build the annualized covariance matrix from volatilities and correlations
    D = np.diag(sigma.values)
    Sigma = D @ corr.values @ D

    return assets, corr, mu, sigma, Sigma


############################################################
# Mean-MAD Linear Program Solver
############################################################

def solve_allocation(
    assets,
    mu,
    min_equity=0.50,
    max_cash=0.20,
    max_single_asset=0.60,
    min_bonds=0.00,
    max_mad=0.025,
    minimize_mad=False,
    asset_bounds=None,
):
    asset_names = list(assets.columns)
    num_assets = len(asset_names)
    T = len(assets)

    # Monthly deviations from each asset's mean return: r_{ti} - m_i
    monthly_means = assets.mean()
    dev = (assets - monthly_means).values

    if minimize_mad:
        prob = plp.LpProblem("phase1_min_mad", plp.LpMinimize)
    else:
        prob = plp.LpProblem("phase1_allocation", plp.LpMaximize)

    # Create portfolio weight variables with upper and lower bounds
    w = {}
    for asset in asset_names:
        if max_single_asset is None:
            upper_bound = 1.0
        else:
            upper_bound = max_single_asset

        if asset == "Cash_BIL" and max_cash is not None:
            upper_bound = min(upper_bound, max_cash)

        # Per-asset minimum and maximum chosen by the investor, e.g. {"Gold_GLD": (0.05, 0.25)}
        lower_bound = 0.0
        if asset_bounds is not None and asset in asset_bounds:
            lower_bound = asset_bounds[asset][0]
            upper_bound = min(upper_bound, asset_bounds[asset][1])

        var_name = "w_" + asset
        w[asset] = plp.LpVariable(var_name, lower_bound, upper_bound, plp.LpContinuous)

    # Create auxiliary variables for monthly absolute deviations
    d = {}
    for t in range(T):
        d[t] = plp.LpVariable("d_" + str(t), 0, None, plp.LpContinuous)

    # Set the objective function
    if minimize_mad:
        dev_terms = []
        for t in range(T):
            dev_terms.append(d[t])
        prob.setObjective(plp.lpSum(dev_terms) / T)
    else:
        return_terms = []
        for asset in asset_names:
            return_terms.append(mu[asset] * w[asset])
        prob.setObjective(plp.lpSum(return_terms))

    # Budget constraint: weights must sum to 1
    weight_list = []
    for asset in asset_names:
        weight_list.append(w[asset])
    prob.addConstraint(plp.lpSum(weight_list) == 1, "budget")

    # Minimum equity and minimum bond constraints
    if min_equity > 0:
        equity_total = w["LargeCap_SP50"] + w["SmallCap_IWM"]
        prob.addConstraint(equity_total >= min_equity, "min_equity")

    if min_bonds > 0:
        bond_total = w["CorpBonds_LQD"] + w["Treasuries_IEF"]
        prob.addConstraint(bond_total >= min_bonds, "min_bonds")

    # Absolute deviation constraints for each month t
    for t in range(T):
        month_terms = []
        for i in range(num_assets):
            asset = asset_names[i]
            month_terms.append(dev[t, i] * w[asset])
        port_dev = plp.lpSum(month_terms)

        prob.addConstraint(d[t] >= port_dev, "dev_pos_" + str(t))
        prob.addConstraint(d[t] >= -port_dev, "dev_neg_" + str(t))

    # Cap on average monthly absolute deviation
    if not minimize_mad and max_mad is not None:
        mad_terms = []
        for t in range(T):
            mad_terms.append(d[t])
        prob.addConstraint(plp.lpSum(mad_terms) / T <= max_mad, "max_mad")

    # Run CBC solver
    solver = plp.PULP_CBC_CMD(msg=False)
    prob.solve(solver)

    if plp.LpStatus[prob.status] != "Optimal":
        return None

    # Extract solved weights and clean up tiny floating-point rounding noise
    raw_weights = []
    for asset in asset_names:
        raw_weights.append(w[asset].varValue)

    weights = np.array(raw_weights, dtype=float)
    weights = np.clip(weights, 0.0, 1.0)
    weights = weights / weights.sum()
    return weights


############################################################
# Portfolio Metrics and Binding Constraint Checks
############################################################

def compute_stats(w, assets, mu, Sigma):
    monthly_means = assets.mean()
    dev = (assets - monthly_means).values

    exp_ret = float(w @ mu.values)
    port_var = float(w @ Sigma @ w)
    vol = float(np.sqrt(port_var))

    monthly_port_dev = dev @ w
    mad = float(np.mean(np.abs(monthly_port_dev)))

    rf = float(mu["Cash_BIL"])
    if vol > 0:
        sharpe = (exp_ret - rf) / vol
    else:
        sharpe = 0.0

    # Volatility of the non-cash portion of the portfolio
    w_risky = w[:6]
    risky_total = w_risky.sum()
    if risky_total > 0:
        w_risky_scaled = w_risky / risky_total
        Sigma_risky = Sigma[:6, :6]
        risky_var = float(w_risky_scaled @ Sigma_risky @ w_risky_scaled)
        risky_vol = float(np.sqrt(risky_var))
    else:
        risky_vol = 0.0

    stats = {
        "exp_ret": exp_ret,
        "vol": vol,
        "risky_vol": risky_vol,
        "mad": mad,
        "sharpe": sharpe,
    }
    return stats


def check_binding(
    w,
    stats,
    cols,
    min_equity,
    max_cash,
    max_single_asset,
    min_bonds,
    max_mad,
    tol=1e-4,
    asset_bounds=None,
):
    binding = []

    equity_weight = w[0] + w[1]
    bond_weight = w[2] + w[3]
    cash_weight = w[6]

    if min_equity > 0 and abs(equity_weight - min_equity) < tol:
        binding.append(f"equity >= {min_equity * 100:.0f}%")

    if max_cash is not None and abs(cash_weight - max_cash) < tol:
        binding.append(f"cash <= {max_cash * 100:.0f}%")

    if min_bonds > 0 and abs(bond_weight - min_bonds) < tol:
        binding.append(f"bonds >= {min_bonds * 100:.0f}%")

    if max_single_asset is not None:
        for i in range(len(cols)):
            col = cols[i]
            if abs(w[i] - max_single_asset) < tol:
                proxy = ASSET_INFO[col][1]
                binding.append(f"{proxy} <= {max_single_asset * 100:.0f}%")

    if asset_bounds is not None:
        for i in range(len(cols)):
            col = cols[i]
            if col not in asset_bounds:
                continue
            lo, hi = asset_bounds[col]
            proxy = ASSET_INFO[col][1]
            if lo > 0 and abs(w[i] - lo) < tol:
                binding.append(f"{proxy} >= {lo * 100:.0f}%")
            if hi < 1 and abs(w[i] - hi) < tol and (max_single_asset is None or hi < max_single_asset):
                binding.append(f"{proxy} <= {hi * 100:.0f}%")

    if max_mad is not None and abs(stats["mad"] - max_mad) < tol:
        binding.append(f"MAD <= {max_mad * 100:.2f}%/month")

    return binding


############################################################
# Run a Single Investor Profile and Format Output
############################################################

def run_phase1(
    assets,
    mu,
    sigma,
    Sigma,
    portfolio_value=1000000,
    min_equity=0.50,
    max_cash=0.20,
    max_single_asset=0.60,
    min_bonds=0.00,
    max_mad=0.025,
    label="Custom",
    save_csv=None,
    verbose=True,
    asset_bounds=None,
):
    w = solve_allocation(
        assets,
        mu,
        min_equity=min_equity,
        max_cash=max_cash,
        max_single_asset=max_single_asset,
        min_bonds=min_bonds,
        max_mad=max_mad,
        asset_bounds=asset_bounds,
    )

    if w is None:
        raise ValueError("No feasible portfolio found for profile: " + label)

    stats = compute_stats(w, assets, mu, Sigma)
    binding = check_binding(
        w,
        stats,
        assets.columns,
        min_equity,
        max_cash,
        max_single_asset,
        min_bonds,
        max_mad,
        asset_bounds=asset_bounds,
    )

    asset_classes = []
    proxies = []
    for col in assets.columns:
        asset_classes.append(ASSET_INFO[col][0])
        proxies.append(ASSET_INFO[col][1])

    mins, maxs = [], []
    for col in assets.columns:
        lo, hi = 0.0, 1.0 if max_single_asset is None else max_single_asset
        if col == "Cash_BIL" and max_cash is not None:
            hi = min(hi, max_cash)
        if asset_bounds is not None and col in asset_bounds:
            lo, hi = asset_bounds[col][0], min(hi, asset_bounds[col][1])
        mins.append(lo)
        maxs.append(hi)

    table = pd.DataFrame({
        "Asset": assets.columns,
        "Asset_Class": asset_classes,
        "Proxy": proxies,
        "Min_Weight": mins,
        "Max_Weight": maxs,
        "Weight": w,
        "Amount_USD": w * portfolio_value,
        "Expected_Return": mu.values,
        "Volatility": sigma.values,
    })

    if save_csv is not None:
        table.to_csv(save_csv, index=False)

    if verbose:
        constraint_parts = []
        constraint_parts.append(f"equity >= {min_equity * 100:.0f}%")
        constraint_parts.append(f"cash <= {max_cash * 100:.0f}%")
        constraint_parts.append(f"single asset <= {max_single_asset * 100:.0f}%")
        constraint_parts.append(f"MAD <= {max_mad * 100:.2f}%/month")
        if min_bonds > 0:
            constraint_parts.append(f"bonds >= {min_bonds * 100:.0f}%")
        if asset_bounds:
            for col in assets.columns:
                if col in asset_bounds:
                    lo, hi = asset_bounds[col]
                    constraint_parts.append(f"{ASSET_INFO[col][1]} {lo * 100:.0f}-{hi * 100:.0f}%")

        print(f"PHASE 1 - {label.upper()}        Portfolio value: ${portfolio_value:,.0f}")
        print("Investor constraints: " + ", ".join(constraint_parts))
        print()
        print(
            f"{'Asset class':20s} {'Proxy':7s} {'Weight':>7s} "
            f"{'Amount ($)':>12s} {'Exp. return':>13s} {'Volatility':>12s}"
        )
        print("-" * 77)

        for i in range(len(assets.columns)):
            col = assets.columns[i]
            wi = w[i]
            name = ASSET_INFO[col][0]
            proxy = ASSET_INFO[col][1]
            dollar_amt = f"${wi * portfolio_value:,.0f}"
            ret_pct = mu[col] * 100
            vol_pct = sigma[col] * 100
            print(
                f"{name:20s} {proxy:7s} {wi * 100:6.1f}% "
                f"{dollar_amt:>12s} {ret_pct:12.2f}% {vol_pct:11.2f}%"
            )

        print("-" * 77)
        total_amt = f"${portfolio_value:,.0f}"
        print(f"{'Portfolio':28s} {w.sum() * 100:6.1f}% {total_amt:>12s}")
        print(f"  Expected return (annual):   {stats['exp_ret'] * 100:5.2f}%")
        print(f"  Volatility (annual):        {stats['vol'] * 100:5.2f}%")
        print(f"  Risky-portfolio volatility: {stats['risky_vol'] * 100:5.2f}%")
        print(f"  MAD (monthly):              {stats['mad'] * 100:5.2f}%")
        print(f"  Sharpe ratio:               {stats['sharpe']:5.2f}")

        if len(binding) > 0:
            print("Binding constraints: " + ", ".join(binding))
        else:
            print("Binding constraints: none")
        print()

    output = {
        "weights": w,
        "stats": stats,
        "binding": binding,
        "table": table,
    }
    return output


############################################################
# Efficient Frontier and Return Sensitivity Analysis
############################################################

def build_frontier(
    assets,
    mu,
    Sigma,
    min_equity=0.50,
    max_cash=0.20,
    max_single_asset=0.60,
    min_bonds=0.00,
    n_points=50,
    asset_bounds=None,
):
    # Find the lowest and highest feasible MAD values
    w_min = solve_allocation(
        assets,
        mu,
        min_equity=min_equity,
        max_cash=max_cash,
        max_single_asset=max_single_asset,
        min_bonds=min_bonds,
        minimize_mad=True,
        asset_bounds=asset_bounds,
    )
    w_max = solve_allocation(
        assets,
        mu,
        min_equity=min_equity,
        max_cash=max_cash,
        max_single_asset=max_single_asset,
        min_bonds=min_bonds,
        max_mad=None,
        asset_bounds=asset_bounds,
    )

    min_mad = compute_stats(w_min, assets, mu, Sigma)["mad"]
    max_mad = compute_stats(w_max, assets, mu, Sigma)["mad"]

    mad_grid = np.linspace(min_mad + 1e-6, max_mad, n_points)
    rows = []

    for cap in mad_grid:
        w = solve_allocation(
            assets,
            mu,
            min_equity=min_equity,
            max_cash=max_cash,
            max_single_asset=max_single_asset,
            min_bonds=min_bonds,
            max_mad=cap,
            asset_bounds=asset_bounds,
        )
        if w is None:
            continue

        st = compute_stats(w, assets, mu, Sigma)
        row = {
            "mad_cap": cap,
            "exp_ret": st["exp_ret"],
            "vol": st["vol"],
            "risky_vol": st["risky_vol"],
            "mad": st["mad"],
            "sharpe": st["sharpe"],
        }
        for i in range(len(assets.columns)):
            col = assets.columns[i]
            row[col] = w[i]

        rows.append(row)

    return pd.DataFrame(rows)


def sensitivity_check(assets, mu, base_params, base_w, shift=0.02):
    rows = []
    shifts = [-shift, shift]

    for col in assets.columns:
        for delta in shifts:
            mu_alt = mu.copy()
            mu_alt[col] = mu_alt[col] + delta

            w_alt = solve_allocation(
                assets,
                mu_alt,
                min_equity=base_params["min_equity"],
                max_cash=base_params["max_cash"],
                max_single_asset=base_params["max_single_asset"],
                min_bonds=base_params["min_bonds"],
                max_mad=base_params["max_mad"],
                asset_bounds=base_params.get("asset_bounds"),
            )

            if w_alt is None:
                rows.append({"Asset": ASSET_INFO[col][1], "Shift": f"{delta * 100:+.0f}%",
                             "Max_Change_pp": None, "SP50_%": None, "GLD_%": None, "BIL_%": None})
                continue

            weight_diffs = np.abs(w_alt - base_w)
            max_change = round(float(np.max(weight_diffs)) * 100, 2)

            row = {
                "Asset": ASSET_INFO[col][1],
                "Shift": f"{delta * 100:+.0f}%",
                "Max_Change_pp": max_change,
                "SP50_%": round(float(w_alt[0]) * 100, 1),
                "GLD_%": round(float(w_alt[5]) * 100, 1),
                "BIL_%": round(float(w_alt[6]) * 100, 1),
            }
            rows.append(row)

    return pd.DataFrame(rows)




############################################################
# User Input Prompts
############################################################

def ask_number(question, default, low=None, high=None):
    """Ask for a number; Enter keeps the default. Re-asks until the answer is valid."""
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
        if low is not None and value < low:
            print(f"    Must be at least {low:g}.")
            continue
        if high is not None and value > high:
            print(f"    Must be at most {high:g}.")
            continue
        return value


def ask_yes_no(question, default="n"):
    while True:
        answer = input(f"{question} (y/n) [{default}]: ").strip().lower() or default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("  Please answer y or n.")


def choose_preset():
    names = list(PRESETS.keys())
    print("Start from a preset (you can change every value next):")
    for i in range(len(names)):
        print(f"  {i + 1}. {names[i]}")
    print(f"  {len(names) + 1}. Custom (start from Balanced values)")
    while True:
        answer = input(f"Choose 1-{len(names) + 1} [{len(names) + 1}]: ").strip() or str(len(names) + 1)
        if answer.isdigit() and 1 <= int(answer) <= len(names) + 1:
            k = int(answer)
            if k <= len(names):
                return names[k - 1], dict(PRESETS[names[k - 1]])
            return "Custom", dict(PRESETS["Balanced"])
        print("  Invalid choice.")


def constraint_problems(p):
    """Return reasons why the weight constraints cannot all hold (empty list = OK)."""
    problems = []
    n_assets = len(ASSET_INFO)
    cap = p["max_single_asset"]
    cash_cap = min(cap, p["max_cash"])
    if (n_assets - 1) * cap + cash_cap < 1 - 1e-9:
        problems.append(f"the caps only allow {((n_assets - 1) * cap + cash_cap) * 100:.0f}% in total; "
                        f"raise the single-asset or cash limit")
    if p["min_equity"] > 2 * cap + 1e-9:
        problems.append(f"{p['min_equity'] * 100:.0f}% in stocks needs a single-asset cap of at least "
                        f"{p['min_equity'] / 2 * 100:.0f}% (stocks are 2 asset classes)")
    if p["min_bonds"] > 2 * cap + 1e-9:
        problems.append(f"{p['min_bonds'] * 100:.0f}% in bonds needs a single-asset cap of at least "
                        f"{p['min_bonds'] / 2 * 100:.0f}% (bonds are 2 asset classes)")
    if p["min_equity"] + p["min_bonds"] > 1 + 1e-9:
        problems.append("minimum stocks + minimum bonds is more than 100%")

    lo, hi = effective_bounds(p)
    for col in ASSET_INFO:
        if lo[col] > hi[col] + 1e-9:
            problems.append(f"{ASSET_INFO[col][1]}: minimum {lo[col] * 100:.0f}% is above its effective "
                            f"maximum {hi[col] * 100:.0f}% (check the single-asset and cash limits too)")
    if sum(lo.values()) > 1 + 1e-9:
        problems.append(f"the per-asset minimums add up to {sum(lo.values()) * 100:.0f}% (more than 100%)")
    if sum(hi.values()) < 1 - 1e-9:
        problems.append(f"the per-asset maximums only allow {sum(hi.values()) * 100:.0f}% in total")
    if hi["LargeCap_SP50"] + hi["SmallCap_IWM"] < p["min_equity"] - 1e-9:
        problems.append("the SP50 and IWM maximums are too low for the minimum in stocks")
    if hi["CorpBonds_LQD"] + hi["Treasuries_IEF"] < p["min_bonds"] - 1e-9:
        problems.append("the LQD and IEF maximums are too low for the minimum in bonds")
    return problems


def effective_bounds(p):
    """Each asset's lowest and highest allowed weight after combining every limit."""
    lo, hi = {}, {}
    bounds = p.get("asset_bounds") or {}
    for col in ASSET_INFO:
        top = p["max_single_asset"]
        if col == "Cash_BIL":
            top = min(top, p["max_cash"])
        low = 0.0
        if col in bounds:
            low, top = bounds[col][0], min(top, bounds[col][1])
        lo[col], hi[col] = low, top
    return lo, hi


def prompt_asset_bounds(p):
    """Optional minimum and maximum for each asset class (Enter = no extra limit)."""
    bounds = {}
    print("\n  Limits for each asset class (Enter keeps 'no extra limit').")
    for col in ASSET_INFO:
        name, proxy = ASSET_INFO[col]
        top = p["max_single_asset"]
        if col == "Cash_BIL":
            top = min(top, p["max_cash"])
        old_lo, old_hi = (p.get("asset_bounds") or {}).get(col, (0.0, top))
        lo = ask_number(f"{name} ({proxy}) minimum, %", old_lo * 100, 0, 100) / 100
        hi = ask_number(f"{name} ({proxy}) maximum, %", min(old_hi, top) * 100, 0, 100) / 100
        if lo > 0 or hi < top - 1e-9:
            bounds[col] = (lo, hi)
    return bounds


def mad_range(assets, mu, Sigma, p):
    """Lowest achievable MAD, and the MAD of the highest-return portfolio (above it the cap does nothing)."""
    common = dict(min_equity=p["min_equity"], max_cash=p["max_cash"],
                  max_single_asset=p["max_single_asset"], min_bonds=p["min_bonds"],
                  asset_bounds=p.get("asset_bounds"))
    w_min = solve_allocation(assets, mu, minimize_mad=True, **common)
    w_max = solve_allocation(assets, mu, max_mad=None, **common)
    if w_min is None or w_max is None:
        return None
    return compute_stats(w_min, assets, mu, Sigma)["mad"], compute_stats(w_max, assets, mu, Sigma)["mad"]


def prompt_investor(assets, mu, Sigma, ask_name=True):
    """Ask for every investor input. Returns (label, params, (min_mad, max_mad))."""
    label, p = choose_preset()

    print("\nEnter values, or press Enter to keep the value in brackets.")
    p["portfolio_value"] = ask_number("Portfolio value, $", p["portfolio_value"], low=1)

    while True:
        for key, question, low, high in PCT_FIELDS:
            p[key] = ask_number(question, p[key] * 100, low, high) / 100
        if ask_yes_no("  Set a minimum/maximum for individual asset classes?", "y" if p.get("asset_bounds") else "n"):
            p["asset_bounds"] = prompt_asset_bounds(p)
        else:
            p["asset_bounds"] = {}
        problems = constraint_problems(p)
        if not problems:
            rng = mad_range(assets, mu, Sigma, p)
            if rng is not None:
                break
            problems = ["no portfolio satisfies these limits"]
        print("\n  These limits can't all be met:")
        for msg in problems:
            print("   - " + msg)
        print("  Please enter the limits again.\n")

    min_mad, max_mad = rng
    print("\n  Risk limit: mean absolute deviation (MAD) of monthly returns.")
    print(f"  With these limits, MAD can range from {min_mad * 100:.2f}% (lowest risk) "
          f"to {max_mad * 100:.2f}% (highest return).")
    lowest = np.ceil(min_mad * 10000) / 100           # lowest allowed entry, rounded up to 0.01%
    default_mad = round(min(max(p["max_mad"] * 100, lowest), np.ceil(max_mad * 10000) / 100), 2)
    entered = ask_number("Maximum MAD, % per month", default_mad, low=lowest) / 100
    p["max_mad"] = max(entered, min_mad + 1e-7)       # stay just inside the feasible range
    if p["max_mad"] >= max_mad:
        print(f"  Note: any MAD above {max_mad * 100:.2f}% gives the same highest-return portfolio, "
              f"so the risk limit won't be binding.")

    name = label
    if ask_name:
        name = input(f"  Name for this scenario [{label}]: ").strip() or label
    return name, p, rng


############################################################
# Plotting Functions
############################################################

COLORS = ["crimson", "seagreen", "darkorange", "royalblue", "purple", "saddlebrown", "teal", "gray"]


def safe_name(label):
    keep = [ch if ch.isalnum() else "_" for ch in label]
    return "".join(keep).strip("_") or "scenario"


def plot_frontier(frontier, result, label, color, out_dir="."):
    st = result["stats"]
    vol_pct, ret_pct = st["vol"] * 100, st["exp_ret"] * 100

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(frontier["vol"] * 100, frontier["exp_ret"] * 100, color="navy", linewidth=2,
            label="Mean-MAD frontier (your limits)")
    ax.scatter(vol_pct, ret_pct, color=color, s=80, zorder=5, label=label)
    ax.annotate(f"{label}\n({vol_pct:.1f}%, {ret_pct:.1f}%)", (vol_pct, ret_pct),
                textcoords="offset points", xytext=(8, -26), fontsize=8.5)
    ax.margins(x=0.08, y=0.12)
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Expected Return (%)")
    ax.set_title(f"Phase 1: Mean-MAD Efficient Frontier - {label}")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = f"{out_dir}/phase1_frontier_{safe_name(label)}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_weights(results, assets, out_dir="."):
    proxies = [ASSET_INFO[col][1] for col in assets.columns]
    names = list(results.keys())
    x = np.arange(len(proxies))
    width = 0.8 / len(names)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    top = 0
    for idx in range(len(names)):
        w_pct = results[names[idx]]["weights"] * 100
        top = max(top, w_pct.max())
        offset = (idx - (len(names) - 1) / 2) * width
        bars = ax.bar(x + offset, w_pct, width, label=names[idx], color=COLORS[idx % len(COLORS)])
        for j in range(len(bars)):
            if w_pct[j] >= 0.5:
                bar = bars[j]
                ax.text(bar.get_x() + bar.get_width() / 2, w_pct[j] + 1.0, f"{w_pct[j]:.1f}%",
                        ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(proxies)
    ax.set_ylabel("Allocation (%)")
    ax.set_ylim(0, top + 10)
    ax.set_title("Phase 1: Asset-Class Weights by Scenario")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = out_dir + "/phase1_weights.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


############################################################
# Main Script Execution
############################################################

def main(data_dir=".", out_dir="."):
    assets, corr, mu, sigma, Sigma = load_data(data_dir)
    results, params_used = {}, {}

    print("=" * 77)
    print("PHASE 1 - ASSET ALLOCATION (mean-MAD linear program)")
    print("=" * 77)

    while True:
        label, p, _ = prompt_investor(assets, mu, Sigma)
        while label in results:                      # keep scenario names unique
            label = label + "*"
        print()

        csv_path = f"{out_dir}/phase1_weights_{safe_name(label)}.csv"
        try:
            result = run_phase1(
                assets, mu, sigma, Sigma,
                portfolio_value=p["portfolio_value"],
                min_equity=p["min_equity"],
                max_cash=p["max_cash"],
                max_single_asset=p["max_single_asset"],
                min_bonds=p["min_bonds"],
                max_mad=p["max_mad"],
                label=label,
                save_csv=csv_path,
                asset_bounds=p.get("asset_bounds"),
            )
        except ValueError as err:
            print(f"Could not solve: {err}. Please try different limits.\n")
            continue
        results[label] = result
        params_used[label] = p

        sens_df = sensitivity_check(assets, mu, p, results[label]["weights"], shift=0.02)
        print(f"SENSITIVITY CHECK - {label.upper()} (+/-2% annual return shift)")
        print(sens_df.to_string(index=False))
        print()

        frontier = build_frontier(
            assets, mu, Sigma,
            min_equity=p["min_equity"], max_cash=p["max_cash"],
            max_single_asset=p["max_single_asset"], min_bonds=p["min_bonds"],
            asset_bounds=p.get("asset_bounds"),
        )
        color = COLORS[(len(results) - 1) % len(COLORS)]
        frontier_png = plot_frontier(frontier, results[label], label, color, out_dir)
        print(f"Saved: {csv_path}")
        print(f"Saved: {frontier_png}")
        print()

        if not ask_yes_no("Run another scenario?"):
            break
        print()

    if len(results) > 1:
        comp_rows = []
        for name in results:
            res, st, w = results[name], results[name]["stats"], results[name]["weights"]
            comp_rows.append({
                "Scenario": name,
                "MAD_Cap_%": round(params_used[name]["max_mad"] * 100, 2),
                "Actual_MAD_%": round(st["mad"] * 100, 2),
                "Return_%": round(st["exp_ret"] * 100, 2),
                "Vol_%": round(st["vol"] * 100, 2),
                "Sharpe": round(st["sharpe"], 2),
                "SP50_%": round(w[0] * 100, 1),
                "IEF_%": round(w[3] * 100, 1),
                "GLD_%": round(w[5] * 100, 1),
                "BIL_%": round(w[6] * 100, 1),
                "Binding": "; ".join(res["binding"]),
            })
        print("\nSCENARIO COMPARISON")
        print(pd.DataFrame(comp_rows).to_string(index=False))

    weights_png = plot_weights(results, assets, out_dir)
    print(f"\nSaved: {weights_png}")


if __name__ == "__main__":
    main()