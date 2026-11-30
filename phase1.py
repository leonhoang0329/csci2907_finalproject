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

PROFILES = {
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

        var_name = "w_" + asset
        w[asset] = plp.LpVariable(var_name, 0, upper_bound, plp.LpContinuous)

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
):
    w = solve_allocation(
        assets,
        mu,
        min_equity=min_equity,
        max_cash=max_cash,
        max_single_asset=max_single_asset,
        min_bonds=min_bonds,
        max_mad=max_mad,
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
    )

    asset_classes = []
    proxies = []
    for col in assets.columns:
        asset_classes.append(ASSET_INFO[col][0])
        proxies.append(ASSET_INFO[col][1])

    table = pd.DataFrame({
        "Asset": assets.columns,
        "Asset_Class": asset_classes,
        "Proxy": proxies,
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
    )
    w_max = solve_allocation(
        assets,
        mu,
        min_equity=min_equity,
        max_cash=max_cash,
        max_single_asset=max_single_asset,
        min_bonds=min_bonds,
        max_mad=None,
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
            )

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
# Plotting Functions
############################################################

def plot_charts(frontier, results_by_profile, assets, out_dir="."):
    colors = {
        "Conservative": "seagreen",
        "Balanced": "crimson",
        "Aggressive": "darkorange",
    }
    offsets = {
        "Conservative": (10, -14),
        "Balanced": (4, -30),
        "Aggressive": (-78, 8),
    }

    # Plot 1: Mean-MAD efficient frontier
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(
        frontier["vol"] * 100,
        frontier["exp_ret"] * 100,
        color="navy",
        linewidth=2,
        label="Mean-MAD frontier",
    )

    for name in results_by_profile:
        st = results_by_profile[name]["stats"]
        vol_pct = st["vol"] * 100
        ret_pct = st["exp_ret"] * 100

        ax.scatter(vol_pct, ret_pct, color=colors[name], s=80, zorder=5, label=name)
        label_text = f"{name}\n({vol_pct:.1f}%, {ret_pct:.1f}%)"
        ax.annotate(
            label_text,
            (vol_pct, ret_pct),
            textcoords="offset points",
            xytext=offsets[name],
            fontsize=8.5,
        )

    ax.set_ylim(6.0, 14.0)
    ax.set_xlim(8.1, 12.15)
    ax.set_xlabel("Annualized Volatility (%)")
    ax.set_ylabel("Annualized Expected Return (%)")
    ax.set_title("Phase 1: Mean-MAD Efficient Frontier")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir + "/phase1_frontier.png", dpi=150)
    plt.close(fig)

    # Plot 2: Asset-class weights grouped by profile
    fig, ax = plt.subplots(figsize=(8, 4.5))
    proxies = []
    for col in assets.columns:
        proxies.append(ASSET_INFO[col][1])

    x = np.arange(len(proxies))
    width = 0.26
    profile_names = list(results_by_profile.keys())

    for idx in range(len(profile_names)):
        name = profile_names[idx]
        w_pct = results_by_profile[name]["weights"] * 100
        bar_positions = x + (idx - 1) * width
        bars = ax.bar(bar_positions, w_pct, width, label=name, color=colors[name])

        for j in range(len(bars)):
            val = w_pct[j]
            if val >= 0.5:
                bar = bars[j]
                text_x = bar.get_x() + bar.get_width() / 2
                ax.text(text_x, val + 1.0, f"{val:.1f}%", ha="center", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(proxies)
    ax.set_ylabel("Allocation (%)")
    ax.set_ylim(0, 70)
    ax.set_title("Phase 1: Asset-Class Weights by Investor Profile")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir + "/phase1_weights.png", dpi=150)
    plt.close(fig)


############################################################
# Main Script Execution
############################################################

def main(data_dir=".", out_dir="."):
    assets, corr, mu, sigma, Sigma = load_data(data_dir)

    results = {}
    for name in PROFILES:
        params = PROFILES[name]
        if name == "Balanced":
            csv_path = out_dir + "/phase1_weights.csv"
        else:
            csv_path = None

        results[name] = run_phase1(
            assets,
            mu,
            sigma,
            Sigma,
            portfolio_value=params["portfolio_value"],
            min_equity=params["min_equity"],
            max_cash=params["max_cash"],
            max_single_asset=params["max_single_asset"],
            min_bonds=params["min_bonds"],
            max_mad=params["max_mad"],
            label=name,
            save_csv=csv_path,
        )

    # Print comparison table across all three profiles
    comp_rows = []
    for name in results:
        res = results[name]
        st = res["stats"]
        w = res["weights"]
        row = {
            "Profile": name,
            "MAD_Cap_%": PROFILES[name]["max_mad"] * 100,
            "Actual_MAD_%": round(st["mad"] * 100, 2),
            "Return_%": round(st["exp_ret"] * 100, 2),
            "Vol_%": round(st["vol"] * 100, 2),
            "Sharpe": round(st["sharpe"], 2),
            "SP50_%": round(w[0] * 100, 1),
            "IEF_%": round(w[3] * 100, 1),
            "GLD_%": round(w[5] * 100, 1),
            "BIL_%": round(w[6] * 100, 1),
            "Binding": "; ".join(res["binding"]),
        }
        comp_rows.append(row)

    comp_df = pd.DataFrame(comp_rows)
    print("PROFILE COMPARISON")
    print(comp_df.to_string(index=False))

    # Run sensitivity check on the Balanced portfolio
    balanced_params = PROFILES["Balanced"]
    balanced_weights = results["Balanced"]["weights"]
    sens_df = sensitivity_check(assets, mu, balanced_params, balanced_weights, shift=0.02)
    print("\nSENSITIVITY CHECK - BALANCED (+/-2% annual return shift)")
    print(sens_df.to_string(index=False))

    # Build efficient frontier and save plots
    frontier = build_frontier(assets, mu, Sigma)
    plot_charts(frontier, results, assets, out_dir=out_dir)


if __name__ == "__main__":
    main()