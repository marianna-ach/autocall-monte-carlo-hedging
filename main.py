import os
import numpy as np
import matplotlib.pyplot as plt
from src.pricer import price_autocall, compute_greeks
from src.hedging import simulate_delta_hedging


def main():
    os.makedirs("figures", exist_ok=True)

    # Contract & market parameters (2Y Quarterly Athena Autocall)
    S0 = 100.0
    r = 0.03
    q = 0.01
    sigma = 0.25
    T = 2.0
    n_steps = 504
    obs_indices = [63, 126, 189, 252, 315, 378, 441, 504]
    B_call = 100.0
    B_put = 60.0
    coupon = 2.5

    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Price & Delta Profile across Spot S0
    spots = np.linspace(45, 135, 19)
    prices = []
    deltas = []

    for s in spots:
        res_p = price_autocall(
            s, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon,
            n_paths=30_000, seed=42, S0_init=S0
        )
        res_g = compute_greeks(
            s, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon,
            n_paths=30_000, seed=42
        )
        prices.append(res_p["price"])
        deltas.append(res_g["delta"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(spots, prices, color="#1f4e78", linewidth=2.2, label="Autocall Present Value")
    ax1.axvline(B_put, color="#c0392b", linestyle="--", alpha=0.8, label="Capital Barrier $B_{put}=60$")
    ax1.axvline(B_call, color="#27ae60", linestyle="--", alpha=0.8, label="Autocall Barrier $B_{call}=100$")
    ax1.set_title("Athena Autocall Price vs. Spot", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Spot Price $S_0$")
    ax1.set_ylabel("Present Value (% of Notional)")
    ax1.legend(frameon=True)

    ax2.plot(spots, deltas, color="#d35400", linewidth=2.2, label="Delta ($\partial V / \partial S$)")
    ax2.axvline(B_put, color="#c0392b", linestyle="--", alpha=0.8, label="$B_{put}=60$")
    ax2.axvline(B_call, color="#27ae60", linestyle="--", alpha=0.8, label="$B_{call}=100$")
    ax2.set_title("Delta Profile & Short Gamma Regime", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Spot Price $S_0$")
    ax2.set_ylabel("Delta")
    ax2.legend(frameon=True)

    plt.tight_layout()
    plt.savefig("figures/price_delta_profile.png", dpi=300)
    plt.close()

    # 2. Dynamic Delta-Hedging Replication P&L (Monthly vs. Weekly)
    res_monthly = simulate_delta_hedging(
        S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon,
        rebal_freq=21, n_sim=150, n_mc=3_000, seed=42
    )
    res_weekly = simulate_delta_hedging(
        S0, r, q, sigma, T, n_steps, obs_indices, B_call, B_put, coupon,
        rebal_freq=5, n_sim=150, n_mc=3_000, seed=42
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bins = np.linspace(-18, 18, 30)
    ax.hist(
        res_monthly["pnls"], bins=bins, alpha=0.55, color="#e67e22", edgecolor="white",
        label=f"Monthly Rebalancing (Mean={res_monthly['mean_pnl']:.2f}, Std={res_monthly['std_pnl']:.2f})"
    )
    ax.hist(
        res_weekly["pnls"], bins=bins, alpha=0.65, color="#2980b9", edgecolor="white",
        label=f"Weekly Rebalancing (Mean={res_weekly['mean_pnl']:.2f}, Std={res_weekly['std_pnl']:.2f})"
    )
    ax.axvline(0, color="black", linestyle="--", linewidth=1.2, label="Perfect Replication (P&L = 0)")
    ax.set_title("Dynamic Delta-Hedging Replication P&L Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Terminal / Call Replication P&L (% of Notional)")
    ax.set_ylabel("Frequency (out of 150 paths)")
    ax.legend(frameon=True)

    plt.tight_layout()
    plt.savefig("figures/hedging_pnl_dist.png", dpi=300)
    plt.close()

    # 3. Volatility Sensitivity (Short Vega Profile)
    vols = np.linspace(0.10, 0.45, 15)
    vol_prices = [
        price_autocall(
            S0, r, q, v, T, n_steps, obs_indices, B_call, B_put, coupon,
            n_paths=40_000, seed=42
        )["price"]
        for v in vols
    ]

    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.plot(vols * 100, vol_prices, marker="o", color="#8e44ad", linewidth=2.2)
    ax.axvline(sigma * 100, color="gray", linestyle="--", alpha=0.8, label=f"Base Implied Vol ({sigma*100:.0f}%)")
    ax.set_title("Athena Autocall Sensitivity to Implied Volatility (Short Vega)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Implied Volatility $\sigma$ (%)")
    ax.set_ylabel("Present Value (% of Notional)")
    ax.legend(frameon=True)

    plt.tight_layout()
    plt.savefig("figures/vega_profile.png", dpi=300)
    plt.close()

    print("All figures generated successfully in ./figures/")


if __name__ == "__main__":
    main()