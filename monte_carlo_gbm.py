import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# =============================================================================
# 1. PARAMETERS & DATA SETUP
# =============================================================================
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
n_assets = len(assets)

# Annual Expected Returns (mu) - Black-Litterman Posterior
mu = np.array([0.1070, 0.2696, 0.2507, 0.1781])

# Annualized Covariance Matrix (Sigma)
Sigma = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)

# Simulation Settings
t_years = 5
dt = 1 / 252  # Daily steps
n_steps = int(t_years / dt)
n_sims = 1000
initial_price = 100

# =============================================================================
# 2. GEOMETRIC BROWNIAN MOTION (GBM) SIMULATION
# =============================================================================
# Formula: dS = S * (mu * dt + sigma * dW)
# In discrete log form: S(t+dt) = S(t) * exp((mu - 0.5*sigma^2)*dt + sigma * sqrt(dt) * Z)
# For multiple correlated assets, we use the Cholesky decomposition of Sigma.

# Cholesky Decomposition: Sigma = L * L^T
L = np.linalg.cholesky(Sigma)

# Pre-allocate array for prices: (Steps, Assets, Simulations)
price_paths = np.zeros((n_steps + 1, n_assets, n_sims))
price_paths[0] = initial_price

print(f"Starting Monte Carlo Simulation...")
print(f"Duration: {t_years} years | Steps: {n_steps} | Simulations: {n_sims}")

for s in range(n_sims):
    # Generate independent normal random variables
    Z = np.random.normal(0, 1, (n_assets, n_steps))

    # Correlate the random variables: Correlated_Z = L * Z
    # This ensures the price movements respect the covariance matrix
    correlated_Z = L @ Z

    for t in range(n_steps):
        # Drift: (mu - 0.5 * diag(Sigma)) * dt
        # Diffusion: L * Z * sqrt(dt)
        drift = (mu - 0.5 * np.diag(Sigma)) * dt
        diffusion = correlated_Z[:, t] * np.sqrt(dt)

        price_paths[t + 1, :, s] = price_paths[t, :, s] * np.exp(drift + diffusion)

# =============================================================================
# 3. VISUALIZATION
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle(
    f"5-Year Monte Carlo Simulation (Geometric Brownian Motion)\nInitial Price = {initial_price}",
    fontsize=18,
    fontweight="bold",
)

time_axis = np.linspace(0, t_years, n_steps + 1)

for i, asset in enumerate(assets):
    ax = axes[i // 2, i % 2]

    # Plot first 50 paths for clarity
    ax.plot(time_axis, price_paths[:, i, :50], color="blue", alpha=0.1)

    # Plot the mean path
    mean_path = np.mean(price_paths[:, i, :], axis=1)
    ax.plot(time_axis, mean_path, color="red", linewidth=2, label="Mean Path")

    # Plot 5th and 95th percentiles
    upper = np.percentile(price_paths[:, i, :], 95, axis=1)
    lower = np.percentile(price_paths[:, i, :], 5, axis=1)
    ax.fill_between(
        time_axis, lower, upper, color="red", alpha=0.1, label="90% Confidence Interval"
    )

    ax.set_title(f"Price Projection: {asset}", fontsize=14)
    ax.set_xlabel("Years")
    ax.set_ylabel("Price")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.savefig("monte_carlo_gbm_5y.png", dpi=300)
plt.show()

# =============================================================================
# 4. SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 50)
print("SIMULATION RESULTS (AFTER 5 YEARS)")
print("=" * 50)
print(
    f"{'Asset':<10} | {'Mean Price':>10} | {'5th Pctl':>10} | {'95th Pctl':>10} | {'Exp. Return':>10}"
)
print("-" * 65)

for i, asset in enumerate(assets):
    final_prices = price_paths[-1, i, :]
    mean_p = np.mean(final_prices)
    p5 = np.percentile(final_prices, 5)
    p95 = np.percentile(final_prices, 95)
    total_return = (mean_p / initial_price) - 1

    print(
        f"{asset:<10} | {mean_p:10.2f} | {p5:10.2f} | {p95:10.2f} | {total_return:10.2%}"
    )

print("=" * 50)
print("Plot saved as 'monte_carlo_gbm_5y.png'")
