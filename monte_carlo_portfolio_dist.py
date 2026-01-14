import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.ticker import StrMethodFormatter

# =============================================================================
# 1. PARAMETERS & DATA SETUP
# =============================================================================
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]

# Annual Expected Returns (mu) - Black-Litterman Posterior
mu_assets = np.array([0.1070, 0.2696, 0.2507, 0.1781])

# Annualized Covariance Matrix (Sigma)
Sigma = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)

# Optimal Portfolio Weights (Max Sharpe from discrete_portfolios.json)
# Weights: H2O=16.05%, DIGI=40%, M=27.70%, WINE=16.26%
weights = np.array([0.1605, 0.4000, 0.2770, 0.1626])

# Portfolio Metrics
portfolio_return_annual = np.dot(weights, mu_assets)
portfolio_vol_annual = np.sqrt(np.dot(weights.T, np.dot(Sigma, weights)))

# Simulation Settings
t_years = 5
n_sims = 500000
initial_investment = 100000  # $100,000

# =============================================================================
# 2. MONTE CARLO SIMULATION (Geometric Brownian Motion)
# =============================================================================
print(f"Simulating 5-Year Portfolio Performance for ${initial_investment:,.0f}...")

# Generate random normal shocks
Z = np.random.normal(0, 1, n_sims)

# Calculate final portfolio values in Dollars
# V(T) = V(0) * exp((mu - 0.5 * sigma^2) * T + sigma * sqrt(T) * Z)
drift = (portfolio_return_annual - 0.5 * portfolio_vol_annual**2) * t_years
diffusion = portfolio_vol_annual * np.sqrt(t_years) * Z
final_values = initial_investment * np.exp(drift + diffusion)

# =============================================================================
# 3. VISUALIZATION (Dollar Values)
# =============================================================================
plt.figure(figsize=(12, 7))

# Plot Histogram of simulated dollar values
sns.histplot(
    final_values,
    kde=True,
    stat="density",
    color="skyblue",
    alpha=0.6,
    label="Simulated Distribution",
)

# Calculate key metrics in dollars
mean_val = np.mean(final_values)
median_val = np.median(final_values)
p5_val = np.percentile(final_values, 5)
p95_val = np.percentile(final_values, 95)

# Add vertical lines for key metrics
plt.axvline(
    mean_val,
    color="red",
    linestyle="dashed",
    linewidth=2,
    label=f"Mean Value: ${mean_val:,.0f}",
)

plt.axvline(
    p5_val,
    color="orange",
    linestyle="dotted",
    linewidth=2,
    label=f"5th Percentile: ${p5_val:,.0f}",
)

plt.axvline(
    p95_val,
    color="orange",
    linestyle="dotted",
    linewidth=2,
    label=f"95th Percentile: ${p95_val:,.0f}",
)

# Formatting
plt.title(
    f"Distribution of 5-Year Portfolio Value (${initial_investment:,.0f} Initial)\nMonte Carlo Simulation ({n_sims} iterations)",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Portfolio Final Value ($)", fontsize=12)
plt.ylabel("Probability Density", fontsize=12)

# Format X-axis with dollar signs and commas
plt.gca().xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

# Limit x-axis to show up to $1,100,000 (equivalent to 1000% return on $100k)
plt.xlim(left=0, right=1100000)

plt.legend()
plt.grid(True, alpha=0.3)

# Save the plot
plt.savefig("portfolio_5y_distribution_dollars.png", dpi=300)
plt.show()

# =============================================================================
# 4. SUMMARY STATISTICS
# =============================================================================
print("\n" + "=" * 60)
print(f"5-YEAR PORTFOLIO SIMULATION SUMMARY (${initial_investment:,.0f} BASIS)")
print("=" * 60)
print(f"Initial Investment:    ${initial_investment:,.2f}")
print(f"Mean Final Value:      ${mean_val:,.2f}")
print(f"Median Final Value:    ${median_val:,.2f}")
print("-" * 60)
print(f"5th Percentile Value:  ${p5_val:,.2f}")
print(f"95th Percentile Value: ${p95_val:,.2f}")
print("-" * 60)
print(f"Expected Total Return: {((mean_val / initial_investment) - 1) * 100:.2f}%")
print(f"Probability of Loss:   {np.mean(final_values < initial_investment):.2%}")
print("=" * 60)
print("Plot saved as 'portfolio_5y_distribution_dollars.png'")
