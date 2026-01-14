from datetime import datetime, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
from sklearn.linear_model import LinearRegression

# =============================================================================
# 1. PARAMETERS & DATA SETUP
# =============================================================================
# Assets: H2O.RO, DIGI.RO, M.RO, WINE.RO
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
# Annual returns (as decimals) - Black-Litterman Posterior
annual_returns = np.array([0.1070, 0.2696, 0.2507, 0.1781])
# Updated weights for max Sharpe
weights = np.array([0.1605, 0.4000, 0.2770, 0.1626])

# Annualized Covariance Matrix (Sigma)
Sigma = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)

# Portfolio Annual Metrics
portfolio_mu = np.dot(weights, annual_returns)
portfolio_sigma = np.sqrt(np.dot(weights.T, np.dot(Sigma, weights)))

# Simulation Settings
final_value_target = 100000  # $100,000 today (2026)
total_weeks = 250
dt = 1 / 52

# =============================================================================
# 2. BACKWARDS RECONSTRUCTION OF PORTFOLIO VALUE
# =============================================================================
# To find the value 250 weeks ago that leads to $100k today:
# We simulate forward returns and then scale the entire path so it ends at $100k.
np.random.seed(42)

# Weekly mu and sigma
weekly_mu = portfolio_mu * dt
weekly_sigma = portfolio_sigma * np.sqrt(dt)

# Generate random weekly returns
weekly_returns = np.random.normal(weekly_mu, weekly_sigma, total_weeks)

# Generate a forward path starting at 1.0
path = np.zeros(total_weeks + 1)
path[0] = 1.0
for i in range(total_weeks):
    path[i + 1] = path[i] * (1 + weekly_returns[i])

# Scale the path so the last element is exactly $100,000
scaling_factor = final_value_target / path[-1]
portfolio_values = path * scaling_factor

# Create Time Axis (Backwards from Jan 2026)
end_date = datetime(2026, 1, 5)
dates = [end_date - timedelta(weeks=x) for x in range(total_weeks + 1)]
dates.reverse()  # Chronological order
weeks_axis = np.arange(total_weeks + 1)

# =============================================================================
# 3. LINEAR REGRESSION (Value vs. Time)
# =============================================================================
X = weeks_axis.reshape(-1, 1)
y = portfolio_values

model = LinearRegression()
model.fit(X, y)

trendline = model.predict(X)
slope = model.coef_[0]
r_squared = model.score(X, y)
initial_val = portfolio_values[0]

# =============================================================================
# 4. VISUALIZATION
# =============================================================================
plt.figure(figsize=(14, 8))

# Scatter plot of reconstructed historical values
plt.scatter(
    weeks_axis,
    portfolio_values,
    color="#2ca02c",
    s=15,
    alpha=0.6,
    label="Estimated Weekly Value (Backwards Reconstruction)",
)

# Regression Trendline
plt.plot(
    weeks_axis,
    trendline,
    color="#d62728",
    linewidth=3,
    label=f"Linear Trendline (Avg Growth: ${slope:,.2f}/week)",
)

# Formatting
plt.title(
    f"Historical Portfolio Value Regression (250 Weeks Ending Jan 2026)\nTarget Final Value: ${final_value_target:,.0f}",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Weeks Elapsed (from ~April 2021 to Jan 2026)", fontsize=12)
plt.ylabel("Portfolio Value ($)", fontsize=12)

# Format Y-axis with dollar signs and commas
plt.gca().yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

# Add Statistics Box
stats_text = (
    f"Final Value (2026): ${portfolio_values[-1]:,.2f}\n"
    f"Initial Value (2021): ${initial_val:,.2f}\n"
    f"Avg. Weekly Growth: ${slope:,.2f}\n"
    f"R-Squared (Fit): {r_squared:.4f}\n"
    f"Total 250-Week Return: {((portfolio_values[-1] / initial_val) - 1) * 100:.2f}%"
)

plt.text(
    0.02,
    0.95,
    stats_text,
    transform=plt.gca().transAxes,
    fontsize=11,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
)

plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")
plt.xlim(0, total_weeks)

# Save and Show
plt.savefig("portfolio_backwards_regression.png", dpi=300, bbox_inches="tight")
plt.show()

# =============================================================================
# 5. SUMMARY OUTPUT
# =============================================================================
print("=" * 65)
print("BACKWARDS PORTFOLIO REGRESSION SUMMARY (2021 - 2026)")
print("=" * 65)
print(f"Estimated Value in 2021: ${initial_val:,.2f}")
print(f"Current Value in 2026:   ${portfolio_values[-1]:,.2f}")
print(f"Average Weekly Growth:   ${slope:,.2f}")
print(f"R-Squared (Fit):          {r_squared:.4f}")
print("-" * 65)
print(
    f"Total Historical Return: {((portfolio_values[-1] / initial_val) - 1) * 100:.2f}%"
)
print("=" * 65)
print("Plot saved as 'portfolio_backwards_regression.png'")
