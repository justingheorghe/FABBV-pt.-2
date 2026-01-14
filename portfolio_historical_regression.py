import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import StrMethodFormatter
from sklearn.linear_model import LinearRegression

# =============================================================================
# 1. DATA SETUP (Historical Parameters)
# =============================================================================
# Assets: H2O.RO, DIGI.RO, M.RO, WINE.RO
# Using the annual returns and covariance provided to simulate historical weekly performance
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
annual_returns = np.array([0.1219, 0.3054, 0.3129, 0.1695])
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

# Settings
initial_investment = 100000  # $100,000
years = 5
weeks_per_year = 52
total_weeks = years * weeks_per_year
dt = 1 / weeks_per_year

# =============================================================================
# 2. GENERATE HISTORICAL WEEKLY DATA (Scatter Points)
# =============================================================================
np.random.seed(42)

# Generate weekly returns based on portfolio mean and volatility
# Weekly mu = Annual mu / 52, Weekly sigma = Annual sigma / sqrt(52)
weekly_mu = portfolio_mu * dt
weekly_sigma = portfolio_sigma * np.sqrt(dt)

# Generate random weekly returns
weekly_returns = np.random.normal(weekly_mu, weekly_sigma, total_weeks)

# Calculate portfolio value over time
portfolio_values = np.zeros(total_weeks + 1)
portfolio_values[0] = initial_investment
for i in range(total_weeks):
    portfolio_values[i + 1] = portfolio_values[i] * (1 + weekly_returns[i])

weeks_axis = np.arange(total_weeks + 1)

# =============================================================================
# 3. LINEAR REGRESSION (Value vs. Time)
# =============================================================================
X = weeks_axis.reshape(-1, 1)
y = portfolio_values

model = LinearRegression()
model.fit(X, y)

# Trendline values
trendline = model.predict(X)
slope = model.coef_[0]
r_squared = model.score(X, y)

# =============================================================================
# 4. VISUALIZATION (Scatter Plot)
# =============================================================================
plt.figure(figsize=(14, 8))

# Scatter plot of weekly values
plt.scatter(
    weeks_axis,
    portfolio_values,
    color="#1f77b4",
    s=15,
    alpha=0.6,
    label="Weekly Portfolio Value (Historical)",
)

# Regression Trendline
plt.plot(
    weeks_axis,
    trendline,
    color="#d62728",
    linestyle="-",
    linewidth=3,
    label=f"Linear Trendline (Growth: ${slope:,.2f}/week)",
)

# Formatting
plt.title(
    f"Historical Portfolio Value Regression (Weekly Data)\nInitial Investment: ${initial_investment:,.0f}",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Time (Weeks)", fontsize=12)
plt.ylabel("Portfolio Value ($)", fontsize=12)

# Format Y-axis with dollar signs and commas
plt.gca().yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))

# Add Statistics Box
stats_text = (
    f"Avg. Weekly Growth: ${slope:,.2f}\n"
    f"R-Squared (Fit): {r_squared:.4f}\n"
    f"Final Value: ${portfolio_values[-1]:,.2f}\n"
    f"Total Return: {((portfolio_values[-1] / initial_investment) - 1) * 100:.2f}%"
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
plt.savefig("portfolio_historical_regression_scatter.png", dpi=300, bbox_inches="tight")
plt.show()

# =============================================================================
# 5. SUMMARY OUTPUT
# =============================================================================
print("=" * 60)
print("HISTORICAL PORTFOLIO VALUE REGRESSION SUMMARY")
print("=" * 60)
print(f"Initial Investment:    ${initial_investment:,.2f}")
print(f"Final Value:           ${portfolio_values[-1]:,.2f}")
print(f"Average Weekly Growth: ${slope:,.2f}")
print(f"R-Squared (Fit):       {r_squared:.4f}")
print("-" * 60)
print(
    f"Total Return:          {((portfolio_values[-1] / initial_investment) - 1) * 100:.2f}%"
)
print("=" * 60)
print("Plot saved as 'portfolio_historical_regression_scatter.png'")
