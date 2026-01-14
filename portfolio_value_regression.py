import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter
from sklearn.linear_model import LinearRegression

# =============================================================================
# 1. PARAMETERS & DATA SETUP
# =============================================================================
# Assets: H2O.RO, DIGI.RO, M.RO, WINE.RO
annual_returns = np.array([0.1070, 0.2696, 0.2507, 0.1781])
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
initial_investment = 100000  # $100,000
years = 5
weeks_per_year = 52
total_weeks = years * weeks_per_year
dt = 1 / weeks_per_year

# =============================================================================
# 2. GENERATE WEEKLY PORTFOLIO VALUE (GBM)
# =============================================================================
np.random.seed(42)  # For reproducibility

# Time steps
weeks = np.arange(total_weeks + 1)
time_years = weeks * dt

# Geometric Brownian Motion for Portfolio Value
# V(t) = V(0) * exp((mu - 0.5*sigma^2)*t + sigma*W(t))
shocks = np.random.normal(0, 1, total_weeks)
cumulative_shocks = np.cumsum(shocks * np.sqrt(dt))

drift = (portfolio_mu - 0.5 * portfolio_sigma**2) * time_years[1:]
diffusion = portfolio_sigma * cumulative_shocks

portfolio_values = np.zeros(total_weeks + 1)
portfolio_values[0] = initial_investment
portfolio_values[1:] = initial_investment * np.exp(drift + diffusion)

# =============================================================================
# 3. LINEAR REGRESSION (Value vs. Time)
# =============================================================================
X = weeks.reshape(-1, 1)
y = portfolio_values

model = LinearRegression()
model.fit(X, y)

# Trendline values
trendline = model.predict(X)
slope = model.coef_[0]
intercept = model.intercept_
r_squared = model.score(X, y)

# =============================================================================
# 4. VISUALIZATION
# =============================================================================
plt.figure(figsize=(14, 8))

# Plot Portfolio Value
plt.plot(
    weeks,
    portfolio_values,
    color="#1f77b4",
    linewidth=2,
    label="Weekly Portfolio Value",
)

# Plot Regression Trendline
plt.plot(
    weeks,
    trendline,
    color="#d62728",
    linestyle="--",
    linewidth=2.5,
    label=f"Linear Trendline (Growth: ${slope:,.2f}/week)",
)

# Formatting
plt.title(
    f"5-Year Portfolio Value Projection & Linear Regression\nInitial Investment: ${initial_investment:,.0f}",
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
    f"R-Squared: {r_squared:.4f}\n"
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
plt.savefig("portfolio_value_regression.png", dpi=300, bbox_inches="tight")
plt.show()

# =============================================================================
# 5. SUMMARY OUTPUT
# =============================================================================
print("=" * 60)
print("PORTFOLIO VALUE LINEAR REGRESSION SUMMARY")
print("=" * 60)
print(f"Initial Investment:    ${initial_investment:,.2f}")
print(f"Final Projected Value: ${portfolio_values[-1]:,.2f}")
print(f"Average Weekly Growth: ${slope:,.2f}")
print(f"R-Squared (Fit):       {r_squared:.4f}")
print("-" * 60)
print(
    f"Total 5-Year Return:   {((portfolio_values[-1] / initial_investment) - 1) * 100:.2f}%"
)
print("=" * 60)
print("Plot saved as 'portfolio_value_regression.png'")
