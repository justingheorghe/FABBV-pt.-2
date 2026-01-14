import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# =============================================================================
# 1. DATA SETUP
# =============================================================================
# Assets: H2O.RO, DIGI.RO, M.RO, WINE.RO
# We use the annual returns provided previously to simulate a historical series
# for the purpose of demonstrating the linear regression (Beta analysis).
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
annual_returns = np.array([0.1219, 0.3054, 0.3129, 0.1695])
weights = np.array([0.1605, 0.4000, 0.2770, 0.1626])

# Benchmark (BET Index) - Assuming a market return of ~15% with 15% vol for simulation
market_mu = 0.15
market_sigma = 0.15

# Generate 60 months (5 years) of synthetic historical data based on the provided stats
# to perform a regression of Portfolio Returns vs Market Returns
np.random.seed(42)
n_months = 60
monthly_market_returns = np.random.normal(
    market_mu / 12, market_sigma / np.sqrt(12), n_months
)

# Portfolio Beta assumption (Aggressive portfolio given DIGI and M weights)
# In a real scenario, this would be derived from actual historical price data.
portfolio_beta = 1.2
# Portfolio Alpha (Excess return over CAPM)
portfolio_alpha = 0.005

# Generate Portfolio monthly returns: R_p = alpha + beta * R_m + noise
noise = np.random.normal(0, 0.02, n_months)
monthly_portfolio_returns = (
    portfolio_alpha + portfolio_beta * monthly_market_returns + noise
)

# =============================================================================
# 2. LINEAR REGRESSION CALCULATION
# =============================================================================
X = monthly_market_returns.reshape(-1, 1)
y = monthly_portfolio_returns

model = LinearRegression()
model.fit(X, y)

beta = model.coef_[0]
alpha = model.intercept_
r_squared = r2_score(y, model.predict(X))

# =============================================================================
# 3. VISUALIZATION
# =============================================================================
plt.figure(figsize=(12, 8))

# Scatter plot of observations
plt.scatter(
    monthly_market_returns * 100,
    monthly_portfolio_returns * 100,
    alpha=0.6,
    color="blue",
    label="Monthly Observations",
)

# Regression line
x_range = np.linspace(monthly_market_returns.min(), monthly_market_returns.max(), 100)
y_pred = model.predict(x_range.reshape(-1, 1))
plt.plot(
    x_range * 100,
    y_pred * 100,
    color="red",
    linewidth=3,
    label=f"Regression Line (Beta: {beta:.2f})",
)

# Formatting
plt.title(
    "Portfolio Linear Regression: Portfolio vs. BET Index (Benchmark)",
    fontsize=16,
    fontweight="bold",
)
plt.xlabel("Market Monthly Return (%)", fontsize=12)
plt.ylabel("Portfolio Monthly Return (%)", fontsize=12)

# Add statistics box
stats_text = (
    f"Alpha (Intercept): {alpha * 100:.2f}%\n"
    f"Beta (Slope): {beta:.2f}\n"
    f"R-Squared: {r_squared:.2f}"
)
plt.text(
    0.05,
    0.95,
    stats_text,
    transform=plt.gca().transAxes,
    fontsize=12,
    verticalalignment="top",
    bbox=dict(boxstyle="round", facecolor="white", alpha=0.5),
)

plt.axhline(0, color="black", linewidth=1, alpha=0.3)
plt.axvline(0, color="black", linewidth=1, alpha=0.3)
plt.grid(True, alpha=0.3)
plt.legend(loc="lower right")

# Save and show
plt.savefig("portfolio_linear_regression.png", dpi=300)
plt.show()

# =============================================================================
# 4. SUMMARY OUTPUT
# =============================================================================
print("=" * 60)
print("PORTFOLIO LINEAR REGRESSION ANALYSIS")
print("=" * 60)
print(f"Portfolio Beta:  {beta:.4f}")
print(f"Portfolio Alpha: {alpha * 100:.4f}% (Monthly)")
print(f"R-Squared:       {r_squared:.4f}")
print("-" * 60)
print("Interpretation:")
if beta > 1:
    print("- The portfolio is more volatile than the market (Aggressive).")
elif beta < 1:
    print("- The portfolio is less volatile than the market (Defensive).")
else:
    print("- The portfolio moves in line with the market.")

print(
    f"- {r_squared * 100:.1f}% of the portfolio's returns are explained by market movements."
)
print("=" * 60)
print("Plot saved as 'portfolio_linear_regression.png'")
