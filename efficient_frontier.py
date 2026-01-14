import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.optimize import minimize

# Set style for better plots
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

# =============================================================================
# DATA: Same as previous scripts
# =============================================================================
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
mu = np.array([0.1070, 0.2696, 0.2507, 0.1781])  # Black-Litterman Posterior Returns
rf = 0.074  # Risk-free rate
Sigma = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)
max_weight = 0.40
n_assets = len(assets)


# =============================================================================
# PORTFOLIO FUNCTIONS
# =============================================================================
def portfolio_return(w):
    return np.dot(w, mu)


def portfolio_vol(w):
    return np.sqrt(np.dot(w.T, np.dot(Sigma, w)))


def neg_sharpe(w):
    r = portfolio_return(w)
    v = portfolio_vol(w)
    return -(r - rf) / v if v > 1e-8 else np.inf


def portfolio_performance(w):
    return portfolio_return(w), portfolio_vol(w)


# Constraints: sum w = 1
constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
bounds = [(0.0, max_weight) for _ in assets]


# =============================================================================
# OPTIMIZATION FUNCTIONS
# =============================================================================
def optimize_min_vol():
    """Minimum variance portfolio"""
    res = minimize(
        portfolio_vol,
        np.ones(n_assets) / n_assets,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return res.x if res.success else None


def optimize_max_sharpe():
    """Max Sharpe portfolio"""
    res = minimize(
        neg_sharpe,
        np.ones(n_assets) / n_assets,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    return res.x if res.success else None


def optimize_min_vol_for_target(target_return, bounds_arg=bounds):
    """Min vol for given target return"""
    cons = constraints + [
        {"type": "eq", "fun": lambda w: portfolio_return(w) - target_return}
    ]
    res = minimize(
        portfolio_vol,
        np.ones(n_assets) / n_assets,
        method="SLSQP",
        bounds=bounds_arg,
        constraints=cons,
    )
    return res.x if res.success else None


# =============================================================================
# GENERATE EFFICIENT FRONTIER
# =============================================================================
print("Computing Efficient Frontier...")

# Special points
w_min_vol = optimize_min_vol()
w_max_sharpe = optimize_max_sharpe()

r_min_vol, v_min_vol = portfolio_performance(w_min_vol)
r_max_sharpe, v_max_sharpe = portfolio_performance(w_max_sharpe)

# Use individual asset returns as bounds for unconstrained frontier
# We extend the range slightly to ensure it reaches the edges of the plot
min_r_target = 0.05
max_r_target = 0.45

# Generate full frontier from min to max individual asset returns
target_returns = np.linspace(min_r_target, max_r_target, 300)

# Compute unconstrained frontier (0-100% weights)
unconstrained_bounds = [(0.0, 1.0) for _ in assets]

unc_returns = []
unc_vols = []
for target_r in target_returns:
    w_unc = optimize_min_vol_for_target(target_r, bounds_arg=unconstrained_bounds)
    if w_unc is not None:
        r_unc, v_unc = portfolio_performance(w_unc)
        unc_returns.append(r_unc)
        unc_vols.append(v_unc)

unc_returns = np.array(unc_returns)
unc_vols = np.array(unc_vols)

# =============================================================================
# RANDOM FEASIBLE PORTFOLIOS (for scatter)
# =============================================================================
n_random = 10000
random_returns = []
random_vols = []
random_sharpes = []

for _ in range(n_random):
    # Generate random weights in bounds, project to simplex
    w_raw = np.random.uniform(0, max_weight, n_assets)
    w = w_raw / np.sum(w_raw)
    # Clip if needed (rare)
    w = np.clip(w, 0, max_weight)
    w /= np.sum(w)  # Renormalize

    r = portfolio_return(w)
    v = portfolio_vol(w)

    random_returns.append(r)
    random_vols.append(v)
    random_sharpes.append((r - rf) / v)

random_returns = np.array(random_returns)
random_vols = np.array(random_vols)
random_sharpes = np.array(random_sharpes)

# Equal weight portfolio
w_equal = np.ones(n_assets) / n_assets
r_equal, v_equal = portfolio_performance(w_equal)

# =============================================================================
# PLOT
# =============================================================================
fig, ax = plt.subplots(figsize=(12, 8))

# Feasible region scatter (heatmap based on Sharpe)
sc = ax.scatter(
    random_vols,
    random_returns,
    c=random_sharpes,
    cmap="viridis",  # High Sharpe = Yellow, Low Sharpe = Purple
    alpha=0.5,
    s=15,
)

# Add colorbar
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Sharpe Ratio", fontsize=12)

# Unconstrained Frontier (dashed, extended to individual asset returns)
ax.plot(
    unc_vols,
    unc_returns,
    "k--",
    linewidth=2.0,
    label="Efficient Frontier",
)

# Special points
ax.scatter(
    v_min_vol,
    r_min_vol,
    c="green",
    s=200,
    marker="s",
    edgecolors="black",
    linewidth=2,
    label="Min Volatility",
)
ax.scatter(
    v_max_sharpe,
    r_max_sharpe,
    c="red",
    s=200,
    marker="*",
    edgecolors="black",
    linewidth=2,
    label="Max Sharpe Ratio",
)
ax.scatter(
    v_equal,
    r_equal,
    c="orange",
    s=150,
    marker="D",
    edgecolors="black",
    linewidth=1.5,
    label="Equal Weights",
)

# Capital Market Line (tangent from Rf to Max Sharpe)
# Extend line to infinity (well beyond graph limits)
cml_end_x = 1.0
cml_slope = (r_max_sharpe - rf) / v_max_sharpe
cml_end_y = rf + cml_slope * cml_end_x

ax.plot(
    [0, cml_end_x],
    [rf, cml_end_y],
    "r--",
    linewidth=2,
    label="Capital Market Line",
)

# Risk-free
ax.scatter(
    [0],
    [rf],
    c="black",
    s=150,
    marker="o",
    edgecolors="black",
    linewidth=2,
    label="Risk-Free",
)


# Labels & formatting
ax.set_xlabel("Volatility (Annual Std Dev)", fontsize=14)
ax.set_ylabel("Expected Return (Annual)", fontsize=14)
ax.set_title(
    "Markowitz Efficient Frontier\n(H2O, DIGI, M, WINE | No Short, Max 40% per Asset)",
    fontsize=16,
    fontweight="bold",
)
ax.legend(fontsize=12, loc="upper left")
ax.grid(True, alpha=0.3)

# Adjust axes to show Risk-Free point and full unconstrained frontier
ax.set_xlim(-0.01, 0.26)
ax.set_ylim(0.06, 0.32)

# Annotations
ax.annotate(
    f"Min Vol\n({v_min_vol:.1%}, {r_min_vol:.1%})",
    (v_min_vol, r_min_vol),
    xytext=(10, 10),
    textcoords="offset points",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="green", alpha=0.3),
    fontsize=10,
)
ax.annotate(
    f"Max Sharpe\n({v_max_sharpe:.1%}, {r_max_sharpe:.1%})\nSharpe: {-(neg_sharpe(w_max_sharpe)):.3f}",
    (v_max_sharpe, r_max_sharpe),
    xytext=(15, -15),
    textcoords="offset points",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="red", alpha=0.3),
    fontsize=10,
)

plt.tight_layout()

# Save and show
plt.savefig("efficient_frontier.png", dpi=300, bbox_inches="tight")
plt.show()

print("Plot saved as 'efficient_frontier.png'")
print(f"Min Vol: Return={r_min_vol:.2%}, Vol={v_min_vol:.2%}")
print(
    f"Max Sharpe: Return={r_max_sharpe:.2%}, Vol={v_max_sharpe:.2%}, Sharpe={(r_max_sharpe - rf) / v_max_sharpe:.3f}"
)
print(f"Equal Weight: Return={r_equal:.2%}, Vol={v_equal:.2%}")
