import json
from itertools import product
from typing import Dict, List

import numpy as np

# =============================================================================
# Generate ALL discrete portfolios for 4 assets:
# - Weights in 5% increments (0%, 5%, ..., 40%)
# - sum(weights) = 100%
# - 0 <= w_i <= 40%
# - Compute Sharpe ratio for each
# - Output sorted JSON (descending Sharpe)
# =============================================================================

# Assets (fixed quadruplet)
assets: List[str] = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]

# Annual returns (as decimals) - Black-Litterman Posterior
mu: np.ndarray = np.array([0.1070, 0.2696, 0.2507, 0.1781])

# Risk-free rate
rf: float = 0.074

# Covariance matrix Σ (annualized, excluding TRP)
Sigma: np.ndarray = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)

# Constraints
max_weight: float = 0.40
step_size: float = 0.01
units_target: int = int(1.0 / step_size)  # 20 units (100%)
max_units_per_asset: int = int(max_weight / step_size)  # 8 units (40%)

print("Generating discrete portfolios...")
print(f"Step size: {step_size * 100:.0f}%")
print(f"Units per asset: 0-{max_units_per_asset} ({max_weight * 100:.0f}%)")
print(f"Target total units: {units_target} (100%)")

# Generate all possible unit combinations
unit_range = range(0, max_units_per_asset + 1)
portfolios: List[Dict] = []

for unit_tuple in product(unit_range, repeat=len(assets)):
    if sum(unit_tuple) == units_target:
        weights = np.array(unit_tuple) * step_size

        # Portfolio metrics
        port_return = float(np.dot(weights, mu))
        port_var = float(np.dot(weights.T, np.dot(Sigma, weights)))
        port_vol = np.sqrt(max(port_var, 0.0))
        port_sharpe = (port_return - rf) / port_vol if port_vol > 0 else float("-inf")

        # Portfolio dict
        port_dict = {
            **{asset: float(weight) for asset, weight in zip(assets, weights)},
            "return": port_return,
            "volatility": float(port_vol),
            "sharpe": port_sharpe,
        }
        portfolios.append(port_dict)

# Sort by Sharpe (descending)
portfolios.sort(key=lambda p: p["sharpe"], reverse=True)

# Output JSON
json_output = json.dumps(portfolios, indent=2)

print(f"\nGenerated {len(portfolios)} portfolios")
print("\nTop 5 portfolios (by Sharpe ratio):")
for i, port in enumerate(portfolios[:5], 1):
    weights_pct = {
        k: f"{v * 100:.0f}%" for k, v in {k: port[k] for k in assets}.items()
    }
    print(f"{i}. Sharpe: {port['sharpe']:.4f} | Weights: {weights_pct}")
    print(f"   Return: {port['return']:.2%} | Vol: {port['volatility']:.2%}")

# Save to JSON file
output_file = "discrete_portfolios.json"
with open(output_file, "w") as f:
    json.dump(portfolios, f, indent=2)

print(f"\nFull results saved to: {output_file}")
print("JSON structure:")
print("- Each entry: asset weights + 'return', 'volatility', 'sharpe'")
print("- Sorted descending by Sharpe ratio")
print("- Ready for loading/analysis")
