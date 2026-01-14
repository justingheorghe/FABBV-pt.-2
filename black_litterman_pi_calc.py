import numpy as np
import pandas as pd

print("=" * 80)
print("BLACK-LITTERMAN IMPLIED EQUILIBRIUM RETURNS (Π = λ Σ w)")
print("=" * 80)

assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
lambda_risk_aversion = 5.5986

Sigma = np.array(
    [
        [0.018770, 0.006090, 0.004896, 0.007094],
        [0.006090, 0.048386, 0.017772, 0.009265],
        [0.004896, 0.017772, 0.073860, 0.013709],
        [0.007094, 0.009265, 0.013709, 0.064843],
    ]
)

w_opt = np.array([0.1605, 0.4000, 0.2770, 0.1626])
historical_returns = np.array([0.1219, 0.3054, 0.3129, 0.1695])
rf = 0.074
historical_excess = historical_returns - rf

implied_returns = lambda_risk_aversion * Sigma @ w_opt

df = pd.DataFrame(
    {
        "Asset": assets,
        "Optimal Weight": w_opt,
        "Historical Excess Return": historical_excess,
        "Implied BL Return (Π)": implied_returns,
    }
)

df["Historical Excess %"] = df["Historical Excess Return"] * 100
df["Implied BL %"] = df["Implied BL Return (Π)"] * 100
df["Weight %"] = df["Optimal Weight"] * 100

print(
    df[["Asset", "Weight %", "Historical Excess %", "Implied BL %"]]
    .round(2)
    .to_string(index=False)
)

port_return_hist = np.dot(w_opt, historical_returns)
port_excess_hist = port_return_hist - rf
port_vol = np.sqrt(np.dot(w_opt.T, np.dot(Sigma, w_opt)))
port_sharpe_hist = port_excess_hist / port_vol

port_return_implied = np.dot(w_opt, implied_returns + rf)
port_sharpe_implied = np.dot(w_opt, implied_returns) / port_vol

print("\n" + "=" * 80)
print("PORTFOLIO SUMMARY")
print("=" * 80)
print(f"Portfolio Expected Return (Historical):  {port_return_hist:.2%}")
print(f"Portfolio Volatility:                   {port_vol:.2%}")
print(f"Portfolio Sharpe (Historical):          {port_sharpe_hist:.3f}")
print(f"Portfolio Implied Return (BL):          {port_return_implied:.2%}")
print(f"Portfolio Sharpe (Implied):             {port_sharpe_implied:.3f}")
print("\nInterpretation:")
print(
    "- Implied BL returns are the excess returns that would justify the optimal weights."
)
print("- If historical returns > implied, the asset is undervalued (buy signal).")
print("- If historical < implied, the asset appears overvalued (sell signal).")
print("=" * 80)
