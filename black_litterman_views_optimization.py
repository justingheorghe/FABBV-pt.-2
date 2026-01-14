import numpy as np
import pandas as pd
from scipy.optimize import minimize

# =============================================================================
# 1. SETUP & INPUT DATA
# =============================================================================
assets = ["H2O.RO", "DIGI.RO", "M.RO", "WINE.RO"]
n_assets = len(assets)

# Covariance Matrix (Sigma) - Provided in previous context
sigma_data = np.array([
    [0.018770, 0.006090, 0.004896, 0.007094], # H2O.RO
    [0.006090, 0.048386, 0.017772, 0.009265], # DIGI.RO
    [0.004896, 0.017772, 0.073860, 0.013709], # M.RO
    [0.007094, 0.009265, 0.013709, 0.064843]  # WINE.RO
])
Sigma = pd.DataFrame(sigma_data, index=assets, columns=assets)

# Parameters
rf = 0.074  # Risk-free rate
lambda_risk = 5.5986
tau = 0.02  # Scaling factor for prior uncertainty

# Prior Returns (Historical Arithmetic Mean)
# We treat these as the starting point (Prior) before applying views
# H2O: 12.19%, DIGI: 30.54%, M: 31.29%, WINE: 16.95%
pi_prior = np.array([0.1219, 0.3054, 0.3129, 0.1695])

# =============================================================================
# 2. BLACK-LITTERMAN VIEWS
# =============================================================================
# Views provided in the prompt:
# 1. H2O.RO: 10.50% (Confidence 85%)
# 2. DIGI.RO: 26.00% (Confidence 70%)
# 3. M.RO: 22.00% (Confidence 65%)
# 4. WINE.RO: 18.50% (Confidence 80%)

# View Vector (Q)
Q = np.array([0.1050, 0.2600, 0.2200, 0.1850])

# Pick Matrix (P) - Identity matrix since all are absolute views on single assets
P = np.identity(n_assets)

# Confidence Levels
confidences = np.array([0.85, 0.70, 0.65, 0.80])

# Construct Uncertainty Matrix (Omega) using Idzorek's method
# Reference: Idzorek, T. (2005). "A Step-by-Step Guide to the Black-Litterman Model"
# Formula: Omega_ii = tau * (P * Sigma * P')_ii * ( (1 - conf) / conf )
# This maps:
#   Confidence = 100% -> Omega = 0 (Certainty)
#   Confidence = 0%   -> Omega = Infinity (No info)
#   Confidence = 50%  -> Omega = tau * Variance (Same uncertainty as prior)

Omega_diag = []
for i in range(n_assets):
    # Variance of the view (asset variance in this case)
    view_var = np.dot(P[i], np.dot(Sigma, P[i])) 
    
    conf = confidences[i]
    if conf >= 0.999:
        omega_val = 0
    elif conf <= 0.001:
        omega_val = 1e6 # Large number representing infinity
    else:
        # Idzorek's Formula
        omega_val = tau * view_var * ((1 - conf) / conf)
        
        # Alternative (Linear scaling - if requested):
        # omega_val = tau * view_var * (1 - conf)
    
    Omega_diag.append(omega_val)

Omega = np.diag(Omega_diag)

print("="*80)
print("BLACK-LITTERMAN INPUTS & VIEWS")
print("="*80)
print(f"{'Asset':<10} | {'Prior (Hist)':<12} | {'View (Q)':<12} | {'Confidence':<10} | {'Omega (Uncert)':<15}")
print("-" * 80)
for i, asset in enumerate(assets):
    print(f"{asset:<10} | {pi_prior[i]:.2%}       | {Q[i]:.2%}       | {confidences[i]:.0%}       | {Omega[i,i]:.6f}")

# =============================================================================
# 3. CALCULATE POSTERIOR (NEW) RETURNS & COVARIANCE
# =============================================================================
# Formula: E[R] = [ (tau*Sigma)^-1 + P' * Omega^-1 * P ]^-1 * [ (tau*Sigma)^-1 * Pi + P' * Omega^-1 * Q ]

# Inverses
tau_Sigma_inv = np.linalg.inv(tau * Sigma)
Omega_inv = np.linalg.inv(Omega)

# Posterior Covariance (M inverse part of the equation)
# M = [ (tau*Sigma)^-1 + P' * Omega^-1 * P ]^-1
M = np.linalg.inv(tau_Sigma_inv + np.dot(P.T, np.dot(Omega_inv, P)))

# Posterior Mean Returns
# E[R] = M * [ (tau*Sigma)^-1 * Pi + P' * Omega^-1 * Q ]
term1 = np.dot(tau_Sigma_inv, pi_prior)
term2 = np.dot(np.dot(P.T, Omega_inv), Q)
posterior_returns = np.dot(M, term1 + term2)

# Posterior Covariance for Portfolio (Sigma_BL = Sigma + M)
# Note: Sigma represents the uncertainty of the assets, M represents the uncertainty of the estimate of means
sigma_bl = Sigma + M

print("\n" + "="*80)
print("BLACK-LITTERMAN POSTERIOR (UPDATED) RESULTS")
print("="*80)
print(f"{'Asset':<10} | {'Prior Return':<12} | {'View Return':<12} | {'BL Post. Return':<15}")
print("-" * 80)
for i, asset in enumerate(assets):
    print(f"{asset:<10} | {pi_prior[i]:.2%}       | {Q[i]:.2%}       | {posterior_returns[i]:.2%}")

# =============================================================================
# 4. IMPLIED EQUILIBRIUM RETURNS (REFERENCE)
# =============================================================================
# Pi = Lambda * Sigma * w_market
# We assume Equal Weights as a proxy for Market Weights (Neutral Baseline)
w_eq = np.array([0.25, 0.25, 0.25, 0.25])
implied_equilibrium = lambda_risk * np.dot(Sigma, w_eq)

print("\n(Reference) Implied Equilibrium Returns (Assuming Equal Weights Market):")
print(f"Formula: Pi = lambda ({lambda_risk}) * Sigma * w_mkt")
print("-" * 60)
for i, asset in enumerate(assets):
    print(f"{asset:<10}: {implied_equilibrium[i]:.2%}")

# =============================================================================
# 5. OPTIMIZATION: MAX SHARPE WITH BL RETURNS
# =============================================================================
# We maximize Sharpe using the Posterior Returns (posterior_returns) and Posterior Covariance (sigma_bl)
# Or standard Sigma? Standard practice often uses Sigma for risk, but Sigma_BL captures estimation error. 
# We'll use sigma_bl to be robust.

def neg_sharpe(weights):
    p_ret = np.dot(weights, posterior_returns)
    p_vol = np.sqrt(np.dot(weights.T, np.dot(sigma_bl, weights)))
    return - (p_ret - rf) / p_vol

# Constraints
constraints = [
    {'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0}
]
bounds = [(0.0, 0.40) for _ in assets] # Max 40% per asset

# Optimize
init_guess = [0.25] * n_assets
result = minimize(neg_sharpe, init_guess, method='SLSQP', bounds=bounds, constraints=constraints)

if result.success:
    optimal_weights = result.x
    
    # Calculate Final Portfolio Metrics
    final_ret = np.dot(optimal_weights, posterior_returns)
    final_vol = np.sqrt(np.dot(optimal_weights.T, np.dot(sigma_bl, optimal_weights)))
    final_sharpe = (final_ret - rf) / final_vol
    
    print("\n" + "="*80)
    print("NEW OPTIMAL PORTFOLIO (BASED ON BL VIEWS)")
    print("="*80)
    print("Optimization Objective: Maximize Sharpe Ratio (Posterior Returns & Risk)")
    print("Constraints: Sum=100%, Max Asset Weight=40%")
    print("-" * 80)
    print(f"{'Asset':<10} | {'New Weight':<12}")
    print("-" * 80)
    for i, asset in enumerate(assets):
        print(f"{asset:<10} | {optimal_weights[i]:.2%}")
    
    print("-" * 80)
    print(f"Expected Return (BL):   {final_ret:.2%}")
    print(f"Volatility (BL):        {final_vol:.2%}")
    print(f"Sharpe Ratio:           {final_sharpe:.4f}")
    
    # Comparison with Historical Only (for context)
    hist_ret = np.dot(optimal_weights, pi_prior)
    hist_vol = np.sqrt(np.dot(optimal_weights.T, np.dot(Sigma, optimal_weights)))
    print(f"\n(Metrics if Historical Returns materialize instead of Views):")
    print(f"Return: {hist_ret:.2%} | Vol: {hist_vol:.2%} | Sharpe: {(hist_ret-rf)/hist_vol:.4f}")
    
else:
    print("Optimization Failed")
