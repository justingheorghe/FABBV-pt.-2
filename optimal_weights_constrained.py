import pandas as pd
import numpy as np
from scipy.optimize import minimize

def load_stock_returns(file_path, asset_name):
    try:
        df = pd.read_csv(file_path, header=0, skiprows=[1, 2])
        df['Date'] = pd.to_datetime(df['Price'])
        df = df.set_index('Date').sort_index()
        prices = df['Close'].astype(float)
        returns = np.log(prices / prices.shift(1))
        return returns
    except Exception as e:
        print(f"Error loading {asset_name}: {e}")
        return None

# Parameters
delta = 2.5
rf = 0.074
assets = {
    "H2O.RO": "hidroelectrica_5_years.csv",
    "DIGI.RO": "digi_5_years.csv",
    "M.RO": "medlife_5_years.csv",
    "WINE.RO": "purcari_5_years.csv",
    "TRP.RO": "teraplast_5_years.csv"
}

# 1. Load and Align Data
all_returns = pd.DataFrame()
for name, file in assets.items():
    s_returns = load_stock_returns(file, name)
    if s_returns is not None:
        all_returns[name] = s_returns

aligned_returns = all_returns.dropna()
trading_days = 252

# 2. Annualized Expected Returns (r)
# Using Black-Litterman Posterior Returns instead of historical logs
annual_r_effective = np.array([0.1070, 0.2696, 0.2507, 0.1781])

# 3. Annualized Covariance Matrix (Sigma)
sigma = aligned_returns.cov() * trading_days

# 4. Optimization Setup
n_assets = len(annual_r_effective)
ret_vec = annual_r_effective.values
cov_mat = sigma.values

def objective(w):
    # Maximize Utility: U = w'r - (delta/2) * w'Sigma*w
    # We minimize -U
    port_return = np.dot(w, ret_vec)
    port_vol = np.sqrt(np.dot(w.T, np.dot(cov_mat, w)))
    utility = port_return - (delta / 2) * (port_vol**2)
    return -utility

# Constraints: Sum of weights = 1
cons = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1})

# Bounds: No short-selling (0 <= w <= 1)
bounds = tuple((0, 1) for _ in range(n_assets))

# Initial Guess: Equal weights
init_guess = np.array([1.0 / n_assets] * n_assets)

# 5. Run Optimization
result = minimize(objective, init_guess, method='SLSQP', bounds=bounds, constraints=cons)

if result.success:
    w_opt = result.x
    w_opt_series = pd.Series(w_opt, index=annual_r_effective.index)
    
    print("\n" + "="*85)
    print(f"CONSTRAINED OPTIMAL WEIGHTS (w*) - Risk Aversion: {delta}")
    print(f"Constraints: No Short-Selling (weights >= 0), Fully Invested (Sum = 100%)")
    print("="*85)
    
    print("\nOptimal Weights (Constrained):")
    for asset, weight in w_opt_series.items():
        print(f"  {asset}: {weight:>10.2%}")
        
    print(f"\nSum of Weights: {w_opt.sum():.2%}")
    print(f"Expected Portfolio Return: {np.dot(w_opt, ret_vec):.2%}")
    port_vol = np.sqrt(np.dot(w_opt.T, np.dot(cov_mat, w_opt)))
    print(f"Expected Portfolio Volatility: {port_vol:.2%}")
    print("="*85)
else:
    print(f"Optimization failed: {result.message}")
