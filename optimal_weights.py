import pandas as pd
import numpy as np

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
rf = 0.074  # 7.40%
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
num_days = len(aligned_returns)
trading_days = 252

# 2. Calculate Annualized Expected Returns (r)
# We use the mean daily log return and convert to annualized effective return
mean_daily_log = aligned_returns.mean()
annual_r_log = mean_daily_log * trading_days
annual_r_effective = np.exp(annual_r_log) - 1

# 3. Calculate Annualized Covariance Matrix (Sigma)
sigma = aligned_returns.cov() * trading_days

# 4. Define Excess Returns Vector (Mu)
mu = annual_r_effective - rf

# 5. Calculate Optimal Weights (w*)
# Formula: w* = (delta * Sigma)^-1 * mu
try:
    sigma_inv = np.linalg.inv(delta * sigma)
    w_star = np.dot(sigma_inv, mu)
    
    # Create a Series for easier display
    w_star_series = pd.Series(w_star, index=aligned_returns.columns)
    
    print("\n" + "="*85)
    print(f"OPTIMAL WEIGHTS (w*) CALCULATION - Risk Aversion: {delta}")
    print(f"Excess Return Vector (mu) relative to rf={rf:.2%}:")
    for asset, val in mu.items():
        print(f"  {asset}: {val:.4%}")
        
    print("\nOptimal Weights (w*):")
    total_w = w_star_series.sum()
    for asset, weight in w_star_series.items():
        print(f"  {asset}: {weight:>10.4%}")
    
    print(f"\nSum of Weights: {total_w:.4%}")
    print(f"Amount in Cash (Risk-Free): {1 - total_w:.4%}")
    print("="*85)

except Exception as e:
    print(f"Error during matrix operations: {e}")

