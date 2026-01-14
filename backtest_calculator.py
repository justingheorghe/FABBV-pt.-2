import pandas as pd
import numpy as np
import json
import os
from arch import arch_model

# Configuration
FILES = {
    "H2O.RO": "hidroelectrica_5_years.csv",
    "DIGI.RO": "digi_5_years.csv",
    "M.RO": "medlife_5_years.csv",
    "WINE.RO": "purcari_5_years.csv"
}

# Strategy Parameters (Step 7 & 8)
START_DATE = "2024-01-01" 
TARGET_VOL = 0.15  # Step 8: sigma*
LAMBDA = 0.1       # Step 7: smoothing factor
LOOKBACK_GARCH = 252 # History for GARCH
MIN_OBS = 30       # Min observations to attempt GARCH
CORR_WINDOW = 60    # Step 4: Window for Rt

def load_and_clean(ticker, filename):
    # CSV has 3 rows of headers. We want the Data column (0) and Close column (1).
    df = pd.read_csv(filename, skiprows=3, names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'])
    df['Date'] = pd.to_datetime(df['Date'])
    df = df[['Date', 'Close']]
    df = df.sort_values('Date').reset_index(drop=True)
    df[ticker] = df['Close']
    return df[['Date', ticker]]

def get_garch_forecast(returns):
    """
    Step 3: Model how volatility evolves (asymmetric GARCH - GJR-GARCH)
    sigma_i,t^2 = omega + alpha*eps_{i,t-1}^2 + gamma*eps_{i,t-1}^2*I(eps<0) + beta*sigma_{i,t-1}^2
    """
    if len(returns) < MIN_OBS:
        # Fallback to simple variance if not enough data
        var = returns.var()
        z = returns / np.sqrt(var) if var > 0 else returns
        return var, z

    try:
        # GJR-GARCH(1,1,1) matches Step 3
        model = arch_model(returns, vol='Garch', p=1, q=1, o=1, dist='normal', rescale=True)
        res = model.fit(disp='off', show_warning=False)
        
        # Step 5: Forecast next-period risk
        scale = res.scale
        forecast = res.forecast(horizon=1)
        forecasted_var = forecast.variance.values[-1, 0] / (scale**2)
        
        # Step 2: Standardized shocks (zt)
        std_resid = res.resid / res.conditional_volatility
        return forecasted_var, std_resid
    except:
        # Fallback to simple variance if GARCH fails
        var = returns.var()
        z = returns / np.sqrt(var) if var > 0 else returns
        return var, z

def main():
    print("Loading data and preparing returns (Step 1)...")
    dfs = []
    for ticker, filename in FILES.items():
        if os.path.exists(filename):
            df = load_and_clean(ticker, filename)
            dfs.append(df.set_index('Date'))
    
    if not dfs:
        print("No data files found.")
        return

    # Merge all assets on Date
    portfolio_df = pd.concat(dfs, axis=1, join='outer')
    portfolio_df = portfolio_df.sort_index()
    
    # Step 1: rt = mu + epsilon_t (using simple returns, mu assumed 0)
    returns_df = portfolio_df.pct_change().fillna(0)
    
    tickers = list(portfolio_df.columns)
    n_assets = len(tickers)
    
    # Find start index
    start_idx = returns_df.index.get_indexer([pd.to_datetime(START_DATE)], method='bfill')[0]
    if start_idx < MIN_OBS:
        start_idx = MIN_OBS
        
    print(f"Starting GARCH Backtest from {returns_df.index[start_idx]}...")
    
    results = []
    prev_weights = np.array([1.0 / n_assets] * n_assets)
    cum_return = 0
    
    for i in range(start_idx, len(returns_df)):
        current_date = returns_df.index[i]
        hist_returns = returns_df.iloc[max(0, i-LOOKBACK_GARCH):i]
        
        # Step 3: Asymmetric GARCH forecasts
        forecasted_vars = []
        std_resids = []
        for ticker in tickers:
            var, z = get_garch_forecast(hist_returns[ticker])
            forecasted_vars.append(var)
            std_resids.append(z)
            
        # Step 4: Build risk picture
        sigmas = np.sqrt(forecasted_vars)
        Dt = np.diag(sigmas)
        
        std_resids_df = pd.concat(std_resids, axis=1)
        Rt = std_resids_df.tail(CORR_WINDOW).corr().fillna(0).values
        # Ensure diagonal is 1
        for j in range(n_assets):
            Rt[j, j] = 1.0
        Rt = Rt + np.eye(n_assets) * 1e-6
        
        Sigma_next = Dt @ Rt @ Dt
        
        # Step 6: GMV Weights (Dynamic Asset Selection)
        # Check which assets are "active" (listed)
        # An asset is active if it has significant variance
        active_mask = (np.diag(Sigma_next) > 1e-7)
        active_indices = np.where(active_mask)[0]
        
        target_weights = np.zeros(n_assets)
        if len(active_indices) > 0:
            try:
                sub_sigma = Sigma_next[np.ix_(active_indices, active_indices)]
                inv_sub = np.linalg.inv(sub_sigma)
                ones = np.ones(len(active_indices))
                w_active = (inv_sub @ ones) / (ones.T @ inv_sub @ ones)
                w_active = np.clip(w_active, 0, 1)
                w_active /= np.sum(w_active)
                target_weights[active_indices] = w_active
            except:
                target_weights[active_indices] = 1.0 / len(active_indices)
        else:
            target_weights = np.array([1.0 / n_assets] * n_assets)
            
        # Step 7: Weight Smoothing
        weights = (1 - LAMBDA) * prev_weights + LAMBDA * target_weights
        
        # Step 8: Volatility Targeting
        port_vol_forecast = np.sqrt(weights.T @ Sigma_next @ weights) * np.sqrt(252)
        
        scale_factor = TARGET_VOL / port_vol_forecast if port_vol_forecast > 1e-6 else 1.0
        scale_factor = min(scale_factor, 1.5)
        final_weights = weights * scale_factor
        
        # Calculate performance
        daily_asset_returns = returns_df.iloc[i][tickers].values
        portfolio_return = np.sum(final_weights * daily_asset_returns)
        
        cum_return = (1 + cum_return) * (1 + portfolio_return) - 1
        
        results.append({
            "date": current_date.strftime('%Y-%m-%d'),
            "cum_return": float(cum_return),
            "volatility": float(port_vol_forecast),
            "daily_return": float(portfolio_return)
        })
        
        prev_weights = weights 
        
        if i % 50 == 0:
            print(f"Progress: {current_date.date()} | Return: {cum_return:.2%}")

    with open("backtest_data.json", 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"Backtest complete. Saved to backtest_data.json")

if __name__ == "__main__":
    main()
