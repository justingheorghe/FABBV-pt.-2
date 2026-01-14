import json
import os
import numpy as np
import pandas as pd
import datetime

def load_and_process_data():
    files = {
        'DIGI': 'digi_5_years.csv',
        'M': 'medlife_5_years.csv',
        'WINE': 'purcari_5_years.csv',
        'H2O': 'hidroelectrica_5_years.csv',
        'TRP': 'teraplast_5_years.csv'
    }
    
    dfs = []
    print("Loading CSV data...")
    for ticker, filename in files.items():
        if os.path.exists(filename):
            try:
                # Find header row
                with open(filename, 'r') as f:
                    lines = f.readlines()
                header_row = 0
                for i, line in enumerate(lines[:20]):
                    if 'Date' in line:
                        header_row = i
                        break
                
                df = pd.read_csv(filename, header=header_row)
                col_map = {c: c.strip() for c in df.columns}
                df = df.rename(columns=col_map)
                
                val_col = None
                for c in ['Close', 'Price', 'Adj Close']:
                    if c in df.columns:
                        val_col = c
                        break
                if not val_col:
                    print(f"Warning: No Close/Price in {filename}")
                    continue
                
                df = df[['Date', val_col]].copy()
                df.columns = ['Date', ticker]
                df['Date'] = pd.to_datetime(df['Date'])
                
                if df[ticker].dtype == object:
                    df[ticker] = df[ticker].astype(str).str.replace(',', '').astype(float)
                
                df = df.set_index('Date')
                # Remove duplicates
                df = df[~df.index.duplicated(keep='first')]
                dfs.append(df)
                print(f"Loaded {ticker}: {len(df)} rows")
            except Exception as e:
                print(f"Error {ticker}: {e}")
        else:
            print(f"File not found: {filename}")

    if not dfs: raise ValueError("No data loaded")
    
    # Combine and sort
    prices = pd.concat(dfs, axis=1).sort_index()
    # Forward fill gaps
    prices = prices.ffill()
    return prices

def calculate_fragility(returns, window=60):
    # Benchmark: Equal Weight of available assets
    benchmark_ret = returns.mean(axis=1).fillna(0)
    
    ac1 = benchmark_ret.rolling(window).apply(lambda x: x.autocorr(lag=1), raw=False).fillna(0)
    vol = benchmark_ret.rolling(window).std().fillna(0)
    
    # Rank (0 to 1)
    ac1_rank = ac1.rank(pct=True)
    vol_rank = vol.rank(pct=True)
    
    fragility = (ac1_rank * 0.7) + (vol_rank * 0.3)
    return fragility

def run_simulation():
    prices = load_and_process_data()
    returns = prices.pct_change().fillna(0)
    dates = returns.index
    
    print("Calculating Fragility...")
    fragility = calculate_fragility(returns)
    
    target_weights = {'DIGI': 0.40, 'M': 0.28, 'WINE': 0.16, 'H2O': 0.16}
    assets_in_strat = ['DIGI', 'M', 'WINE', 'H2O']
    
    # Ensure columns exist
    for a in assets_in_strat:
        if a not in returns.columns: returns[a] = 0.0
            
    initial_capital = 100000.0
    novus_equity = [initial_capital]
    buyhold_equity = [initial_capital]
    leverage_history = []
    weights_history = []
    
    current_novus = initial_capital
    current_bh = initial_capital
    
    print("Running Backtest...")
    for i in range(1, len(dates)):
        # Yesterday's fragility
        f_score = fragility.iloc[i-1]
        shield_active = f_score > 0.8
        
        current_weights = {}
        if shield_active:
            lev = 0.0
            for a in assets_in_strat: current_weights[a] = 0.0
        else:
            lev = 1.0
            valid_assets = [a for a in assets_in_strat if not np.isnan(prices[a].iloc[i])]
            total_target = sum([target_weights.get(a, 0) for a in valid_assets])
            
            if total_target > 0:
                for a in assets_in_strat:
                    if a in valid_assets:
                        current_weights[a] = target_weights[a] / total_target
                    else:
                        current_weights[a] = 0.0
            else:
                for a in assets_in_strat: current_weights[a] = 0.0
        
        weights_history.append(current_weights)
        leverage_history.append(lev)
        
        # Strategy Return
        today_rets = returns.iloc[i]
        strat_ret = sum([current_weights.get(a, 0) * today_rets.get(a, 0) for a in assets_in_strat])
        current_novus *= (1 + strat_ret)
        novus_equity.append(current_novus)
        
        # B&H Return (Equal Weight)
        valid_assets_bh = [a for a in assets_in_strat if not np.isnan(prices[a].iloc[i])]
        if valid_assets_bh:
            w_bh = 1.0 / len(valid_assets_bh)
            bh_ret = sum([w_bh * today_rets.get(a, 0) for a in valid_assets_bh])
        else:
            bh_ret = 0.0
        current_bh *= (1 + bh_ret)
        buyhold_equity.append(current_bh)
        
    # Pad i=0
    weights_history.insert(0, weights_history[0] if weights_history else {})
    leverage_history.insert(0, leverage_history[0] if leverage_history else 1.0)
    
    print("Generating Surfaces...")
    surfaces = []
    particles = []
    
    x_grid = np.linspace(-2, 2, 30)
    y_grid = np.linspace(-2, 2, 30)
    X, Y = np.meshgrid(x_grid, y_grid)
    
    for i in range(len(dates)):
        f = fragility.iloc[i]
        k = 2.0 * (1.0 - f) + 0.1
        Z = k * (X**2 + Y**2)
        surfaces.append(np.round(Z, 2).tolist())
        
        scale = 0.5 + (f * 1.5)
        px = np.clip(np.random.normal(0, scale * 0.5), -1.8, 1.8)
        py = np.clip(np.random.normal(0, scale * 0.5), -1.8, 1.8)
        pz = k * (px**2 + py**2)
        particles.append({"x": px, "y": py, "z": pz})
        
    output = {
        "metadata": {
            "asset_names": assets_in_strat,
            "initial_capital": initial_capital,
            "x_grid": x_grid.tolist(),
            "y_grid": y_grid.tolist()
        },
        "returns": {
            "dates": dates.strftime('%Y-%m-%d').tolist(),
            "portfolio": [],
            "assets": {col: returns[col].tolist() for col in returns.columns},
            "equity": {
                "novus": novus_equity,
                "buyHold": buyhold_equity,
                "leverage": leverage_history,
                "weights": weights_history
            }
        },
        "fragility": fragility.tolist(),
        "surfaces": surfaces,
        "particles": particles
    }
    
    out_path = os.path.join("Dashboard", "public", "simulation_data.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(output, f)
    print(f"Exported to {out_path}")

if __name__ == "__main__":
    run_simulation()
