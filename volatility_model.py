import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from arch import arch_model
from scipy.optimize import minimize
import plotly.graph_objects as go
from datetime import datetime
import os

# Configuration
ASSET_FILES = {
    "H2O": "hidroelectrica_5_years.csv",
    "DIGI": "digi_5_years.csv",
    "M": "medlife_5_years.csv",
    "WINE": "purcari_5_years.csv"
}
# Specific Weights: H2O=36%, DIGI=38%, M=20%, WINE=6%
WEIGHTS = {
    "H2O": 0.36,
    "DIGI": 0.38,
    "M": 0.20,
    "WINE": 0.06
}
BASE_DIR = "/Users/justingheorghe/Documents/Software Projects/Other/FABBV pt. 2"
HORIZONS = [1, 5, 10, 20, 60]

def load_and_prepare_portfolio_data():
    all_returns = {}
    
    for asset, filename in ASSET_FILES.items():
        path = os.path.join(BASE_DIR, filename)
        df = pd.read_csv(path, skiprows=3, header=None, 
                         names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'])
        
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        df.set_index('Date', inplace=True)
        
        # Compute log returns
        returns = np.log(df['Close'] / df['Close'].shift(1)).dropna()
        all_returns[asset] = returns * 100
    
    returns_df = pd.DataFrame(all_returns).dropna()
    
    # Compute Weighted Portfolio Returns
    portfolio_returns = sum(returns_df[asset] * WEIGHTS[asset] for asset in ASSET_FILES.keys())
    portfolio_df = pd.DataFrame({"Portfolio": portfolio_returns})
    
    print(f"Portfolio data prepared. Days: {len(portfolio_df)}")
    return portfolio_df

def fit_portfolio_garch(portfolio_df):
    print(f"Fitting GARCH(1,1) for Aggregate Portfolio...")
    model = arch_model(portfolio_df["Portfolio"], vol='Garch', p=1, q=1, dist='StudentsT')
    res = model.fit(disp='off')
    
    print("\n--- Portfolio GARCH Model Summary ---")
    print(res.summary())
    
    return res, res.conditional_volatility

def forecast_portfolio_volatility(res):
    max_h = max(HORIZONS)
    f = res.forecast(horizon=max_h, method='analytic')
    
    # Extract variance and convert to volatility
    var_forecast = f.variance.values[-1]
    vol_forecast = np.sqrt(var_forecast)
    
    forecasts = {h: vol_forecast[h-1] for h in HORIZONS}
    return pd.Series(forecasts, name="Portfolio Vol Forecast")

def plot_portfolio_conditional_volatility(cond_vol):
    plt.figure(figsize=(12, 6))
    plt.plot(cond_vol, label="Portfolio Volatility", color='#1f77b4', linewidth=1.5)
    plt.fill_between(cond_vol.index, 0, cond_vol, alpha=0.2, color='#1f77b4')
    plt.title("Portfolio Conditional Volatility (GARCH(1,1) - Daily %)")
    plt.xlabel("Date")
    plt.ylabel("Volatility (%)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(BASE_DIR, "portfolio_conditional_volatility.png"))
    print(f"Portfolio conditional volatility plot saved.")

def create_portfolio_3d_vol_surface(portfolio_df, current_cond_vol):
    window_size = 252 # 1 year rolling
    steps = 12
    dates = portfolio_df.index
    
    # Calculate global Z-min and Z-max for consistent scaling
    # We use historical conditional vol to get a sense of the range
    z_min = floor_to_step(current_cond_vol.min(), 0.1)
    z_max = ceil_to_step(current_cond_vol.max() * 1.5, 0.5) # Allow room for forecasts
    
    frames = []
    
    # We'll use a "ribbon" approach: 2 rows of the same forecast
    # This ensures Plotly Surface has width to render
    entities = ["Portfolio Boundary A", "Portfolio Boundary B"]
    
    for i in range(steps):
        end_idx = len(portfolio_df) - (steps - 1 - i) * 21
        start_idx = end_idx - window_size
        if start_idx < 0: continue
        
        window_returns = portfolio_df.iloc[start_idx:end_idx]
        current_date = dates[end_idx-1].strftime('%Y-%m')
        
        m = arch_model(window_returns["Portfolio"], vol='Garch', p=1, q=1, dist='StudentsT')
        r = m.fit(disp='off')
        f = r.forecast(horizon=max(HORIZONS), method='analytic')
        v = np.sqrt(f.variance.values[-1])
        
        # Duplicate row to make it a 2xH surface (ribbon)
        row = [v[h-1] for h in HORIZONS]
        z_data = np.array([row, row]) 
        
        frames.append(go.Frame(
            data=[go.Surface(z=z_data, x=HORIZONS, y=entities, 
                             colorscale='Plasma', cmin=z_min, cmax=z_max)],
            name=current_date
        ))
    
    fig = go.Figure(
        data=[frames[0].data[0]],
        frames=frames
    )
    
    fig.update_layout(
        title="Portfolio Volatility Term Structure Evolution (Animated)",
        scene=dict(
            xaxis_title="Forecast Horizon (Days)",
            yaxis=dict(title="Aggregate Portfolio", tickvals=[]), # Hide entity ticks
            zaxis=dict(title="Volatility (%)", range=[z_min, z_max]),
            aspectratio=dict(x=1, y=0.3, z=0.7) # Make it look like a floating ribbon
        ),
        updatemenus=[{
            "type": "buttons",
            "showactive": False,
            "buttons": [{
                "label": "Play",
                "method": "animate",
                "args": [None, {"frame": {"duration": 500, "redraw": True}, "fromcurrent": True}]
            }, {
                "label": "Pause",
                "method": "animate",
                "args": [[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate", "transition": {"duration": 0}}]
            }]
        }],
        sliders=[{
            "active": 0,
            "steps": [{"label": f.name, "method": "animate", "args": [[f.name], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate"}]} for f in frames]
        }]
    )
    
    fig.write_html(os.path.join(BASE_DIR, "portfolio_volatility_surface.html"))
    print("Portfolio 3D Volatility Surface saved as portfolio_volatility_surface.html")

def floor_to_step(x, step):
    return np.floor(x / step) * step

def ceil_to_step(x, step):
    return np.ceil(x / step) * step


if __name__ == "__main__":
    # Step 1: Portfolio Data
    portfolio_df = load_and_prepare_portfolio_data()
    
    # Step 2: Fit Portfolio GARCH
    res, cond_vol = fit_portfolio_garch(portfolio_df)
    
    # Step 3: Forecast
    vol_forecasts = forecast_portfolio_volatility(res)
    print("\nPortfolio Volatility Forecasts (%):")
    print(vol_forecasts)
    
    # Step 4: Visualization
    plot_portfolio_conditional_volatility(cond_vol)
    create_portfolio_3d_vol_surface(portfolio_df, cond_vol)

