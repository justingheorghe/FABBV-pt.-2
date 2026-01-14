import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# --- Configuration & Constants ---
ASSETS = {
    'DIGI': 'digi_5_years.csv',
    'M': 'medlife_5_years.csv',
    'WINE': 'purcari_5_years.csv',
    'H2O': 'hidroelectrica_5_years.csv',
    'TRP': 'teraplast_5_years.csv'
}

STRATEGY_WEIGHTS = {
    'DIGI': 0.40,
    'M': 0.28,
    'WINE': 0.16,
    'H2O': 0.16
}

INITIAL_CAPITAL = 100000.0
WINDOW = 60
FRAGILITY_THRESHOLD = 0.8
ANIMATION_STEP = 10

def load_data():
    price_dfs = []
    print("Loading asset data...")
    for ticker, path in ASSETS.items():
        if os.path.exists(path):
            # Based on file inspection: 
            # Row 0: Column names (Price, Close, High, Low, Open, Volume)
            # Row 1: Ticker metadata
            # Row 2: Date,,,,, 
            # Row 3 onwards: Data
            try:
                # Read with no header first to find Date column and data
                df = pd.read_csv(path, skiprows=3, header=None)
                # First column is Date, second is Price (Close/Adj Close)
                df = df[[0, 1]].copy()
                df.columns = ['Date', ticker]
                df['Date'] = pd.to_datetime(df['Date'])
                df = df.set_index('Date')
                # Remove duplicates and sort
                df = df[~df.index.duplicated(keep='first')]
                price_dfs.append(df)
            except Exception as e:
                print(f"Error loading {ticker}: {e}")
        else:
            print(f"Warning: {path} not found.")

    if not price_dfs:
        raise ValueError("No data could be loaded.")

    combined_prices = pd.concat(price_dfs, axis=1).sort_index()
    combined_prices = combined_prices.ffill() # Don't dropna to allow longer backtest
    print(f"Synchronized data: {len(combined_prices)} rows from {combined_prices.index.min().date()} to {combined_prices.index.max().date()}")
    return combined_prices

def calculate_metrics(prices):
    returns = prices.pct_change().fillna(0)
    
    # Strategy portfolio (equal weight for volatility calculation)
    # We use all available assets to calculate the "market" fragility
    benchmark_rets = returns.mean(axis=1)
    
    # Lag-1 Autocorrelation (AC1)
    ac1 = benchmark_rets.rolling(WINDOW).apply(lambda x: x.autocorr(lag=1), raw=False).fillna(0)
    # Rolling Volatility
    vol = benchmark_rets.rolling(WINDOW).std().fillna(0)
    
    # Normalization (Percentile Rank)
    ac1_rank = ac1.rank(pct=True)
    vol_rank = vol.rank(pct=True)
    
    # Fragility Score
    fragility = (ac1_rank * 0.7) + (vol_rank * 0.3)
    
    return returns, fragility

def run_backtest(prices, returns, fragility):
    dates = returns.index
    n = len(dates)
    
    strat_equity = np.zeros(n)
    bh_equity = np.zeros(n)
    
    strat_equity[0] = INITIAL_CAPITAL
    bh_equity[0] = INITIAL_CAPITAL
    
    shield_status = []
    
    # Assets for Buy & Hold: TRP.RO, WINE.RO, DIGI.RO, H2O.RO
    bh_assets = ['TRP', 'WINE', 'DIGI', 'H2O']
    bh_assets = [a for a in bh_assets if a in returns.columns]
    
    # Pre-calculate active assets in strategy
    strat_assets = [a for a in STRATEGY_WEIGHTS.keys() if a in returns.columns]
    
    for i in range(1, n):
        # 1. Buy & Hold (Equal Weight of active assets)
        available_bh = [a for a in bh_assets if not pd.isna(prices.iloc[i][a])]
        if available_bh:
            bh_ret = returns.iloc[i][available_bh].mean()
        else:
            bh_ret = 0.0
        bh_equity[i] = bh_equity[i-1] * (1 + bh_ret)
        
        # 2. Shield Strategy
        f_score = fragility.iloc[i-1] # Lookback one day
        if f_score > FRAGILITY_THRESHOLD:
            # SHIELD ACTIVE: 100% Cash
            strat_ret = 0.0
            shield_status.append(True)
        else:
            # STABLE: Target Weights (Re-normalized for available assets)
            available_strat = [a for a in strat_assets if not pd.isna(prices.iloc[i][a])]
            if available_strat:
                strat_ret = 0.0
                total_w = sum(STRATEGY_WEIGHTS[a] for a in available_strat)
                for a in available_strat:
                    w = STRATEGY_WEIGHTS[a] / total_w
                    strat_ret += w * returns.iloc[i][a]
            else:
                strat_ret = 0.0
            shield_status.append(False)
        
        strat_equity[i] = strat_equity[i-1] * (1 + strat_ret)

    # Pad status
    shield_status = [False] + shield_status
    
    return strat_equity, bh_equity, shield_status

def create_dashboard(dates, strat_equity, bh_equity, fragility, shield_status):
    print("Generating Dashboard...")
    
    # Subplot setup
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.6, 0.4],
        specs=[[{'type': 'scene'}], [{'type': 'xy'}]],
        subplot_titles=("3D Potential Well (Regime Stability)", "Portfolio Equity Performance")
    )

    # Grid for potential well
    x = np.linspace(-2, 2, 30)
    y = np.linspace(-2, 2, 30)
    X, Y = np.meshgrid(x, y)
    
    # Filter indices for animation
    frame_indices = list(range(WINDOW, len(dates), ANIMATION_STEP))
    if frame_indices[-1] != len(dates) - 1:
        frame_indices.append(len(dates) - 1)

    frames = []
    for idx in frame_indices:
        f = fragility.iloc[idx]
        k = 2.0 * (1.1 - f) # Stiffness: High when fragility is low
        Z = k * (X**2 + Y**2)
        
        # "Red X" (particle) position
        # Jiggle based on volatility (approximate from fragility)
        jitter = f * 1.5
        px = np.clip(np.random.normal(0, jitter), -1.8, 1.8)
        py = np.clip(np.random.normal(0, jitter), -1.8, 1.8)
        pz = k * (px**2 + py**2) + 0.5 # Slightly above surface
        
        # Shield Active Indicator
        shield_active = shield_status[idx]
        shield_text = "🛡️ SHIELD ACTIVE (CASH)" if shield_active else "STABLE (OPTIMIZED WEIGHTS)"
        color = "red" if shield_active else "cyan"

        frame = go.Frame(
            data=[
                # Surface (Index 0)
                go.Surface(z=Z, x=x, y=y, colorscale='Viridis', opacity=0.8, showscale=False),
                # Particle (Index 1)
                go.Scatter3d(x=[px], y=[py], z=[pz], mode='markers', marker=dict(size=10, color='red', symbol='x')),
                # Equity Strategy (Index 2)
                go.Scatter(x=dates[:idx+1], y=strat_equity[:idx+1], mode='lines', line=dict(color='#00d1ff', width=3)),
                # Equity B&H (Index 3)
                go.Scatter(x=dates[:idx+1], y=bh_equity[:idx+1], mode='lines', line=dict(color='#ff4b4b', width=2, dash='dot'))
            ],
            name=str(dates[idx].date()),
            layout=go.Layout(
                annotations=[
                    dict(
                        xref="paper", yref="paper",
                        x=0.5, y=0.45,
                        text=f"<b>{shield_text}</b><br>Fragility: {f:.2f}",
                        showarrow=False, font=dict(size=14, color=color)
                    )
                ]
            )
        )
        frames.append(frame)

    # Initial Data Traces
    f0 = fragility.iloc[frame_indices[0]]
    k0 = 2.0 * (1.1 - f0)
    Z0 = k0 * (X**2 + Y**2)
    
    # 3D Well
    fig.add_trace(go.Surface(z=Z0, x=x, y=y, colorscale='Viridis', opacity=0.8, showscale=False), row=1, col=1)
    # Particle
    fig.add_trace(go.Scatter3d(x=[0], y=[0], z=[0], mode='markers', marker=dict(size=10, color='red', symbol='x'), name='Current State'), row=1, col=1)
    
    # 2D Performance
    fig.add_trace(go.Scatter(x=dates[:frame_indices[0]], y=strat_equity[:frame_indices[0]], name='Shield Strategy', line=dict(color='#00d1ff', width=3)), row=2, col=1)
    fig.add_trace(go.Scatter(x=dates[:frame_indices[0]], y=bh_equity[:frame_indices[0]], name='Buy & Hold (Equal Weight)', line=dict(color='#ff4b4b', width=2, dash='dot')), row=2, col=1)

    # Layout details
    fig.update_layout(
        template='plotly_dark',
        title=dict(text="Novus Shield: Potential Well Regime Switching (CSD Model)", font=dict(size=24)),
        scene=dict(
            xaxis=dict(range=[-2, 2], title="System State X"),
            yaxis=dict(range=[-2, 2], title="System State Y"),
            zaxis=dict(range=[0, 10], title="Potential Energy"),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.2))
        ),
        xaxis2=dict(title="Date"),
        yaxis2=dict(title="Equitized Value ($)", type='log'),
        margin=dict(l=0, r=0, b=0, t=100),
        height=900,
        updatemenus=[{
            "buttons": [
                {
                    "args": [None, {"frame": {"duration": 50, "redraw": True}, "fromcurrent": True}],
                    "label": "Play",
                    "method": "animate"
                },
                {
                    "args": [[None], {"frame": {"duration": 0, "redraw": True}, "mode": "immediate", "transition": {"duration": 0}}],
                    "label": "Pause",
                    "method": "animate"
                }
            ],
            "direction": "left",
            "pad": {"r": 10, "t": 87},
            "showactive": False,
            "type": "buttons",
            "x": 0.1,
            "xanchor": "right",
            "y": 0,
            "yanchor": "top"
        }],
        sliders=[{
            "active": 0,
            "yanchor": "top",
            "xanchor": "left",
            "currentvalue": {
                "font": {"size": 20},
                "prefix": "Date: ",
                "visible": True,
                "xanchor": "right"
            },
            "transition": {"duration": 300, "easing": "cubic-in-out"},
            "pad": {"b": 10, "t": 50},
            "len": 0.9,
            "x": 0.1,
            "y": 0,
            "steps": [
                {
                    "args": [[f.name], {"frame": {"duration": 300, "redraw": True}, "mode": "immediate", "transition": {"duration": 300}}],
                    "label": f.name,
                    "method": "animate"
                } for f in frames
            ]
        }]
    )

    fig.frames = frames
    
    output_path = "novus_shield_dashboard.html"
    fig.write_html(output_path)
    print(f"Dashboard saved to {output_path}")

def main():
    try:
        prices = load_data()
        returns, fragility = calculate_metrics(prices)
        strat_equity, bh_equity, shield_status = run_backtest(prices, returns, fragility)
        
        # Verify no NaNs in final equity
        if np.isnan(strat_equity).any() or np.isnan(bh_equity).any():
            print("Warning: NaNs detected in equity series. Check return calculations.")
        
        print(f"Final Strategy Value: ${strat_equity[-1]:,.2f}")
        print(f"Final Buy & Hold Value: ${bh_equity[-1]:,.2f}")
        
        create_dashboard(prices.index, strat_equity, bh_equity, fragility, shield_status)
    except Exception as e:
        print(f"FAILED: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
