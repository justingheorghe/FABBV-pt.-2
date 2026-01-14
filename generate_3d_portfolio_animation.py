
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.linear_model import LinearRegression

# =============================================================================
# 1. CONFIGURATION & DATA LOADING
# =============================================================================
BASE_DIR = os.getcwd()
ASSET_FILES = {
    "H2O": "hidroelectrica_5_years.csv",
    "DIGI": "digi_5_years.csv",
    "M": "medlife_5_years.csv",
    "WINE": "purcari_5_years.csv"
}

# Weights provided
WEIGHTS = np.array([0.36, 0.38, 0.20, 0.06])
ASSETS = ["H2O", "DIGI", "M", "WINE"]
LOOKBACK_DAYS = 650

# Provided Parameters for Theoretical Calculation
SIGMA = np.array([
    [0.018770, 0.006090, 0.004896, 0.007094],
    [0.006090, 0.048386, 0.017772, 0.009265],
    [0.004896, 0.017772, 0.073860, 0.013709],
    [0.007094, 0.009265, 0.013709, 0.064843]
])
MU_ASSETS = np.array([0.1959, 0.3174, 0.3129, 0.1995]) # Annual Expected Returns

def calculate_theoretical_metrics():
    # Portfolio Expected Return (Annual)
    port_mu_annual = np.dot(WEIGHTS, MU_ASSETS)
    
    # Portfolio Volatility (Annual)
    # sigma_p^2 = w^T * Sigma * w
    port_var_annual = np.dot(WEIGHTS.T, np.dot(SIGMA, WEIGHTS))
    port_sigma_annual = np.sqrt(port_var_annual)
    
    return port_mu_annual, port_sigma_annual

def load_data():
    data_frames = {}
    for asset, filename in ASSET_FILES.items():
        path = os.path.join(BASE_DIR, filename)
        if not os.path.exists(path):
            print(f"Error: {path} not found.")
            return None
        
        # Load with skipping rows
        df = pd.read_csv(path, skiprows=3, header=None, 
                         names=['Date', 'Close', 'High', 'Low', 'Open', 'Volume'])
        
        # Parse Date
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        df.set_index('Date', inplace=True)
        
        # Keep only Close
        data_frames[asset] = df['Close']
    
    # Combine into one DataFrame
    combined_df = pd.DataFrame(data_frames)
    combined_df.dropna(inplace=True)  # Align dates
    
    return combined_df

# =============================================================================
# 2. CALCULATIONS
# =============================================================================
def calculate_metrics(df):
    # Filter for last 650 days (or max available if less)
    if len(df) > LOOKBACK_DAYS:
        df = df.iloc[-LOOKBACK_DAYS:]
    
    # Calculate Daily Returns
    returns = df.pct_change().fillna(0)
    
    # Portfolio Weighted Return
    ordered_returns = returns[ASSETS]
    
    portfolio_daily_ret = ordered_returns.dot(WEIGHTS)
    
    # Construct Portfolio Index (Growth)
    # Start at 1.0, then scale to end at 100,000
    cum_ret = (1 + portfolio_daily_ret).cumprod()
    
    target_value = 100000
    scaling_factor = target_value / cum_ret.iloc[-1]
    portfolio_value = cum_ret * scaling_factor
    
    # Volatility (Annualized Rolling Std Dev)
    # Window = 21 days (approx 1 month)
    rolling_window = 21
    rolling_vol = portfolio_daily_ret.rolling(window=rolling_window).std() * np.sqrt(252)
    rolling_vol = rolling_vol.bfill() # Fill initial NaNs
    
    return portfolio_value, rolling_vol

def perform_regression(dates, values):
    # Linear Regression on Price vs Time
    X = np.arange(len(values)).reshape(-1, 1)
    y = values.values
    
    model = LinearRegression()
    model.fit(X, y)
    
    trend = model.predict(X)
    r2 = model.score(X, y)
    slope = model.coef_[0]
    
    return trend, slope, r2

# =============================================================================
# 3. VISUALIZATION
# =============================================================================
def create_fancy_animation(dates, values, volatilities, trend, theoretical_vol, theoretical_mu, start_val):
    # Create Figure with 2 subplots (stacked)
    # Top: 3D Plot (Time, Value, Volatility)
    # Bottom: 2D Plot (Time, Value) with Regression
    
    fig = make_subplots(
        rows=2, cols=1,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.05,
        specs=[[{"type": "scene"}], [{"type": "xy"}]],
        subplot_titles=("3D Portfolio Dynamics (Time x Value x Volatility)", "Portfolio Growth Backtest (Last 650 Days)")
    )
    
    # --- Data Prep for Animation ---
    x_data = dates
    y_data = values
    z_data = volatilities
    
    # --- 3D TRACE (Full Path) ---
    fig.add_trace(
        go.Scatter3d(
            x=x_data, y=y_data, z=z_data,
            mode='lines',
            line=dict(color='rgba(100, 100, 255, 0.5)', width=4),
            name='Realized Path'
        ),
        row=1, col=1
    )
    
    # --- 3D Theoretical Volatility Plane/Line ---
    fig.add_trace(
        go.Scatter3d(
            x=x_data, y=y_data, z=[theoretical_vol]*len(x_data),
            mode='lines',
            line=dict(color='rgba(255, 100, 100, 0.5)', width=2, dash='dash'),
            name=f'Theoretical Vol ({theoretical_vol:.1%})'
        ),
        row=1, col=1
    )

    # --- 2D TRACE (Full Path) ---
    fig.add_trace(
        go.Scatter(
            x=x_data, y=y_data,
            mode='lines',
            line=dict(color='#1f77b4', width=2),
            name='Portfolio Value'
        ),
        row=2, col=1
    )
    
    # --- 2D REGRESSION LINE ---
    fig.add_trace(
        go.Scatter(
            x=x_data, y=trend,
            mode='lines',
            line=dict(color='red', width=2, dash='dash'),
            name='Regression Trend'
        ),
        row=2, col=1
    )
    
    # --- 2D THEORETICAL GROWTH LINE ---
    days = np.arange(len(x_data))
    theo_growth = start_val * (1 + theoretical_mu/252) ** days
    
    fig.add_trace(
        go.Scatter(
            x=x_data, y=theo_growth,
            mode='lines',
            line=dict(color='green', width=2, dash='dot'),
            name=f'Expected Growth ({theoretical_mu:.1%})'
        ),
        row=2, col=1
    )
    
    # --- ANIMATION FRAMES ---
    step = 5
    frames = []
    
    # New Dynamic Traces will be added next:
    # 5. 3D Trail (Trace index 5, since 0-4 are static)
    # 6. 3D Head
    # 7. 2D Marker
    
    for k in range(1, len(x_data), step):
        frame_data = [
            # Trace 5: 3D Trail
            go.Scatter3d(
                x=x_data[:k], y=y_data[:k], z=z_data[:k],
                mode='lines', line=dict(color='#00ffcc', width=6)
            ),
            # Trace 6: 3D Head
            go.Scatter3d(
                x=[x_data[k-1]], y=[y_data[k-1]], z=[z_data[k-1]],
                mode='markers', marker=dict(color='white', size=5)
            ),
            # Trace 7: 2D Marker
            go.Scatter(
                x=[x_data[k-1]], y=[y_data[k-1]],
                mode='markers', marker=dict(color='orange', size=10)
            )
        ]
        frames.append(go.Frame(data=frame_data, traces=[5, 6, 7], name=str(k)))
        
    fig.frames = frames

    # Add the initial dynamic traces (indices 5, 6, 7)
    fig.add_trace(go.Scatter3d(x=[x_data[0]], y=[y_data[0]], z=[z_data[0]], mode='lines', line=dict(color='#00ffcc', width=6), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter3d(x=[x_data[0]], y=[y_data[0]], z=[z_data[0]], mode='markers', marker=dict(color='white', size=5), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=[x_data[0]], y=[y_data[0]], mode='markers', marker=dict(color='orange', size=10), showlegend=False), row=2, col=1)
    
    # --- LAYOUT SETTINGS ---
    fig.update_layout(
        title="3D Portfolio Implied Volatility & Backtest (H2O, DIGI, M, WINE)",
        template="plotly_dark",
        scene=dict(
            xaxis_title='Date',
            yaxis_title='Portfolio Value ($)',
            zaxis_title='Implied Volatility (Ann.)',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=0.5)
            )
        ),
        xaxis2=dict(title="Date"),
        yaxis2=dict(title="Portfolio Value ($)"),
        height=900,
        updatemenus=[{
            "buttons": [
                {
                    "args": [None, {"frame": {"duration": 20, "redraw": True},
                                    "fromcurrent": True, "transition": {"duration": 0}}],
                    "label": "Play",
                    "method": "animate"
                },
                {
                    "args": [[None], {"frame": {"duration": 0, "redraw": True},
                                      "mode": "immediate",
                                      "transition": {"duration": 0}}],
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
        }]
    )
    
    return fig

# =============================================================================
# 4. MAIN EXECUTION
# =============================================================================
def main():
    print("Loading data...")
    df = load_data()
    if df is None:
        return
        
    print("Calculating metrics...")
    p_val, p_vol = calculate_metrics(df)
    
    print("Calculating theoretical metrics...")
    theo_mu, theo_vol = calculate_theoretical_metrics()
    
    print("Performing backwards regression analysis...")
    trend, slope, r2 = perform_regression(p_val.index, p_val)
    
    print(f"Stats: Slope={slope:.2f}, R2={r2:.4f}, Theo Mu={theo_mu:.1%}, Theo Vol={theo_vol:.1%}")
    
    print("Generating 3D Animation...")
    fig = create_fancy_animation(p_val.index, p_val, p_vol, trend, theo_vol, theo_mu, p_val.iloc[0])
    
    output_file = "portfolio_3d_volatility_backtest.html"
    fig.write_html(output_file)
    print(f"Done! Saved to {output_file}")

if __name__ == "__main__":
    main()
