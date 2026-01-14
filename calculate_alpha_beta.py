import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
import os

def calculate_returns(prices):
    return np.log(prices / prices.shift(1))

def get_market_data(ticker, start_date, end_date, filename):
    print(f"Fetching data for {ticker} from {start_date} to {end_date}...")
    data = yf.download(ticker, start=start_date, end=end_date, interval="1d")
    if not data.empty:
        # Use first row as header, similar to MedLife CSV
        data.to_csv(filename)
        print(f"Data saved to {filename}")
        return data
    else:
        print(f"No data found for {ticker}")
        return None

def calculate_alpha_beta(stock_returns, market_returns):
    # Align data
    aligned_data = pd.concat([stock_returns, market_returns], axis=1).dropna()
    aligned_data.columns = ['Stock', 'Market']
    
    if len(aligned_data) < 2:
        return None, None, None, None
        
    # Beta = Cov(rs, rm) / Var(rm)
    covariance_matrix = np.cov(aligned_data['Stock'], aligned_data['Market'])
    beta = covariance_matrix[0, 1] / covariance_matrix[1, 1]
    
    # Alpha (daily) = Mean(rs) - beta * Mean(rm)
    mean_stock = aligned_data['Stock'].mean()
    mean_market = aligned_data['Market'].mean()
    alpha_daily = mean_stock - beta * mean_market
    
    # Annualize Alpha
    alpha_annual = (1 + alpha_daily)**252 - 1
    
    return alpha_daily, alpha_annual, beta, len(aligned_data)

# 1. Load MedLife Data
medlife_file = 'medlife_5_years.csv'
try:
    # Based on file view, header is at line 1, skip row 2 and 3
    df_stock = pd.read_csv(medlife_file, header=0, skiprows=[1, 2])
    # The first column is 'Price' but it actually contains dates? 
    # Let's check the CSV structure again from view_file:
    # 1: Price,Close,High,Low,Open,Volume
    # 2: Ticker,M.RO,M.RO,M.RO,M.RO,M.RO
    # 3: Date,,,,,
    # 4: 2021-01-06,2.8499999046325684,2.8499999046325684,2.6624999046325684,2.6624999046325684,152868
    
    # After skiprows=[1, 2], df_stock columns are Price, Close, High...
    # The 'Price' column actually has the DATE.
    df_stock['Date'] = pd.to_datetime(df_stock['Price'])
    df_stock = df_stock.set_index('Date').sort_index()
    
    # The 'Close' column has the prices.
    stock_prices = df_stock['Close'].astype(float)
    stock_returns = calculate_returns(stock_prices).dropna()
    
    start_date = df_stock.index.min().strftime('%Y-%m-%d')
    end_date = (df_stock.index.max() + timedelta(days=1)).strftime('%Y-%m-%d')
    
except Exception as e:
    print(f"Error loading MedLife data: {e}")
    exit()

# 2. Get Index Data
indices = {
    'BET Index': '^BETI',
    'S&P 500': '^GSPC'
}

results = []

for name, ticker in indices.items():
    filename = f"{name.lower().replace(' ', '_')}_history.csv"
    df_market = get_market_data(ticker, start_date, end_date, filename)
    
    if df_market is not None:
        # yfinance download has 'Close' column
        market_prices = df_market['Close'].astype(float)
        # Ensure it's a Series with naming
        if isinstance(market_prices, pd.DataFrame):
            market_prices = market_prices.iloc[:, 0]
            
        market_returns = calculate_returns(market_prices).dropna()
        
        alpha_d, alpha_a, beta, n = calculate_alpha_beta(stock_returns, market_returns)
        
        if beta is not None:
            results.append({
                'Market': name,
                'Beta': beta,
                'Daily Alpha': alpha_d,
                'Annual Alpha': alpha_a,
                'Days': n
            })

# 3. Print Results
print("\n" + "="*50)
print("ALPHA AND BETA CALCULATION RESULTS")
print("="*50)
for res in results:
    print(f"\nMarket: {res['Market']}")
    print(f"  Beta: {res['Beta']:.4f}")
    print(f"  Daily Alpha: {res['Daily Alpha']:.6%}")
    print(f"  Annualized Alpha: {res['Annual Alpha']:.2%}")
    print(f"  Aligned Trading Days: {res['Days']}")
print("="*50)
