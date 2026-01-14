import pandas as pd
import numpy as np

def load_stock_returns(file_path, asset_name):
    try:
        # Standard parsing for these specific CSV exports
        df = pd.read_csv(file_path, header=0, skiprows=[1, 2])
        # Column 'Price' has dates in these files
        df['Date'] = pd.to_datetime(df['Price'])
        df = df.set_index('Date').sort_index()
        # Column 'Close' has prices
        prices = df['Close'].astype(float)
        returns = np.log(prices / prices.shift(1))
        return returns
    except Exception as e:
        print(f"Error loading {asset_name}: {e}")
        return None

# Files and Names
assets = {
    "H2O.RO": "hidroelectrica_5_years.csv",
    "DIGI.RO": "digi_5_years.csv",
    "M.RO": "medlife_5_years.csv",
    "WINE.RO": "purcari_5_years.csv",
    "TRP.RO": "teraplast_5_years.csv"
}

all_returns = pd.DataFrame()

for name, file in assets.items():
    s_returns = load_stock_returns(file, name)
    if s_returns is not None:
        all_returns[name] = s_returns

# Data Alignment (Drop NaNs)
aligned_returns = all_returns.dropna()

print("\n" + "="*85)
print(f"MATRICE DE CORELĂRI ȘI COVARIANȚĂ (Zile aliniate: {len(aligned_returns)})")
print(f"Perioada comună: {aligned_returns.index.min().strftime('%Y-%m-%d')} - {aligned_returns.index.max().strftime('%Y-%m-%d')}")
print("="*85)

# Correlation Matrix
corr_matrix = aligned_returns.corr()
print("\nMATRICEA DE CORELARE:")
print(corr_matrix.round(4))

# Annualized Covariance Matrix
cov_matrix_annual = aligned_returns.cov() * 252
print("\nMATRICEA DE COVARIANȚĂ (Anualizată):")
print(cov_matrix_annual.round(6))
print("="*85)
