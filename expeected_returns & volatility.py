import pandas as pd
import numpy as np

def calculate_historical_metrics(file_path, asset_name,
                                 date_col_name='Price',
                                 price_col_name='Close',
                                 date_format=None,
                                 skiprows_config=[1, 2],
                                 start_date_str=None,
                                 end_date_str=None):
    """
    Calculează randamentul anual așteptat și volatilitatea anuală
    pe baza datelor istorice de preț dintr-un fișier CSV, filtrând pe un interval de date.
    """
    try:
        df = pd.read_csv(file_path, header=0, skiprows=skiprows_config)

        if df.empty:
            print(f"EROARE ({asset_name}): DataFrame-ul este gol.")
            return None

        # Conversia coloanei de dată
        df[date_col_name] = pd.to_datetime(df[date_col_name], errors='coerce')
        df = df.dropna(subset=[date_col_name])
        df = df.set_index(date_col_name).sort_index()

        # Filtrare pe interval de date
        if start_date_str:
            df = df[df.index >= pd.to_datetime(start_date_str)]
        if end_date_str:
            df = df[df.index <= pd.to_datetime(end_date_str)]

        if df.empty:
            print(f"EROARE ({asset_name}): Nu există date în intervalul specificat.")
            return None
            
        # Curățenie preț și calcul log returns
        df[price_col_name] = pd.to_numeric(df[price_col_name], errors='coerce')
        df = df.dropna(subset=[price_col_name])
        
        log_returns = np.log(df[price_col_name] / df[price_col_name].shift(1)).dropna()

        if len(log_returns) < 2:
            return None

        trading_days = 252
        mean_daily = log_returns.mean()
        annual_return = np.exp(mean_daily * trading_days) - 1
        annual_volatility = log_returns.std(ddof=0) * np.sqrt(trading_days)

        return {
            'Asset': asset_name,
            'Return': annual_return,
            'Volatility': annual_volatility,
            'Days': len(log_returns),
            'Start': df.index.min().strftime('%Y-%m-%d'),
            'End': df.index.max().strftime('%Y-%m-%d')
        }

    except Exception as e:
        print(f"EROARE ({asset_name}): {e}")
        return None

# Definirea fișierelor și numelor activelor
assets = [
    {"file": "hidroelectrica_5_years.csv", "name": "Hidroelectrica (H2O)"},
    {"file": "digi_5_years.csv", "name": "Digi Communications (DIGI)"},
    {"file": "medlife_5_years.csv", "name": "MedLife (M)"},
    {"file": "purcari_5_years.csv", "name": "Purcari Wineries (WINE)"},
    {"file": "teraplast_5_years.csv", "name": "Teraplast (TRP)"}
]

print("\n--- ANALIZA RANDAMENTELOR ȘI VOLATILITĂȚII BVB ---")
print(f"{'Activ':<30} | {'Randament':<10} | {'Volatilitate':<12} | {'Zile':<5} | {'Perioadă'}")
print("-" * 85)

results = []
for asset in assets:
    metrics = calculate_historical_metrics(asset['file'], asset['name'])
    if metrics:
        results.append(metrics)
        print(f"{metrics['Asset']:<30} | {metrics['Return']:>9.2%} | {metrics['Volatility']:>12.2%} | {metrics['Days']:<5} | {metrics['Start']} - {metrics['End']}")

print("-" * 85)
