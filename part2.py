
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
                # Robust read finding the 'Date' header
                with open(filename, 'r') as f:
                    lines = f.readlines()
                
                header_row = 0
                for i, line in enumerate(lines[:20]):
                    if 'Date' in line:
                        header_row = i
                        break
                
                df = pd.read_csv(filename, header=header_row)
                
                # Normalize column names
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
                
                # Convert Date
                df['Date'] = pd.to_datetime(df['Date'])
                
                # Clean numeric (handle '1,234.56')
                if df[ticker].dtype == object:
                    df[ticker] = df[ticker].astype(str).str.replace(',', '').astype(float)
                
                df = df.set_index('Date')
                # Remove duplicates
                df = df[~df.index.duplicated(keep='first')]
                
                dfs.append(df)
                print(f"Loaded {ticker}: {len(df)} rows")
            except Exception as e:
                print(f"Error loading {ticker}: {e}")
        else:
            print(f"File not found: {filename}")

    if not dfs:
        raise ValueError("No data loaded!")

    # Combine
    prices = pd.concat(dfs, axis=1).sort_index()
    
    # Forward fill missing prices (holidays etc)
    prices = prices.ffill()
    
    return prices
