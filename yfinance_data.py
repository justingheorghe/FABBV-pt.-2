import yfinance as yf
from datetime import datetime, timedelta

# Define the ticker symbol
ticker = 'DIGI.RO'

# Calculate dates for the last 5 years
end_date = datetime.today()
start_date = end_date - timedelta(days=5*365.25) # Using 365.25 to account for leap years

# Format dates as YYYY-MM-DD strings
end_date_str = end_date.strftime('%Y-%m-%d')
start_date_str = start_date.strftime('%Y-%m-%d')

# Get data for the last 5 years
print(f"Fetching data for {ticker} from {start_date_str} to {end_date_str}...")
data = yf.download(ticker, start=start_date_str, end=end_date_str, interval="1d")

# Save to CSV
output_csv_file = 'digi_5_years.csv'
if not data.empty:
    data.to_csv(output_csv_file)
    print(f"Data saved to {output_csv_file}")
else:
    print(f"No data found for {ticker} in the specified date range.")

print("Script finished.")
