import pandas as pd
import numpy as np

# =========================
# USER INPUTS
# =========================
# Adapted to correct file path and initial prompt details
csv_path = "BET Historical Data.csv" 
Rf_annual = 0.0415             # 4.15% annual risk-free rate as per request
frequency = "daily"             # The data is daily

# =========================
# LOAD DATA
# =========================
# Handling BET Historical Data.csv format (Price contains commas)
df = pd.read_csv(csv_path)

# Cleaning logic for specific BET CSV structure
df["date"] = pd.to_datetime(df["Date"])
df["close"] = df["Price"].str.replace(",", "").astype(float)

df = df.sort_values("date")

# =========================
# COMPUTE RETURNS
# =========================
df["return"] = df["close"].pct_change()
df = df.dropna()

# =========================
# CONVERT RISK-FREE RATE
# =========================
if frequency == "daily":
    Rf = Rf_annual / 252
elif frequency == "weekly":
    Rf = Rf_annual / 52
elif frequency == "monthly":
    Rf = Rf_annual / 12
else:
    raise ValueError("Invalid frequency")

# =========================
# EXCESS RETURNS
# =========================
df["excess_return"] = df["return"] - Rf

# =========================
# ESTIMATE MEAN & VARIANCE
# =========================
mean_excess_return = df["excess_return"].mean()
var_excess_return = df["excess_return"].var()

# =========================
# COMPUTE LAMBDA
# =========================
# Formula from user snippet: lambda = mean / var
# NOTE: Grinold and Kahn use lambda = mean / (2 * var)
lambda_value = mean_excess_return / var_excess_return

# =========================
# OUTPUT
# =========================
print(f"Data Frequency: {frequency}")
print(f"Annual Rf: {Rf_annual:.2%}")
print("-" * 30)
print("Mean Excess Return (Daily):", f"{mean_excess_return:.6%}")
print("Variance Excess Return (Daily):", f"{var_excess_return:.8f}")
print("-" * 30)
print("Estimated Risk Aversion (λ):", f"{lambda_value:.4f}")
print("-" * 30)
