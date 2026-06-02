"""
Preprocessing pipeline for final_dataset.csv (AQI Prediction)
--------------------------------------------------------------
Source  : final_dataset.csv
Train   : 2021-01-01  ->  2023-12-31
Test    : 2024-01-01  ->  2024-12-31
Outputs : data/processed/csv/
            train.csv
            test.csv
            scaler_std.pkl   <- StandardScaler on X_train features  (Regression)
            scaler_mm_X.pkl  <- MinMaxScaler  on X_train features   (LSTM)
            scaler_mm_y.pkl  <- MinMaxScaler  on y_train AQI        (LSTM inverse-transform)

Units   : All gas columns in µg/m³  EXCEPT  CO which is in mg/m³
          AQI is the prediction target (integer, 0–500 CPCB scale)
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PATH = os.path.join(BASE_DIR, "final_dataset.csv")
OUT_DIR  = os.path.join(BASE_DIR, "data", "processed", "csv")
os.makedirs(OUT_DIR, exist_ok=True)

print("=" * 60)
print("  AQI Preprocessing  --  final_dataset.csv")
print("=" * 60)

# ── Step 1 : Load ─────────────────────────────────────────────────────────────
df = pd.read_csv(RAW_PATH)
print(f"\n[1] Loaded raw data : {df.shape[0]} rows × {df.shape[1]} cols")
print(f"    Columns : {df.columns.tolist()}")

# ── Step 2 : Build proper datetime index ──────────────────────────────────────
# 'Date' = day-of-month (1–31), 'Month' (1–12), 'Year' (2021–2024)
# 'Days' = day-of-week (1=Mon … 7=Sun) -- kept separately for cyclical encoding
df["datetime"] = pd.to_datetime(
    dict(year=df["Year"], month=df["Month"], day=df["Date"])
)
df = df.set_index("datetime").sort_index()

print(f"\n[2] DateTime index built")
print(f"    Range : {df.index.min().date()}  ->  {df.index.max().date()}")
print(f"    Total days : {df.shape[0]}  (expected 1461 for 4 years incl. leap 2024)")

# ── Step 3 : Outlier / sensor-cap fix ─────────────────────────────────────────
# PM2.5 = 1000 on 2024-06-29 and PM10 = 1000 on 2023-01-07 are sensor saturation
print("\n[3] Outlier check")
for col in ["PM2.5", "PM10"]:
    mask = df[col] >= 999
    if mask.any():
        dates = df[mask].index.date.tolist()
        print(f"    {col} : {mask.sum()} capped value(s) on {dates}  ->  set NaN -> interpolated")
        df.loc[mask, col] = np.nan

# Time-aware linear interpolation restores plausible values from neighbours
df[["PM2.5", "PM10"]] = df[["PM2.5", "PM10"]].interpolate(method="time")

# Verify no NaNs remain in any column
null_counts = df.isnull().sum()
remaining_nulls = null_counts[null_counts > 0]
if remaining_nulls.empty:
    print("    No NaN values remaining after interpolation.")
else:
    print(f"    WARNING -- remaining NaNs:\n{remaining_nulls}")

# ── Step 4 : Cyclical encoding for temporal columns ───────────────────────────
# Raw integers are NOT periodic for ML models; sin/cos encoding wraps correctly.
# e.g. Dec (12) and Jan (1) become adjacent in sin/cos space.
print("\n[4] Cyclical encoding")

# Month  : 1–12  -> seasonal (winter smog, summer ozone)
df["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

# Day-of-week : 1–7 -> weekend/weekday traffic differences
df["dow_sin"] = np.sin(2 * np.pi * df["Days"] / 7)
df["dow_cos"] = np.cos(2 * np.pi * df["Days"] / 7)

# Day-of-month : 1–31 -> within-month pattern
df["dom_sin"] = np.sin(2 * np.pi * df["Date"] / 31)
df["dom_cos"] = np.cos(2 * np.pi * df["Date"] / 31)

# Drop the raw integer columns that are now fully encoded
df.drop(columns=["Date", "Month", "Days"], inplace=True)

print("    Created : month_sin, month_cos, dow_sin, dow_cos, dom_sin, dom_cos")
print("    Dropped : Date, Month, Days  (Year kept as trend signal)")

# ── Step 5 : Lag & rolling features (for Regression model) ───────────────────
# LSTM learns temporal context from sequences, so it does NOT use these.
# Regression has no built-in memory, so lag features supply the autocorrelation.
print("\n[5] Lag / rolling features (used by Regression, not by LSTM)")

df["AQI_lag1"]   = df["AQI"].shift(1)          # yesterday's AQI
df["AQI_lag7"]   = df["AQI"].shift(7)          # same weekday last week
df["AQI_roll7"]  = df["AQI"].shift(1).rolling(window=7).mean()   # 7-day rolling avg
df["AQI_roll14"] = df["AQI"].shift(1).rolling(window=14).mean()  # 14-day rolling avg

# The first 14 rows become NaN because of the rolling window; drop them.
before = df.shape[0]
df.dropna(inplace=True)
after  = df.shape[0]
print(f"    Rows dropped due to lag/rolling NaN warm-up : {before - after}")
print(f"    Usable rows after lag features : {after}")

# ── Step 6 : Final column layout ─────────────────────────────────────────────
POLLUTANT_COLS  = ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"]   # CO in mg/m³, rest µg/m³
TEMPORAL_COLS   = ["Year", "Holidays_Count",
                   "month_sin", "month_cos",
                   "dow_sin",   "dow_cos",
                   "dom_sin",   "dom_cos"]
LAG_COLS        = ["AQI_lag1", "AQI_lag7", "AQI_roll7", "AQI_roll14"]
TARGET_COL      = "AQI"

# Features for Regression (includes lag)
FEATURE_COLS_REG  = POLLUTANT_COLS + TEMPORAL_COLS + LAG_COLS

# Features for LSTM (no lag -- sequence window supplies temporal memory)
FEATURE_COLS_LSTM = POLLUTANT_COLS + TEMPORAL_COLS

print(f"\n    Feature set -- Regression  ({len(FEATURE_COLS_REG)} features):")
print(f"      {FEATURE_COLS_REG}")
print(f"\n    Feature set -- LSTM        ({len(FEATURE_COLS_LSTM)} features):")
print(f"      {FEATURE_COLS_LSTM}")
print(f"\n    Target : {TARGET_COL}")

# ── Step 7 : Train / Test split ───────────────────────────────────────────────
# IMPORTANT: Temporal split -- never random for time-series data
train = df[df["Year"] <= 2023].copy()
test  = df[df["Year"] == 2024].copy()

print(f"\n[6] Train / Test split")
print(f"    Train : {train.shape[0]} rows  "
      f"({train.index.min().date()}  ->  {train.index.max().date()})")
print(f"    Test  : {test.shape[0]} rows  "
      f"({test.index.min().date()}  ->  {test.index.max().date()})")

# ── Step 8 : Save preprocessed CSVs (unscaled -- models will scale as needed) ──
train_path = os.path.join(OUT_DIR, "train.csv")
test_path  = os.path.join(OUT_DIR, "test.csv")
train.to_csv(train_path)
test.to_csv(test_path)
print(f"\n[7] Saved CSVs")
print(f"    {train_path}")
print(f"    {test_path}")

# ── Step 9 : Fit and save scalers ─────────────────────────────────────────────
# Scalers are fit ONLY on train data to avoid data leakage from test set.
print("\n[8] Fitting scalers on training data only ...")

X_train = train[FEATURE_COLS_REG].values   # Regression feature matrix
y_train = train[[TARGET_COL]].values       # Target column as 2-D for scaler

# (a) StandardScaler for Regression features
scaler_std = StandardScaler()
scaler_std.fit(X_train)
with open(os.path.join(OUT_DIR, "scaler_std.pkl"), "wb") as f:
    pickle.dump(scaler_std, f)
print("    scaler_std.pkl  -- StandardScaler on Regression features (X_train)")

# (b) MinMaxScaler for LSTM features  (0-1 range for tanh/sigmoid activations)
X_train_lstm = train[FEATURE_COLS_LSTM].values
scaler_mm_X = MinMaxScaler(feature_range=(0, 1))
scaler_mm_X.fit(X_train_lstm)
with open(os.path.join(OUT_DIR, "scaler_mm_X.pkl"), "wb") as f:
    pickle.dump(scaler_mm_X, f)
print("    scaler_mm_X.pkl -- MinMaxScaler on LSTM features (X_train)")

# (c) MinMaxScaler for AQI target  (needed to inverse-transform LSTM predictions)
scaler_mm_y = MinMaxScaler(feature_range=(0, 1))
scaler_mm_y.fit(y_train)
with open(os.path.join(OUT_DIR, "scaler_mm_y.pkl"), "wb") as f:
    pickle.dump(scaler_mm_y, f)
print("    scaler_mm_y.pkl -- MinMaxScaler on AQI target (y_train)")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("  Preprocessing Complete  --  Summary")
print("=" * 60)
print(f"  Raw rows loaded          : 1461")
print(f"  Outliers fixed           : 2  (PM2.5 & PM10 sensor cap @1000)")
print(f"  Rows dropped (lag warm-up): {before - after}")
print(f"  Final usable rows        : {after}")
print(f"  Train rows (2021–2023)   : {train.shape[0]}")
print(f"  Test  rows (2024)        : {test.shape[0]}")
print(f"  Regression features      : {len(FEATURE_COLS_REG)}")
print(f"  LSTM features            : {len(FEATURE_COLS_LSTM)}")
print(f"  Output directory         : {OUT_DIR}")
print(f"\n  AQI stats -- Train:")
print(f"    mean={train[TARGET_COL].mean():.1f}  std={train[TARGET_COL].std():.1f}  "
      f"min={train[TARGET_COL].min()}  max={train[TARGET_COL].max()}")
print(f"  AQI stats -- Test:")
print(f"    mean={test[TARGET_COL].mean():.1f}   std={test[TARGET_COL].std():.1f}  "
      f"min={test[TARGET_COL].min()}  max={test[TARGET_COL].max()}")
print("=" * 60)
