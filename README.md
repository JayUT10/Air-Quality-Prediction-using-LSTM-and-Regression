# AQI Prediction — Machine Learning Project

Predicting Air Quality Index (AQI) and individual pollutant concentrations for Delhi stations using **Linear Regression** and **LSTM** models. Trained on 2021–2023 daily data, tested on the full year 2024.

---

## 1. Dataset

### Source Files

| File | Station | Rows | Period |
|---|---|---|---|
| `final_dataset.csv` | Combined / Primary | 1461 | 2021-01-01 → 2024-12-31 |
| `Cleaned_NSUT.xlsx` | NSUT Campus | 1461 | 2021-01-01 → 2024-12-31 |
| `FINAL_ITO_DATA.xlsx` | ITO Intersection | 1461 | 2021-01-01 → 2024-12-31 |

> Models in this project are trained on **`final_dataset.csv`** only.

### Columns & Units

| Column | Description | Unit |
|---|---|---|
| `Date` | Day of month (1–31) | — |
| `Month` | Month number (1–12) | — |
| `Year` | Calendar year | — |
| `Days` | Day of week (1=Mon … 7=Sun) | — |
| `Holidays_Count` | Number of public holidays that day | count |
| `PM2.5` | Fine particulate matter (≤ 2.5 µm) | **µg/m³** |
| `PM10` | Coarse particulate matter (≤ 10 µm) | **µg/m³** |
| `NO2` | Nitrogen dioxide | **µg/m³** |
| `SO2` | Sulphur dioxide | **µg/m³** |
| `CO` | Carbon monoxide | **mg/m³** ← different unit |
| `Ozone` | Ground-level ozone | **µg/m³** |
| `AQI` | Air Quality Index (CPCB scale 0–500) | index |

> **Note:** CO is in **mg/m³** while all other gas columns are in **µg/m³**.

### AQI Scale (CPCB India)

| Range | Category |
|---|---|
| 0 – 50 | Good |
| 51 – 100 | Satisfactory |
| 101 – 200 | Moderate |
| 201 – 300 | Poor |
| 301 – 400 | Very Poor |
| 401 – 500 | Severe |

### Train / Test Split

| Split | Date Range | Rows |
|---|---|---|
| **Train** | 2021-01-15 → 2023-12-31 | 1080 |
| **Test** | 2024-01-01 → 2024-12-31 | 366 |

> First 14 rows dropped during preprocessing due to rolling-window warm-up.

---

## 2. Preprocessing (`preprocessing/preprocess_csv.py`)

| Step | Action |
|---|---|
| DateTime | Combined `Date` + `Month` + `Year` → proper datetime index |
| Outlier fix | PM2.5 = 1000 (2024-06-29) and PM10 = 1000 (2023-01-07) replaced by time-interpolation |
| Cyclical encoding | `Month`, `Days`, `Date` → `sin/cos` pairs (month_sin/cos, dow_sin/cos, dom_sin/cos) |
| Lag features | `AQI_lag1`, `AQI_lag7`, `AQI_roll7`, `AQI_roll14` (kept in CSV for reference) |
| Scalers saved | `scaler_mm_X.pkl` (MinMaxScaler for LSTM features), `scaler_mm_y.pkl` (for AQI target) |

---

## 3. Model 1 — Linear Regression

### Algorithm & Library
`sklearn.linear_model.LinearRegression`

### Key Design Decision
Each of the 7 targets has its **own separate script** in `models/regression/linear/`. The critical feature added for each target is **`TARGET_lag1`** (previous day's own value) — this provides the autocorrelation signal that makes SO2, NO2, CO, and Ozone predictable without overfitting.

### Feature Set per Target

| Target | Features Used |
|---|---|
| AQI | PM2.5, PM10, NO2, SO2, CO, Ozone + temporal + AQI_lag1 |
| PM2.5 | PM10, NO2, SO2, CO, Ozone + temporal + PM2.5_lag1 |
| PM10 | PM2.5, NO2, SO2, CO, Ozone + temporal + PM10_lag1 |
| NO2 | PM2.5, PM10, SO2, CO, Ozone + temporal + NO2_lag1 |
| SO2 | PM2.5, PM10, NO2, CO, Ozone + temporal + SO2_lag1 |
| CO | PM2.5, PM10, NO2, SO2, Ozone + temporal + CO_lag1 |
| Ozone | PM2.5, PM10, NO2, SO2, CO + temporal + Ozone_lag1 |

Temporal features: `Year`, `Holidays_Count`, `month_sin`, `month_cos`, `dow_sin`, `dow_cos`, `dom_sin`, `dom_cos`

### Scaling
`StandardScaler` — fit on training set only, applied to test set.

### Binary Classification Threshold (for F1 / AUC / Confusion Matrix)

| Target | Threshold | Logic |
|---|---|---|
| AQI | 187 | Dataset median |
| PM2.5 | 72 µg/m³ | Dataset median |
| PM10 | 200 µg/m³ | Dataset median |
| NO2 | 30 µg/m³ | Dataset median |
| SO2 | 35 µg/m³ | Test-set median (2024 SO2 is 2.5× higher than training) |
| CO | 0.85 mg/m³ | Dataset median |
| Ozone | 32 µg/m³ | Dataset median |

### Results — Linear Regression (Test 2024)

| Target | Train R² | Test R² | RMSE | MAE | F1 | Precision | AUC | Train Time |
|---|---|---|---|---|---|---|---|---|
| **AQI** | 0.9204 | **0.9286** | 26.51 | 20.40 | 0.9105 | 0.8564 | 0.9785 | 0.026s |
| **SO2** | 0.7700 | **0.8322** | 5.27 | 3.06 | 0.8258 | 0.9130 | 0.9472 | 0.029s |
| **Ozone** | 0.6684 | **0.7615** | 9.64 | 5.95 | 0.7820 | 0.7189 | 0.8871 | 0.032s |
| **PM10** | 0.7938 | **0.7605** | 65.57 | 49.67 | 0.8735 | 0.7888 | 0.9486 | 0.027s |
| **PM2.5** | 0.8525 | **0.7157** | 23.29 | 17.45 | 0.8225 | 0.9205 | 0.9584 | 0.021s |
| **NO2** | 0.7352 | **0.6464** | 9.08 | 5.85 | 0.9102 | 0.9530 | 0.9521 | 0.032s |
| **CO** | 0.7001 | **0.5746** | 0.30 | 0.19 | 0.7553 | 0.6793 | 0.8896 | 0.022s |

### Linear Regression — Graphs

#### AQI
![AQI Training](outputs/regression/linear/AQI/train_graph.png)
![AQI Testing](outputs/regression/linear/AQI/test_graph.png)

#### PM2.5
![PM2.5 Training](outputs/regression/linear/PM2.5/train_graph.png)
![PM2.5 Testing](outputs/regression/linear/PM2.5/test_graph.png)

#### PM10
![PM10 Training](outputs/regression/linear/PM10/train_graph.png)
![PM10 Testing](outputs/regression/linear/PM10/test_graph.png)

#### NO2
![NO2 Training](outputs/regression/linear/NO2/train_graph.png)
![NO2 Testing](outputs/regression/linear/NO2/test_graph.png)

#### SO2
![SO2 Training](outputs/regression/linear/SO2/train_graph.png)
![SO2 Testing](outputs/regression/linear/SO2/test_graph.png)

#### CO
![CO Training](outputs/regression/linear/CO/train_graph.png)
![CO Testing](outputs/regression/linear/CO/test_graph.png)

#### Ozone
![Ozone Training](outputs/regression/linear/Ozone/train_graph.png)
![Ozone Testing](outputs/regression/linear/Ozone/test_graph.png)

---

## 4. Model 2 — LSTM (PyTorch)

### Architecture

```
Input  : (batch, seq_len=14, n_features=15)
         ↓
LSTM   : hidden=64, num_layers=2, dropout=0.2, batch_first=True
         ↓  (take last timestep output)
Linear : 64 → 32
ReLU
Dropout: 0.2
Linear : 32 → 1
         ↓
Output : scalar prediction
```

Total trainable parameters: **56,129**

### Training Configuration

| Parameter | Value |
|---|---|
| Framework | PyTorch 2.5.1 |
| Device | NVIDIA GTX 1650 Ti (CUDA 12.1) |
| Sequence length | 14 days |
| Optimizer | Adam (lr = 0.001) |
| Loss function | MSELoss |
| Batch size | 32 |
| Max epochs | 100 |
| Early stopping patience | 15 |
| LR scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Gradient clipping | max norm = 1.0 |
| Validation split | 15% of training sequences |

### Feature Set (same for all 7 targets)

```python
FEATURES = [
    "PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone", "AQI",  # all pollutants (incl. target)
    "Year", "Holidays_Count",                               # calendar
    "month_sin", "month_cos",                               # seasonal
    "dow_sin",   "dow_cos",                                 # weekly
    "dom_sin",   "dom_cos"                                  # within-month
]
```

> Including the **target variable itself** in the sequence features gives LSTM access to past values (t-1 … t-14) of the quantity it is predicting — this is the equivalent of lag features in the Linear Regression model.

### Scaling
`MinMaxScaler(0, 1)` — fit on training data only.  
A **separate** target scaler (`scaler_y`) is used for inverse-transforming predictions.

### Results — LSTM (Test 2024)

| Target | Train Time | Train R² | Test R² | RMSE | MAE | F1 | Precision | AUC |
|---|---|---|---|---|---|---|---|---|
| **AQI** | 12.3s | 0.8244 | **0.7387** | 50.71 | 38.21 | 0.8131 | 0.8616 | 0.9116 |
| **Ozone** | 10.7s | 0.6660 | **0.7081** | 10.66 | 7.37 | 0.7831 | 0.7551 | 0.8784 |
| **PM10** | 13.5s | 0.7026 | **0.6284** | 81.67 | 57.56 | 0.8065 | 0.8108 | 0.9034 |
| **PM2.5** | 7.9s | 0.7578 | **0.5136** | 30.47 | 21.77 | 0.6940 | 0.8462 | 0.8889 |
| **CO** | 7.9s | 0.6296 | **0.4124** | 0.352 | 0.236 | 0.6864 | 0.6073 | 0.8057 |
| **NO2** | 18.7s | 0.4959 | **-1.086** | 22.05 | 18.62 | 0.3938 | 0.9275 | 0.5729 |
| **SO2** | 4.3s | 0.3688 | **-1.200** | 19.08 | 15.27 | 0.0922 | 0.1494 | 0.2611 |

### LSTM — Graphs

#### AQI
![AQI LSTM History](outputs/lstm/AQI/training_history.png)
![AQI LSTM Training](outputs/lstm/AQI/train_graph.png)
![AQI LSTM Testing](outputs/lstm/AQI/test_graph.png)

#### PM2.5
![PM2.5 LSTM Training](outputs/lstm/PM2.5/train_graph.png)
![PM2.5 LSTM Testing](outputs/lstm/PM2.5/test_graph.png)

#### PM10
![PM10 LSTM Training](outputs/lstm/PM10/train_graph.png)
![PM10 LSTM Testing](outputs/lstm/PM10/test_graph.png)

#### NO2
![NO2 LSTM Training](outputs/lstm/NO2/train_graph.png)
![NO2 LSTM Testing](outputs/lstm/NO2/test_graph.png)

#### SO2
![SO2 LSTM Training](outputs/lstm/SO2/train_graph.png)
![SO2 LSTM Testing](outputs/lstm/SO2/test_graph.png)

#### CO
![CO LSTM Training](outputs/lstm/CO/train_graph.png)
![CO LSTM Testing](outputs/lstm/CO/test_graph.png)

#### Ozone
![Ozone LSTM Training](outputs/lstm/Ozone/train_graph.png)
![Ozone LSTM Testing](outputs/lstm/Ozone/test_graph.png)

---

## 5. Model Comparison

| Target | Linear R² | LSTM R² | Better |
|---|---|---|---|
| AQI | **0.9286** | 0.7387 | Linear |
| SO2 | **0.8322** | -1.200 | Linear |
| Ozone | 0.7615 | **0.7081** | Linear |
| PM10 | **0.7605** | 0.6284 | Linear |
| PM2.5 | **0.7157** | 0.5136 | Linear |
| NO2 | **0.6464** | -1.086 | Linear |
| CO | **0.5746** | 0.4124 | Linear |

**Linear Regression outperforms LSTM on all 7 targets** for this dataset. The primary reasons:

1. **`TARGET_lag1` feature** — Linear Regression explicitly uses yesterday's value, giving it a strong autocorrelation advantage.
2. **Distribution shift** — SO2 and NO2 in 2024 are at systematically different levels than 2021–2023. Linear Regression with the lag feature tracks the actual trend; LSTM struggles to generalise across this shift within a 14-day window.
3. **Dataset size** — 1080 training rows is small for deep learning; LSTM needs more data to fully outperform linear models.

---

## 6. Project Structure

```
AQI Prediction/
├── final_dataset.csv               ← primary raw data (used for all models)
├── Cleaned_NSUT.xlsx               ← NSUT station raw data
├── FINAL_ITO_DATA.xlsx             ← ITO station raw data
│
├── preprocessing/
│   └── preprocess_csv.py           ← full preprocessing pipeline
│
├── data/processed/csv/
│   ├── train.csv                   ← 1080 rows (2021-01-15 to 2023-12-31)
│   ├── test.csv                    ← 366 rows  (2024-01-01 to 2024-12-31)
│   ├── scaler_mm_X.pkl             ← MinMaxScaler for LSTM features
│   └── scaler_mm_y.pkl             ← MinMaxScaler for AQI target
│
├── models/
│   ├── regression/linear/
│   │   ├── linear_AQI.py           ← one script per target
│   │   ├── linear_PM25.py
│   │   ├── linear_PM10.py
│   │   ├── linear_NO2.py
│   │   ├── linear_SO2.py
│   │   ├── linear_CO.py
│   │   ├── linear_Ozone.py
│   │   └── best_*.pkl              ← saved models
│   └── lstm/
│       ├── lstm_AQI.py             ← one script per target
│       ├── lstm_PM25.py
│       ├── lstm_PM10.py
│       ├── lstm_NO2.py
│       ├── lstm_SO2.py
│       ├── lstm_CO.py
│       ├── lstm_Ozone.py
│       └── best_*.pt               ← saved PyTorch weights
│
└── outputs/
    ├── regression/linear/<TARGET>/
    │   ├── train_graph.png
    │   ├── test_graph.png
    │   ├── confusion_matrix.png
    │   ├── roc_curve.png
    │   ├── metrics_chart.png
    │   ├── scatter.png
    │   ├── residuals.png
    │   └── metrics.txt
    └── lstm/<TARGET>/
        ├── training_history.png
        ├── train_graph.png
        ├── test_graph.png
        ├── confusion_matrix.png
        ├── roc_curve.png
        ├── metrics_chart.png
        ├── scatter.png
        ├── residuals.png
        └── metrics.txt
```

---

## 7. How to Run

```bash
# Step 1 — Preprocess
python preprocessing/preprocess_csv.py

# Step 2 — Linear Regression (run each target separately)
python models/regression/linear/linear_AQI.py
python models/regression/linear/linear_PM25.py
python models/regression/linear/linear_PM10.py
python models/regression/linear/linear_NO2.py
python models/regression/linear/linear_SO2.py
python models/regression/linear/linear_CO.py
python models/regression/linear/linear_Ozone.py

# Step 3 — LSTM (run each target separately, GPU recommended)
python models/lstm/lstm_AQI.py
python models/lstm/lstm_PM25.py
python models/lstm/lstm_PM10.py
python models/lstm/lstm_NO2.py
python models/lstm/lstm_SO2.py
python models/lstm/lstm_CO.py
python models/lstm/lstm_Ozone.py
```

### Requirements

```
python >= 3.9
pandas, numpy, scikit-learn, matplotlib, seaborn
torch >= 2.0 (with CUDA recommended)
openpyxl  (for .xlsx reading)
```
