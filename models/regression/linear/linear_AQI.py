"""
Linear Regression - Target: AQI (AQI index)
Train : 2021 -> 2023-12-31  |  Test : 2024-01-01 -> 2024-12-31
Feature added: AQI_lag1 (previous day own value)
Binary threshold: AQI > 187 => 1  |  <= 187 => 0
Outputs: train_graph, test_graph, confusion_matrix, roc_curve, metrics_chart
"""

import os, time, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             f1_score, precision_score, recall_score,
                             confusion_matrix, roc_curve, auc)

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")

TARGET    = "AQI"
THRESHOLD = 187
UNIT      = "AQI index"
POLL_FEATS= ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone"]
TEMPORAL  = ["Year","Holidays_Count",
             "month_sin","month_cos","dow_sin","dow_cos","dom_sin","dom_cos"]

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DATA = os.path.join(BASE, "data", "processed", "csv")
OUT  = os.path.join(BASE, "outputs", "regression", "linear", TARGET)
MDL  = os.path.join(BASE, "models",  "regression", "linear")
os.makedirs(OUT, exist_ok=True)
os.makedirs(MDL, exist_ok=True)

# Load + add TARGET_lag1 across full timeline (handles train/test boundary)
train_raw = pd.read_csv(os.path.join(DATA, "train.csv"), index_col=0, parse_dates=True)
test_raw  = pd.read_csv(os.path.join(DATA, "test.csv"),  index_col=0, parse_dates=True)
full = pd.concat([train_raw, test_raw]).sort_index()
full[f"{TARGET}_lag1"] = full[TARGET].shift(1)
full = full.dropna(subset=[f"{TARGET}_lag1"])
train = full[full["Year"] <= 2023].copy()
test  = full[full["Year"] == 2024].copy()

FEATURES = POLL_FEATS + TEMPORAL + [f"{TARGET}_lag1"]
X_train, y_train = train[FEATURES].values, train[TARGET].values
X_test,  y_test  = test[FEATURES].values,  test[TARGET].values

print("=" * 60)
print(f"  LinearRegression - {TARGET} ({UNIT})")
print(f"  Train: {train.shape[0]} rows  |  Test: {test.shape[0]} rows")
print(f"  Features ({len(FEATURES)}): {FEATURES}")
print("=" * 60)

scaler = StandardScaler()
X_tr   = scaler.fit_transform(X_train)
X_te   = scaler.transform(X_test)

# Train
t0 = time.time()
mdl = LinearRegression()
mdl.fit(X_tr, y_train)
elapsed = time.time() - t0

ytr = mdl.predict(X_tr)
yte = mdl.predict(X_te)

# Regression metrics
r2_tr   = r2_score(y_train, ytr)
r2_te   = r2_score(y_test,  yte)
rmse_tr = np.sqrt(mean_squared_error(y_train, ytr))
rmse_te = np.sqrt(mean_squared_error(y_test,  yte))
mae_te  = mean_absolute_error(y_test, yte)
mape_te = np.mean(np.abs((y_test - yte) / (np.abs(y_test) + 1e-8))) * 100

# Binary metrics
y_tb = (y_test > THRESHOLD).astype(int)
y_pb = (yte    > THRESHOLD).astype(int)
has_both = len(np.unique(y_tb)) == 2

if has_both:
    f1   = f1_score(y_tb, y_pb, zero_division=0)
    prec = precision_score(y_tb, y_pb, zero_division=0)
    rec  = recall_score(y_tb, y_pb, zero_division=0)
    fpr, tpr, _ = roc_curve(y_tb, yte)
    roc_auc = auc(fpr, tpr)
else:
    f1 = prec = rec = roc_auc = float("nan")
    fpr = tpr = np.array([0.0, 1.0])

print(f"\n  Training time : {elapsed:.4f} s")
print(f"  Train  R2={r2_tr:.4f}   RMSE={rmse_tr:.3f}")
print(f"  Test   R2={r2_te:.4f}   RMSE={rmse_te:.3f}  MAE={mae_te:.3f}  MAPE={mape_te:.2f}%")
if has_both:
    print(f"  F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  AUC={roc_auc:.4f}")

# Save model
pkl = TARGET.replace(".", "")
with open(os.path.join(MDL, f"best_{pkl}.pkl"), "wb") as f:
    pickle.dump({"estimator": mdl, "scaler": scaler,
                  "features": FEATURES, "target": TARGET}, f)

# ── Plot 1 : Training graph ────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(train.index, y_train, color="#212121", lw=1.4, label=f"{TARGET} - Actual")
ax.plot(train.index, ytr,     color="#1565C0", lw=1.4, label=f"{TARGET} - Predicted", alpha=0.85)
ax.fill_between(train.index, y_train, ytr, alpha=0.08, color="#1565C0")
ax.set_title(f"{TARGET} - Training (2021-2023)   R2={r2_tr:.4f}   RMSE={rmse_tr:.2f}", fontsize=12)
ax.set_ylabel(f"{TARGET} ({UNIT})", fontsize=10)
ax.set_xlabel("Date", fontsize=10)
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "train_graph.png"), dpi=150)
plt.close()

# ── Plot 2 : Testing graph ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(test.index, y_test, color="#212121", lw=1.4, label=f"{TARGET} - Actual")
ax.plot(test.index, yte,    color="#E53935", lw=1.4, label=f"{TARGET} - Predicted", alpha=0.85)
ax.fill_between(test.index, y_test, yte, alpha=0.09, color="#E53935")
ax.set_title(f"{TARGET} - Testing (2024)   R2={r2_te:.4f}   RMSE={rmse_te:.2f}   MAE={mae_te:.2f}   MAPE={mape_te:.2f}%", fontsize=12)
ax.set_ylabel(f"{TARGET} ({UNIT})", fontsize=10)
ax.set_xlabel("Date", fontsize=10)
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "test_graph.png"), dpi=150)
plt.close()

# ── Plot 3 : Confusion Matrix ──────────────────────────────────
cm_mat  = confusion_matrix(y_tb, y_pb, labels=[0, 1])
row_sum = cm_mat.sum(axis=1, keepdims=True)
row_sum[row_sum == 0] = 1
cm_pct  = cm_mat.astype(float) / row_sum * 100
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=[f"<={THRESHOLD} (Low)", f">{THRESHOLD} (High)"],
            yticklabels=[f"<={THRESHOLD} (Low)", f">{THRESHOLD} (High)"],
            linewidths=0.5, ax=ax, annot_kws={"size": 11})
for i in range(2):
    for j in range(2):
        ax.text(j + 0.5, i + 0.72, f"n={cm_mat[i, j]}",
                ha="center", va="center", fontsize=8, color="dimgrey")
ax.set_xlabel("Predicted", fontsize=10)
ax.set_ylabel("Actual", fontsize=10)
f1_lbl = f"F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}" if has_both else "Metrics N/A"
ax.set_title(f"{TARGET} - Confusion Matrix (Test 2024)\n{f1_lbl}", fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150)
plt.close()

# ── Plot 4 : ROC Curve ────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6, 5))
if has_both:
    ax.plot(fpr, tpr, color="#1565C0", lw=2.5,
            label=f"{TARGET} - ROC (AUC = {roc_auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#1565C0")
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls=":")
    ax.set_title(f"{TARGET} - ROC Curve (Test 2024)\nAUC = {roc_auc:.4f}", fontsize=12)
else:
    ax.text(0.5, 0.5, "ROC N/A - single class in test",
            ha="center", va="center", fontsize=11, color="grey")
    ax.set_title(f"{TARGET} - ROC Curve: N/A", fontsize=12)
ax.set_xlabel("False Positive Rate", fontsize=10)
ax.set_ylabel("True Positive Rate", fontsize=10)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.legend(fontsize=9, loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "roc_curve.png"), dpi=150)
plt.close()

# ── Plot 5 : Metrics bar chart (F1, AUC, Precision) ───────────
metrics_vals  = [f1, roc_auc, prec]
metrics_names = ["F1 Score", "ROC - AUC", "Precision"]
colors        = ["#42A5F5", "#66BB6A", "#FFA726"]
fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(metrics_names, metrics_vals if has_both else [0, 0, 0],
              color=colors, edgecolor="white", width=0.5)
for bar, val in zip(bars, metrics_vals):
    if not np.isnan(val):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"{val:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score", fontsize=10)
ax.set_title(f"{TARGET} - Metrics Summary (Test 2024)", fontsize=12)
ax.axhline(0.8, color="grey", ls=":", lw=1, alpha=0.6, label="0.80 reference")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "metrics_chart.png"), dpi=150)
plt.close()

# ── Plot 6 : Scatter (actual vs predicted) ────────────────────
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(y_test, yte, alpha=0.45, color="#1565C0", edgecolors="white", s=22)
lo = min(y_test.min(), yte.min()) * 0.95
hi = max(y_test.max(), yte.max()) * 1.05
ax.plot([lo, hi], [lo, hi], color="#E53935", lw=1.5, label="Perfect fit")
ax.set_xlabel(f"Actual {TARGET} ({UNIT})", fontsize=10)
ax.set_ylabel(f"Predicted {TARGET} ({UNIT})", fontsize=10)
ax.set_title(f"{TARGET} - Scatter (Test 2024)\nR2={r2_te:.4f}   RMSE={rmse_te:.2f}", fontsize=11)
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "scatter.png"), dpi=150)
plt.close()

# ── Plot 7 : Residuals ────────────────────────────────────────
residuals = y_test - yte
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(residuals, bins=30, color="#5C6BC0", edgecolor="white", alpha=0.85)
axes[0].axvline(0, color="#E53935", lw=2)
axes[0].axvline(residuals.mean(), color="#FFA726", lw=1.5, ls="-",
                label=f"Mean={residuals.mean():.2f}")
axes[0].set_xlabel("Residual (Actual - Predicted)", fontsize=10)
axes[0].set_ylabel("Count", fontsize=10)
axes[0].set_title(f"{TARGET} - Residual Distribution\nstd={residuals.std():.2f}", fontsize=11)
axes[0].legend(fontsize=8)
axes[1].scatter(yte, residuals, alpha=0.4, color="#5C6BC0", s=18, edgecolors="white")
axes[1].axhline(0, color="#E53935", lw=2)
axes[1].set_xlabel(f"Predicted {TARGET}", fontsize=10)
axes[1].set_ylabel("Residual", fontsize=10)
axes[1].set_title(f"{TARGET} - Residuals vs Predicted", fontsize=11)
plt.suptitle(f"{TARGET} - Residual Analysis (Test 2024)", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "residuals.png"), dpi=150)
plt.close()

# Save metrics text
with open(os.path.join(OUT, "metrics.txt"), "w") as f:
    f.write(f"TARGET : {TARGET}  ({UNIT})\n")
    f.write(f"Threshold : {THRESHOLD}\n")
    f.write(f"Training time : {elapsed:.4f} s\n\n")
    f.write(f"Train  R2 = {r2_tr:.4f}   RMSE = {rmse_tr:.4f}\n")
    f.write(f"Test   R2 = {r2_te:.4f}   RMSE = {rmse_te:.4f}  MAE = {mae_te:.4f}  MAPE = {mape_te:.2f}%\n\n")
    if has_both:
        f.write(f"F1        = {f1:.4f}\n")
        f.write(f"Precision = {prec:.4f}\n")
        f.write(f"Recall    = {rec:.4f}\n")
        f.write(f"ROC - AUC = {roc_auc:.4f}\n")
    else:
        f.write("Binary metrics N/A\n")

print(f"  Saved: train_graph | test_graph | confusion_matrix | roc_curve | metrics_chart | scatter | residuals")
print(f"  Output -> {OUT}")
