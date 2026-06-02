"""
LSTM Model - Target: AQI (AQI index)
Train : 2021 -> 2023-12-31  |  Test : 2024-01-01 -> 2024-12-31
Device: GPU (CUDA) if available
Sequence length : 14 days
Feature set     : ALL pollutants + AQI + temporal (past target values in sequence
                  give the LSTM its autocorrelation signal - key for accuracy)
Binary threshold: AQI > 187 => 1 (High) | <= 187 => 0 (Normal)
"""

import os, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             f1_score, precision_score, recall_score,
                             confusion_matrix, roc_curve, auc)

warnings.filterwarnings("ignore")
plt.style.use("seaborn-v0_8-whitegrid")

# ── Config ────────────────────────────────────────────────────
TARGET    = "AQI"
THRESHOLD = 187
UNIT      = "AQI index"

# ALL pollutants + temporal as sequence features.
# Including past values of the target itself is the key
# that gives LSTM its temporal autocorrelation signal.
FEATURES  = ["PM2.5", "PM10", "NO2", "SO2", "CO", "Ozone", "AQI",
             "Year", "Holidays_Count",
             "month_sin", "month_cos", "dow_sin", "dow_cos", "dom_sin", "dom_cos"]

SEQ_LEN   = 14
HIDDEN    = 64
NUM_LAYERS= 2
DROPOUT   = 0.2
LR        = 0.001
EPOCHS    = 100
BATCH     = 32
PATIENCE  = 15
VAL_SPLIT = 0.15

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(BASE, "data", "processed", "csv")
OUT  = os.path.join(BASE, "outputs", "lstm", TARGET)
MDL  = os.path.join(BASE, "models", "lstm")
os.makedirs(OUT, exist_ok=True)

# ── Load ──────────────────────────────────────────────────────
train_df = pd.read_csv(os.path.join(DATA, "train.csv"), index_col=0, parse_dates=True)
test_df  = pd.read_csv(os.path.join(DATA, "test.csv"),  index_col=0, parse_dates=True)

X_train = train_df[FEATURES].values
y_train = train_df[TARGET].values
X_test  = test_df[FEATURES].values
y_test  = test_df[TARGET].values

print("=" * 60)
print(f"  LSTM - {TARGET} ({UNIT})")
print(f"  Device : {DEVICE}  |  Seq len : {SEQ_LEN}")
print(f"  Train  : {len(X_train)} rows  |  Test : {len(X_test)} rows")
print(f"  Features ({len(FEATURES)}): {FEATURES}")
print("=" * 60)

# ── Scale ─────────────────────────────────────────────────────
scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_train_sc = scaler_X.fit_transform(X_train)
X_test_sc  = scaler_X.transform(X_test)
y_train_sc = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()
y_test_sc  = scaler_y.transform(y_test.reshape(-1, 1)).ravel()

# ── Sequences (boundary-safe: concat train+test before slicing) ──
all_X = np.vstack([X_train_sc, X_test_sc])
all_y = np.concatenate([y_train_sc, y_test_sc])

def make_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)

X_seq, y_seq = make_sequences(all_X, all_y, SEQ_LEN)
n_train_seq  = len(X_train_sc) - SEQ_LEN
X_tr = X_seq[:n_train_seq];  y_tr = y_seq[:n_train_seq]
X_te = X_seq[n_train_seq:];  y_te = y_seq[n_train_seq:]

n_val    = int(len(X_tr) * VAL_SPLIT)
X_val    = X_tr[-n_val:];   y_val    = y_tr[-n_val:]
X_tr_fit = X_tr[:-n_val];   y_tr_fit = y_tr[:-n_val]

print(f"\n  Train seq : {len(X_tr_fit)}  |  Val seq : {len(X_val)}  |  Test seq : {len(X_te)}")

# ── DataLoader ────────────────────────────────────────────────
def to_loader(X, y, bs, shuffle=False):
    return DataLoader(TensorDataset(torch.tensor(X), torch.tensor(y)),
                      batch_size=bs, shuffle=shuffle)

train_loader = to_loader(X_tr_fit, y_tr_fit, BATCH, shuffle=True)
X_val_t = torch.tensor(X_val).to(DEVICE)
y_val_t = torch.tensor(y_val).to(DEVICE)
X_te_t  = torch.tensor(X_te).to(DEVICE)
X_tr_t  = torch.tensor(X_tr).to(DEVICE)

# ── Model ─────────────────────────────────────────────────────
class LSTMNet(nn.Module):
    def __init__(self, n_feat, hidden, layers, drop):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers,
                            batch_first=True, dropout=drop if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :]).squeeze(-1)

model     = LSTMNet(len(FEATURES), HIDDEN, NUM_LAYERS, DROPOUT).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, verbose=False)
print(f"  Model params : {sum(p.numel() for p in model.parameters()):,}")

# ── Train ─────────────────────────────────────────────────────
best_path   = os.path.join(MDL, f"best_{TARGET}.pt")
best_val    = float("inf")
patience_ct = 0
tr_losses, vl_losses = [], []

print(f"\n  Training on {DEVICE} ...")
t0 = time.time()

for ep in range(1, EPOCHS + 1):
    model.train()
    ep_loss = 0.0
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        ep_loss += loss.item()

    avg_tr = ep_loss / len(train_loader)
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val_t), y_val_t).item()

    scheduler.step(val_loss)
    tr_losses.append(avg_tr)
    vl_losses.append(val_loss)

    if ep % 10 == 0 or ep == 1:
        print(f"  Epoch {ep:3d}/{EPOCHS}  Train={avg_tr:.5f}  Val={val_loss:.5f}")

    if val_loss < best_val:
        best_val = val_loss; patience_ct = 0
        torch.save(model.state_dict(), best_path)
    else:
        patience_ct += 1
        if patience_ct >= PATIENCE:
            print(f"  Early stopping at epoch {ep}")
            break

train_time = time.time() - t0
print(f"\n  Training time : {train_time:.2f}s ({train_time/60:.2f} min)")

# ── Predict ───────────────────────────────────────────────────
model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
model.eval()
with torch.no_grad():
    ytr_sc = model(X_tr_t).cpu().numpy()
    yte_sc = model(X_te_t).cpu().numpy()

ytr_pred = scaler_y.inverse_transform(ytr_sc.reshape(-1, 1)).ravel()
yte_pred = scaler_y.inverse_transform(yte_sc.reshape(-1, 1)).ravel()
ytr_act  = scaler_y.inverse_transform(y_tr.reshape(-1, 1)).ravel()
yte_act  = scaler_y.inverse_transform(y_te.reshape(-1, 1)).ravel()

train_idx = train_df.index[SEQ_LEN: SEQ_LEN + len(ytr_act)]
test_idx  = test_df.index[:len(yte_act)]

# ── Metrics ───────────────────────────────────────────────────
r2_tr   = r2_score(ytr_act, ytr_pred)
r2_te   = r2_score(yte_act, yte_pred)
rmse_tr = np.sqrt(mean_squared_error(ytr_act, ytr_pred))
rmse_te = np.sqrt(mean_squared_error(yte_act, yte_pred))
mae_te  = mean_absolute_error(yte_act, yte_pred)
mape_te = np.mean(np.abs((yte_act - yte_pred) / (np.abs(yte_act) + 1e-8))) * 100

y_tb = (yte_act  > THRESHOLD).astype(int)
y_pb = (yte_pred > THRESHOLD).astype(int)
has_both = len(np.unique(y_tb)) == 2

if has_both:
    f1   = f1_score(y_tb, y_pb, zero_division=0)
    prec = precision_score(y_tb, y_pb, zero_division=0)
    rec  = recall_score(y_tb, y_pb, zero_division=0)
    fpr, tpr, _ = roc_curve(y_tb, yte_pred)
    roc_auc = auc(fpr, tpr)
else:
    f1 = prec = rec = roc_auc = float("nan")
    fpr = tpr = np.array([0.0, 1.0])

print(f"\n  Train  R2={r2_tr:.4f}  RMSE={rmse_tr:.3f}")
print(f"  Test   R2={r2_te:.4f}  RMSE={rmse_te:.3f}  MAE={mae_te:.3f}  MAPE={mape_te:.2f}%")
if has_both:
    print(f"  F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  AUC={roc_auc:.4f}")

# ── Plots ─────────────────────────────────────────────────────
# 1. Training history
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(tr_losses, color="#1565C0", lw=1.5, label="Train Loss")
ax.plot(vl_losses, color="#E53935", lw=1.5, label="Val Loss")
ax.set_xlabel("Epoch"); ax.set_ylabel("MSE Loss")
ax.set_title(f"{TARGET} - LSTM Training History  |  Time={train_time:.1f}s")
ax.legend(); plt.tight_layout()
plt.savefig(os.path.join(OUT, "training_history.png"), dpi=150); plt.close()

# 2. Train graph
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(train_idx, ytr_act,  color="#212121", lw=1.3, label=f"{TARGET} - Actual")
ax.plot(train_idx, ytr_pred, color="#1565C0", lw=1.3, label=f"{TARGET} - Predicted", alpha=0.85)
ax.fill_between(train_idx, ytr_act, ytr_pred, alpha=0.08, color="#1565C0")
ax.set_title(f"{TARGET} - LSTM Training (2021-2023)  R2={r2_tr:.4f}  RMSE={rmse_tr:.2f}")
ax.set_ylabel(f"{TARGET} ({UNIT})"); ax.set_xlabel("Date"); ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.xticks(rotation=30); plt.tight_layout()
plt.savefig(os.path.join(OUT, "train_graph.png"), dpi=150); plt.close()

# 3. Test graph
fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(test_idx, yte_act,  color="#212121", lw=1.3, label=f"{TARGET} - Actual")
ax.plot(test_idx, yte_pred, color="#E53935", lw=1.3, label=f"{TARGET} - Predicted", alpha=0.85)
ax.fill_between(test_idx, yte_act, yte_pred, alpha=0.09, color="#E53935")
ax.set_title(f"{TARGET} - LSTM Testing (2024)  R2={r2_te:.4f}  RMSE={rmse_te:.2f}  MAE={mae_te:.2f}  MAPE={mape_te:.2f}%")
ax.set_ylabel(f"{TARGET} ({UNIT})"); ax.set_xlabel("Date"); ax.legend()
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.xticks(rotation=30); plt.tight_layout()
plt.savefig(os.path.join(OUT, "test_graph.png"), dpi=150); plt.close()

# 4. Confusion matrix
cm_mat  = confusion_matrix(y_tb, y_pb, labels=[0, 1])
row_sum = cm_mat.sum(axis=1, keepdims=True); row_sum[row_sum == 0] = 1
cm_pct  = cm_mat.astype(float) / row_sum * 100
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Blues",
            xticklabels=[f"<={THRESHOLD} (Low)", f">{THRESHOLD} (High)"],
            yticklabels=[f"<={THRESHOLD} (Low)", f">{THRESHOLD} (High)"],
            linewidths=0.5, ax=ax, annot_kws={"size": 11})
for i in range(2):
    for j in range(2):
        ax.text(j+0.5, i+0.72, f"n={cm_mat[i,j]}", ha="center", va="center", fontsize=8, color="dimgrey")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
f1_lbl = f"F1={f1:.4f}  Precision={prec:.4f}" if has_both else "N/A"
ax.set_title(f"{TARGET} - Confusion Matrix (Test 2024)\n{f1_lbl}")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=150); plt.close()

# 5. ROC curve
fig, ax = plt.subplots(figsize=(6, 5))
if has_both:
    ax.plot(fpr, tpr, color="#1565C0", lw=2.5, label=f"{TARGET} - ROC (AUC={roc_auc:.4f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#1565C0")
    ax.plot([0,1],[0,1], color="grey", lw=1, ls=":")
    ax.set_title(f"{TARGET} - LSTM ROC Curve (Test 2024)\nAUC={roc_auc:.4f}")
else:
    ax.text(0.5, 0.5, "ROC N/A", ha="center", va="center", fontsize=12, color="grey")
    ax.set_title(f"{TARGET} - ROC: N/A")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_xlim(0,1); ax.set_ylim(0,1.02); ax.legend(fontsize=9)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "roc_curve.png"), dpi=150); plt.close()

# 6. Metrics chart (F1, AUC, Precision)
fig, ax = plt.subplots(figsize=(6, 4))
vals  = [f1, roc_auc, prec]
names = ["F1 Score", "ROC - AUC", "Precision"]
cols  = ["#42A5F5", "#66BB6A", "#FFA726"]
bars  = ax.bar(names, [v if not np.isnan(v) else 0 for v in vals], color=cols, edgecolor="white", width=0.5)
for bar, v in zip(bars, vals):
    if not np.isnan(v):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.015,
                f"{v:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.set_ylim(0, 1.15); ax.set_ylabel("Score")
ax.set_title(f"{TARGET} - LSTM Metrics (Test 2024)")
ax.axhline(0.8, color="grey", ls=":", lw=1, alpha=0.6)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "metrics_chart.png"), dpi=150); plt.close()

# 7. Scatter
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(yte_act, yte_pred, alpha=0.45, color="#1565C0", edgecolors="white", s=22)
lo=min(yte_act.min(),yte_pred.min())*0.95; hi=max(yte_act.max(),yte_pred.max())*1.05
ax.plot([lo,hi],[lo,hi], color="#E53935", lw=1.5, label="Perfect fit")
ax.set_xlabel(f"Actual {TARGET} ({UNIT})"); ax.set_ylabel(f"Predicted {TARGET} ({UNIT})")
ax.set_title(f"{TARGET} - LSTM Scatter (Test 2024)\nR2={r2_te:.4f}  RMSE={rmse_te:.2f}")
ax.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(OUT, "scatter.png"), dpi=150); plt.close()

# 8. Residuals
residuals = yte_act - yte_pred
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(residuals, bins=30, color="#5C6BC0", edgecolor="white", alpha=0.85)
axes[0].axvline(0, color="#E53935", lw=2)
axes[0].axvline(residuals.mean(), color="#FFA726", lw=1.5, label=f"Mean={residuals.mean():.2f}")
axes[0].set_xlabel("Residual"); axes[0].set_ylabel("Count")
axes[0].set_title(f"{TARGET} - Residual Distribution  std={residuals.std():.2f}"); axes[0].legend(fontsize=8)
axes[1].scatter(yte_pred, residuals, alpha=0.4, color="#5C6BC0", s=18, edgecolors="white")
axes[1].axhline(0, color="#E53935", lw=2)
axes[1].set_xlabel(f"Predicted {TARGET}"); axes[1].set_ylabel("Residual")
axes[1].set_title(f"{TARGET} - Residuals vs Predicted")
plt.suptitle(f"{TARGET} - LSTM Residual Analysis (Test 2024)", fontsize=12)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "residuals.png"), dpi=150); plt.close()

# ── Metrics text ──────────────────────────────────────────────
with open(os.path.join(OUT, "metrics.txt"), "w") as f:
    f.write(f"TARGET : {TARGET} ({UNIT})\n")
    f.write(f"Model  : LSTM  Hidden={HIDDEN}  Layers={NUM_LAYERS}  SeqLen={SEQ_LEN}\n")
    f.write(f"Device : {DEVICE}  Training time : {train_time:.2f}s\n")
    f.write(f"Threshold : {THRESHOLD}\n\n")
    f.write(f"Train  R2={r2_tr:.4f}  RMSE={rmse_tr:.4f}\n")
    f.write(f"Test   R2={r2_te:.4f}  RMSE={rmse_te:.4f}  MAE={mae_te:.4f}  MAPE={mape_te:.2f}%\n")
    if has_both:
        f.write(f"F1={f1:.4f}  Precision={prec:.4f}  Recall={rec:.4f}  AUC={roc_auc:.4f}\n")

print(f"\n  Saved 8 plots + metrics.txt  ->  {OUT}")
print(f"  Model -> {best_path}")
