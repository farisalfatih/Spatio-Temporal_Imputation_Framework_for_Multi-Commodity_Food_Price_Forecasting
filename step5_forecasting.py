"""
Step 5: Forecasting — XGBoost, LSTM, BiLSTM-Attention, GRU, LSTM-AE Ensemble.
Walk-Forward Validation, evaluasi RMSE/MAE/MAPE/R2.

FIX v2:
  1. Scaler leakage: StandardScaler sekarang fit HANYA pada train portion,
     bukan pada seluruh data.
  2. Off-by-one bug: Prediksi XGBoost sekarang align dengan actual value
     yang benar (target[start+1], bukan target[start]).
  3. Range evaluasi XGBoost diperbaiki agar menggunakan len(feat_df)
     sebagai batas atas, bukan len(series).
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from math import sqrt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

from config import *


# === Feature Engineering ===
def create_features(series):
    df = pd.DataFrame({"price": series})
    for lag in range(1, 8):
        df[f"lag_{lag}"] = df["price"].shift(lag)
    for w in [3, 7, 14, 30]:
        df[f"rm_{w}"] = df["price"].rolling(w).mean()
        df[f"rs_{w}"] = df["price"].rolling(w).std()
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month
    df["doy"] = df.index.dayofyear
    return df.dropna()


def calc_metrics(y_true, y_pred):
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if mask.sum() == 0:
        return {"RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan, "R2": np.nan}
    yt, yp = y_true[mask], y_pred[mask]
    return {
        "RMSE": round(sqrt(mean_squared_error(yt, yp)), 2),
        "MAE": round(mean_absolute_error(yt, yp), 2),
        "MAPE": round(np.mean(np.abs((yt - yp) / (yt + 1e-8))) * 100, 2),
        "R2": round(r2_score(yt, yp), 4),
    }


def make_sequences(data, seq_len):
    X, y = [], []
    for i in range(seq_len, len(data)):
        X.append(data[i - seq_len:i])
        y.append(data[i])
    return np.array(X, dtype=np.float32)[:, :, np.newaxis], np.array(y, dtype=np.float32)


# === Deep Learning Models ===
class LSTMModel(nn.Module):
    def __init__(self, hidden=64, layers=2, bidirectional=False, attention=False):
        super().__init__()
        self.attention = attention
        self.lstm = nn.LSTM(1, hidden, layers, batch_first=True, dropout=0.2, bidirectional=bidirectional)
        d = hidden * (2 if bidirectional else 1)
        self.att_w = nn.Linear(d, 1) if attention else None
        self.fc = nn.Linear(d, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        if self.attention:
            w = torch.softmax(self.att_w(out), dim=1)
            out = (out * w).sum(dim=1)
        else:
            out = out[:, -1, :]
        return self.fc(out).squeeze(-1)


class GRUModel(nn.Module):
    def __init__(self, hidden=64, layers=2):
        super().__init__()
        self.gru = nn.GRU(1, hidden, layers, batch_first=True, dropout=0.2)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


class LSTMEncModel(nn.Module):
    def __init__(self, hidden=32, layers=2):
        super().__init__()
        self.enc = nn.LSTM(1, hidden, layers, batch_first=True)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        _, (h, _) = self.enc(x)
        return self.fc(h[-1]).squeeze(-1)


def train_model(model, X_tr, y_tr, X_va, y_va, epochs=50, patience=10, lr=1e-3, bs=64):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.MSELoss()
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(y_tr)), bs, shuffle=True)

    best_loss, wait, best_st = np.inf, 0, None
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            vl = crit(model(torch.FloatTensor(X_va)), torch.FloatTensor(y_va)).item()

        if vl < best_loss:
            best_loss = vl
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        if wait >= patience:
            break

    if best_st:
        model.load_state_dict(best_st)
    return model


def run_dl(model_cls, model_kwargs, series, n_ensemble=1):
    data = series.values.reshape(-1, 1)

    # ============================================================
    # FIX 1: Scaler leakage — fit HANYA pada train portion
    # ============================================================
    scaler = StandardScaler()
    sp_raw = int(len(data) * TRAIN_RATIO)
    scaler.fit(data[:sp_raw])            # FIX: fit HANYA pada train
    scaled = scaler.transform(data).flatten()  # transform seluruh data

    X, y = make_sequences(scaled, SEQ_LENGTH)
    sp = int(len(X) * TRAIN_RATIO)
    X_tr, X_va, y_tr, y_va = X[:sp], X[sp:], y[:sp], y[sp:]
    if len(X_va) == 0:
        return np.array([]), np.array([])

    preds = np.zeros(len(X_va))
    for _ in range(n_ensemble):
        m = model_cls(**model_kwargs)
        m = train_model(m, X_tr, y_tr, X_va, y_va,
                        epochs=LSTM_PARAMS["epochs"], patience=LSTM_PARAMS["patience"],
                        lr=LSTM_PARAMS["learning_rate"], bs=LSTM_PARAMS["batch_size"])
        m.eval()
        with torch.no_grad():
            preds += m(torch.FloatTensor(X_va)).numpy() / n_ensemble

    preds_real = preds * scaler.scale_[0] + scaler.mean_[0]
    actuals_real = data[SEQ_LENGTH + sp:SEQ_LENGTH + sp + len(preds_real)].flatten()
    n = min(len(actuals_real), len(preds_real))
    return actuals_real[:n], preds_real[:n]


def run_xgboost(series):
    feat_df = create_features(series)
    target = feat_df["price"].values
    features = feat_df.drop(columns=["price"]).values

    train_size = int(len(feat_df) * TRAIN_RATIO)
    step_size = 5
    preds, actuals = [], []

    # ============================================================
    # FIX 2 & 3: Off-by-one + range bounds
    # ============================================================
    # Sebelumnya:
    #   range(train_size + 30, len(series), step_size)
    #   actuals.append(target[start])  ← SALAH: off by one
    #
    # Model belajar: features[i] -> target[i+1] (1-step ahead)
    # Jadi model.predict(features[start]) memprediksi target[start+1]
    # Actual yang benar adalah target[start+1], BUKAN target[start]
    # ============================================================
    for start in range(train_size, len(target) - 1, step_size):
        x_tr = features[:start]
        y_tr = target[1:start + 1]
        if len(x_tr) != len(y_tr):
            continue
        model = xgb.XGBRegressor(**XGBOOST_PARAMS, verbosity=0)
        model.fit(x_tr, y_tr)
        if start < len(features):
            p = model.predict(features[start:start + 1])[0]
            preds.append(p)
            # FIX: actual = target[start + 1] (bukan target[start])
            if start + 1 < len(target):
                actuals.append(target[start + 1])

    return np.array(actuals, dtype=float), np.array(preds, dtype=float)


def run_all_models(commodity_name):
    series = pd.read_csv(os.path.join(CSV_DIR, f"{commodity_name}_national.csv"),
                         index_col="date", parse_dates=True).iloc[:, 0]
    series = series.dropna()
    results = []

    models = [
        ("XGBoost", None, lambda s: run_xgboost(s)),
        ("LSTM", {"hidden": 64, "layers": 2, "bidirectional": False, "attention": False},
         lambda s, kw={"hidden": 64, "layers": 2, "bidirectional": False, "attention": False}: run_dl(LSTMModel, kw, s)),
        ("BiLSTM-Attention", {"hidden": 64, "layers": 2, "bidirectional": True, "attention": True},
         lambda s, kw={"hidden": 64, "layers": 2, "bidirectional": True, "attention": True}: run_dl(LSTMModel, kw, s)),
        ("GRU", {"hidden": 64, "layers": 2},
         lambda s, kw={"hidden": 64, "layers": 2}: run_dl(GRUModel, kw, s)),
        ("LSTM-AE Ensemble", {"hidden": 32, "layers": 2},
         lambda s, kw={"hidden": 32, "layers": 2}: run_dl(LSTMEncModel, kw, s, n_ensemble=N_ENSEMBLE)),
    ]

    for m_name, _, m_fn in models:
        print(f"    {m_name}...", end=" ", flush=True)
        try:
            a, p = m_fn(series)
            if len(a) > 10:
                m = calc_metrics(a, p)
                m.update({"Model": m_name, "Commodity": COMMODITY_MAP[commodity_name]})
                results.append(m)
                print(f"RMSE={m['RMSE']:.2f}")
            else:
                print("skip (too few predictions)")
        except Exception as e:
            print(f"error: {e}")

    return results


# === Visualisasi ===
def fig_forecast_heatmap(all_results):
    df = pd.DataFrame(all_results)
    pivot = df.pivot_table(index="Commodity", columns="Model", values="RMSE")

    fig, ax = plt.subplots(figsize=(12, 6))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=9)
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            v = pivot.values[i, j]
            if not np.isnan(v):
                mean_v = np.nanmean(pivot.values)
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > mean_v else "black")
    plt.colorbar(im, ax=ax, label="RMSE (IDR/kg)", shrink=0.8)
    ax.set_title("Forecasting Model Comparison - RMSE by Commodity", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig9_forecast_rmse_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig9_forecast_rmse_heatmap.png")


def fig_prediction_actual(commodity_name="rice"):
    series = pd.read_csv(os.path.join(CSV_DIR, f"{commodity_name}_national.csv"),
                         index_col="date", parse_dates=True).iloc[:, 0]
    series = series.dropna()
    train_size = int(len(series) * TRAIN_RATIO)
    test_series = series.iloc[train_size:]

    a, p = run_xgboost(series)
    if len(a) < 10:
        return

    n = min(len(a), 300)
    dates = test_series.index[:n]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={"height_ratios": [2, 1]})
    ax1.plot(dates, a[:n], label="Actual", linewidth=0.8, color=COLORS[0])
    ax1.plot(dates, p[:n], label="Predicted (XGBoost)", linewidth=0.8, color=COLORS[3], linestyle="--")
    ax1.set_ylabel("Price (IDR/kg)")
    ax1.set_title(f"Prediction vs Actual: {COMMODITY_MAP[commodity_name]} - XGBoost", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    errors = a[:n] - p[:n]
    ax2.bar(dates, errors, width=1.5, color=COLORS[1], alpha=0.7)
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_ylabel("Error (IDR/kg)")
    ax2.set_xlabel("Date")
    ax2.set_title("Prediction Error", fontsize=11, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig10_prediction_vs_actual.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig10_prediction_vs_actual.png")


def main():
    print("Step 5: Forecasting...")
    print("  [FIX] Scaler fit hanya pada train portion")
    print("  [FIX] Off-by-one XGBoost evaluation diperbaiki")
    all_results = []

    for name in SHEET_NAMES:
        print(f"\n  {COMMODITY_MAP[name]}:")
        r = run_all_models(name)
        all_results.extend(r)

    pd.DataFrame(all_results).to_csv(os.path.join(TBL_DIR, "forecasting_evaluation.csv"), index=False)

    print("\nRMSE per model per komoditas:")
    df = pd.DataFrame(all_results)
    pivot = df.pivot_table(index="Commodity", columns="Model", values="RMSE")
    print(pivot.round(2).to_string())

    fig_forecast_heatmap(all_results)
    fig_prediction_actual("rice")
    print("\nStep 5 selesai.")


if __name__ == "__main__":
    main()