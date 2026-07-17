"""
Step 3: Imputasi missing value — 5 metode forward-only + evaluasi hold-out.
Metode: Linear (Forward-Only), Temporal KNN (Forward-Only),
        Spatio-Temporal KNN Forward-Only (NOVELTY), MICE (Train-Fit), Transformer (Train-Fit + Causal).

FIX v2 — Semua metode sekarang HANYA menggunakan data masa lalu (forward-only)
untuk menghindari data leakage ke pipeline forecasting (Step 5).

Output: CSV imputasi per komoditas + tabel evaluasi + gambar.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
from math import radians, sin, cos, sqrt, atan2
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False

import torch
import torch.nn as nn

from config import *

# === Haversine distance ===
def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat/2)**2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1 - a))

# Precompute distance matrix antar provinsi
print("Menghitung matriks jarak antar provinsi...")
DIST_MATRIX = np.zeros((34, 34))
for i, p1 in enumerate(PROVINCES):
    for j, p2 in enumerate(PROVINCES):
        if i != j:
            lat1, lon1 = COORDINATES[p1]
            lat2, lon2 = COORDINATES[p2]
            DIST_MATRIX[i, j] = haversine(lat1, lon1, lat2, lon2)
DIST_MAX = DIST_MATRIX[DIST_MATRIX > 0].max()

# Sorting provinsi terdekat per provinsi
NEAREST_PROVS = {i: np.argsort(DIST_MATRIX[i]) for i in range(34)}


# ============================================================
# METODE 1: Linear Interpolation (Forward-Only)
# FIX: Sebelumnya pakai limit_direction="both" yang menggunakan
#      data masa depan. Sekarang hanya ekstrapolasi dari 2 nilai
#      terakhir yang diketahui, atau carry-forward jika hanya
#      ada 1 nilai sebelumnya.
# ============================================================
def impute_linear(df):
    """Forward-only linear extrapolation — hanya gunakan data masa lalu."""
    arr = df.values.copy().astype(float)
    n_rows, n_cols = arr.shape
    for col in range(n_cols):
        for i in range(n_rows):
            if np.isnan(arr[i, col]):
                past_valid = np.where(~np.isnan(arr[:i, col]))[0]
                if len(past_valid) >= 2:
                    i1, i2 = past_valid[-2], past_valid[-1]
                    if i2 > i1:
                        slope = (arr[i2, col] - arr[i1, col]) / (i2 - i1)
                        arr[i, col] = arr[i2, col] + slope * (i - i2)
                    else:
                        arr[i, col] = arr[i2, col]
                elif len(past_valid) == 1:
                    arr[i, col] = arr[past_valid[-1], col]  # carry-forward
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


# ============================================================
# METODE 2: Temporal KNN (Forward-Only)
# FIX: Sebelumnya menggunakan SEMUA valid_idx di seluruh kolom
#      (termasuk masa depan). Sekarang HANYA menggunakan
#      indeks yang sudah lewat (past_valid).
# ============================================================
def impute_temporal_knn(df, k=K_KNN):
    """Forward-only temporal KNN — hanya gunakan harga dari hari sebelumnya."""
    arr = df.values.copy().astype(float)
    n_rows, n_cols = arr.shape
    for col in range(n_cols):
        missing_idx = np.where(np.isnan(arr[:, col]))[0]
        if len(missing_idx) == 0:
            continue
        for mi in missing_idx:
            # FIX: HANYA indeks sebelum mi (masa lalu)
            past_valid = np.where(~np.isnan(arr[:mi, col]))[0]
            if len(past_valid) == 0:
                continue
            dists = np.abs(past_valid - mi).astype(float)
            nearest = np.argsort(dists)[:k]
            weights = 1.0 / (dists[nearest] + 1e-8)
            arr[mi, col] = np.nansum(arr[past_valid[nearest], col] * weights) / weights.sum()
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


# ============================================================
# METODE 3: Spatio-Temporal KNN Forward-Only (NOVELTY)
# FIX: Sebelumnya menggunakan delta positif (+1, +2, +3) yang
#      berarti mencari harga di HARI SETELAHNYA. Sekarang
#      hanya menggunakan delta negatif (hari sebelumnya).
#      Komponen spatial (hari sama, provinsi tetangga) tetap
#      dipertahankan karena bukan informasi temporal masa depan.
# ============================================================
def impute_spatiotemporal_knn(df, alpha=0.5, k=K_KNN):
    """Forward-only ST-KNN — hanya gunakan hari yang SUDAH LEWAT
    dan provinsi tetangga di hari yang sama (spatial, bukan temporal)."""
    arr = df.values.copy().astype(float)
    n_rows, n_cols = arr.shape
    temp_max = float(n_rows)

    for col in range(n_cols):
        missing_rows = np.where(np.isnan(arr[:, col]))[0]
        if len(missing_rows) == 0:
            continue

        near_prov = NEAREST_PROVS[col][1:11]

        for mi in missing_rows:
            candidates = []

            # (A) Hari yang sama, provinsi terdekat — OK (spatial, bukan temporal)
            for oc in near_prov:
                v = arr[mi, oc]
                if not np.isnan(v):
                    sd = DIST_MATRIX[col, oc] / DIST_MAX
                    candidates.append(((1 - alpha) * sd, v))

            # (B) FIX: HANYA hari SEBELUMNYA (negative delta only)
            #      Sebelumnya: [1, -1, 2, -2, 3, -3] ← pakai masa depan!
            for delta in [1, 2, 3, 5, 7, 14]:
                ri = mi - delta
                if 0 <= ri < n_rows and not np.isnan(arr[ri, col]):
                    td = abs(delta) / temp_max
                    candidates.append((alpha * td, arr[ri, col]))

            # (C) FIX: Hari sebelum + provinsi terdekat (negative delta only)
            #      Sebelumnya: [1, -1, 2, -2] ← pakai masa depan!
            for delta in [1, 2, 3]:
                ri = mi - delta
                if 0 <= ri < n_rows:
                    td = abs(delta) / temp_max
                    for oc in near_prov[:5]:
                        v = arr[ri, oc]
                        if not np.isnan(v):
                            sd = DIST_MATRIX[col, oc] / DIST_MAX
                            candidates.append((alpha * td + (1 - alpha) * sd, v))

            if candidates:
                candidates.sort(key=lambda x: x[0])
                top_k = candidates[:k]
                weights = np.array([1.0 / (c[0] + 1e-8) for c in top_k])
                arr[mi, col] = np.average([c[1] for c in top_k], weights=weights)

    return pd.DataFrame(arr, index=df.index, columns=df.columns)


# ============================================================
# METODE 4: MICE (Forward-Only)
# FIX: Sebelumnya fit_transform pada SELURUH data (train + test).
#      Sekarang fit HANYA pada TRAIN portion (80% awal), lalu
#      transform seluruh data. Relasi antar-provinsi dipelajari
#      hanya dari periode training.
# ============================================================
def impute_mice(df):
    """Forward-only MICE — fit pada train (80% awal), transform seluruh data."""
    train_end = int(len(df) * TRAIN_RATIO)
    train_df = df.iloc[:train_end]
    test_df = df.iloc[train_end:]

    imputer = IterativeImputer(max_iter=MICE_MAX_ITER, random_state=42)
    train_arr = imputer.fit_transform(train_df)  # FIX: fit HANYA train

    if len(test_df) > 0:
        test_arr = imputer.transform(test_df)  # transform test pakai model dari train
        arr = np.vstack([train_arr, test_arr])
    else:
        arr = train_arr

    return pd.DataFrame(arr, index=df.index, columns=df.columns)


# ============================================================
# METODE 5: Transformer Imputation (Forward-Only + Causal)
# FIX: 1. Mean/std dihitung HANYA dari train portion
#      2. Model dilatih pada SELURUH sequence, tapi loss hanya
#         dihitung pada posisi train (80% awal)
#      3. Menggunakan CAUSAL ATTENTION MASK agar setiap posisi
#         hanya bisa attend ke posisi sebelumnya (tidak bisa
#         "melihat ke depan")
#      4. Position encoding dinamis (bukan hardcoded 2280)
# ============================================================
class TransformerImputer(nn.Module):
    def __init__(self, n_features, max_len, d_model=16, nhead=2, n_layers=1, dim_ff=32):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        # FIX: max_len sekarang dinamis, bukan hardcoded 2280
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, nhead, dim_ff, batch_first=True, dropout=0.05)
        self.enc = nn.TransformerEncoder(layer, n_layers)
        self.out = nn.Linear(d_model, n_features)

    def forward(self, x, causal=True):
        seq_len = x.size(1)
        h = self.proj(x) + self.pos[:, :seq_len, :]
        if causal:
            # FIX: Causal mask — posisi i hanya bisa attend ke posisi <= i
            mask = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
            h = self.enc(h, mask=mask)
        else:
            h = self.enc(h)
        return self.out(h)


def impute_transformer(df, epochs=10):
    """Forward-only Transformer — train loss hanya pada train portion,
    dengan causal attention agar tidak ada informasi masa depan yang bocor."""
    arr = df.values.copy().astype(float)
    mask = np.isnan(arr)
    if not mask.any():
        return df.copy()

    train_end = int(len(df) * TRAIN_RATIO)

    # FIX 1: Hitung mean/std HANYA dari train data
    train_arr = arr[:train_end]
    mean = np.nanmean(train_arr, axis=0)
    std = np.nanstd(train_arr, axis=0) + 1e-8

    # Normalisasi seluruh data dengan mean/std dari train
    full_normed = (np.where(mask, mean, arr) - mean) / std

    # FIX 2: max_len dinamis sesuai panjang data
    model = TransformerImputer(arr.shape[1], max_len=arr.shape[0])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.MSELoss()

    x = torch.FloatTensor(full_normed).unsqueeze(0)  # (1, seq_len, n_features)

    # FIX 3: Loss hanya dihitung pada train portion (posisi yang diketahui di train)
    train_known = ~mask[:train_end]  # boolean mask: (train_len, n_features)
    y_known = torch.FloatTensor(full_normed[:train_end][train_known])

    # Buat tensor mask untuk loss: True pada posisi train yang diketahui
    loss_mask = torch.zeros(arr.shape[0], arr.shape[1], dtype=torch.bool)
    loss_mask[:train_end] = torch.BoolTensor(train_known)

    model.train()
    for ep in range(epochs):
        opt.zero_grad()
        out = model(x, causal=True).squeeze(0)  # (seq_len, n_features)
        loss = crit(out[loss_mask], y_known)  # loss HANYA pada train known
        loss.backward()
        opt.step()

    # Apply model ke seluruh data (causal attention memastikan tidak ada leakage)
    model.eval()
    with torch.no_grad():
        result = model(x, causal=True).squeeze(0).numpy() * std + mean

    arr[mask] = result[mask]
    return pd.DataFrame(arr, index=df.index, columns=df.columns)


# ============================================================
# EVALUASI (struktur tetap sama, tapi sekarang mengevaluasi
#           metode forward-only yang lebih realistis)
# ============================================================
def calc_impute_metrics(true_vals, pred_vals):
    rmse = sqrt(mean_squared_error(true_vals, pred_vals))
    mae = mean_absolute_error(true_vals, pred_vals)
    mape = np.mean(np.abs((true_vals - pred_vals) / (true_vals + 1e-8))) * 100
    return {"RMSE": round(rmse, 2), "MAE": round(mae, 2), "MAPE": round(mape, 2)}


def holdout_evaluate(df, method_fn, method_name):
    known_mask = ~df.isna()
    known_coords = np.argwhere(known_mask.values)
    n_sample = int(len(known_coords) * 0.10)
    rng = np.random.RandomState(42)
    rng.shuffle(known_coords)
    sample_idx = known_coords[:n_sample]

    arr_sim = df.values.copy().astype(float)
    true_vals = arr_sim[sample_idx[:, 0], sample_idx[:, 1]].copy()
    arr_sim[sample_idx[:, 0], sample_idx[:, 1]] = np.nan
    df_sim = pd.DataFrame(arr_sim, index=df.index, columns=df.columns)

    df_imputed = method_fn(df_sim)
    pred_vals = df_imputed.values[sample_idx[:, 0], sample_idx[:, 1]]

    valid = ~(np.isnan(true_vals) | np.isnan(pred_vals))
    if valid.sum() == 0:
        return {"Method": method_name, "RMSE": np.nan, "MAE": np.nan, "MAPE": np.nan}

    m = calc_impute_metrics(true_vals[valid], pred_vals[valid])
    m["Method"] = method_name
    return m


def find_best_alpha(df):
    best_a, best_rmse = 0.5, np.inf
    for a in ALPHA_GRID:
        r = holdout_evaluate(df, lambda d, a=a: impute_spatiotemporal_knn(d, alpha=a), f"st_knn_a{a}")
        if not np.isnan(r["RMSE"]) and r["RMSE"] < best_rmse:
            best_rmse = r["RMSE"]
            best_a = a
    return best_a


# ============================================================
# VISUALISASI (tidak berubah)
# ============================================================
def fig_imputation_comparison(eval_results):
    df_eval = pd.DataFrame(eval_results)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for idx, metric in enumerate(["RMSE", "MAE", "MAPE"]):
        avg = df_eval.groupby("Method")[metric].mean().sort_values()
        bars = axes[idx].bar(range(len(avg)), avg.values, color=COLORS[:len(avg)])
        axes[idx].set_xticks(range(len(avg)))
        axes[idx].set_xticklabels(avg.index, rotation=30, ha="right", fontsize=8)
        axes[idx].set_title(metric, fontsize=12, fontweight="bold")
        axes[idx].set_ylabel(metric)
        axes[idx].grid(axis="y", alpha=0.3)
        for bar, v in zip(bars, avg.values):
            axes[idx].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * avg.max(),
                          f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    fig.suptitle("Imputation Method Comparison (Forward-Only, Hold-out Evaluation)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_imputation_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig5_imputation_comparison.png")


def fig_imputation_example(data, commodity_name="rice"):
    df = data[commodity_name].copy()
    prov = "Kalimantan Utara"
    series = df[prov]
    missing_idx = series[series.isna()].index
    if len(missing_idx) == 0:
        return

    mid = missing_idx[len(missing_idx) // 2]
    show_start = mid - pd.Timedelta(days=14)
    show_end = mid + pd.Timedelta(days=14)
    window = series[show_start:show_end]

    filled_linear = impute_linear(df)[prov][show_start:show_end]
    filled_stknn = impute_spatiotemporal_knn(df, alpha=0.5)[prov][show_start:show_end]
    filled_mice = impute_mice(df)[prov][show_start:show_end]

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(window.index, window.values, "o", color="gray", markersize=3, label="Original (with gaps)")
    ax.plot(filled_linear.index, filled_linear.values, "-", color=COLORS[0], linewidth=1, label="Linear (Forward-Only)")
    ax.plot(filled_mice.index, filled_mice.values, "-", color=COLORS[1], linewidth=1, label="MICE (Train-Fit)")
    ax.plot(filled_stknn.index, filled_stknn.values, "-", color=COLORS[2], linewidth=1, label="ST-KNN (Forward-Only, Proposed)")
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Price (IDR/kg)", fontsize=10)
    ax.set_title(f"Imputation Example: {prov} - {COMMODITY_MAP[commodity_name]}", fontsize=12, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig6_imputation_example.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig6_imputation_example.png")


# ============================================================
# MAIN
# ============================================================
def main():
    print("Step 3: Imputasi missing value (forward-only)...")
    print("  [FIX] Semua metode sekarang hanya menggunakan data masa lalu")

    data = {}
    for name in SHEET_NAMES:
        data[name] = pd.read_csv(os.path.join(CSV_DIR, f"{name}.csv"), index_col="date", parse_dates=True)

    all_eval = []
    best_per_commodity = {}

    for name in SHEET_NAMES:
        print(f"\n  {COMMODITY_MAP[name]}")
        df = data[name]

        print(f"    Alpha search...", end=" ", flush=True)
        best_alpha = find_best_alpha(df)
        print(f"best={best_alpha}")

        methods = [
            ("Linear", lambda d: impute_linear(d)),
            ("Temporal KNN", lambda d: impute_temporal_knn(d)),
            ("ST-KNN", lambda d: impute_spatiotemporal_knn(d, alpha=best_alpha)),
            ("MICE", lambda d: impute_mice(d)),
            ("Transformer", lambda d: impute_transformer(d)),
        ]

        commodity_eval = []
        best_rmse, best_m = np.inf, "Linear"
        for m_name, m_fn in methods:
            print(f"    {m_name}...", end=" ", flush=True)
            result = holdout_evaluate(df, m_fn, m_name)
            commodity_eval.append({**result, "Commodity": COMMODITY_MAP[name]})
            print(f"RMSE={result['RMSE']:.2f}")
            if not np.isnan(result["RMSE"]) and result["RMSE"] < best_rmse:
                best_rmse = result["RMSE"]
                best_m = m_name

        best_per_commodity[name] = (best_m, best_alpha)
        all_eval.extend(commodity_eval)

        print(f"    Best: {best_m}")
        for m_name, m_fn in methods:
            if m_name == best_m:
                df_imp = m_fn(df)
                break
        df_imp.to_csv(os.path.join(CSV_DIR, f"{name}_imputed.csv"))

    pd.DataFrame(all_eval).to_csv(os.path.join(TBL_DIR, "imputation_evaluation.csv"), index=False)
    pd.DataFrame([
        {"Commodity": COMMODITY_MAP[k], "Best_Method": v[0], "Best_Alpha": v[1]}
        for k, v in best_per_commodity.items()
    ]).to_csv(os.path.join(TBL_DIR, "best_imputation_method.csv"), index=False)

    fig_imputation_comparison(all_eval)
    fig_imputation_example(data, "rice")
    print("\nStep 3 selesai.")


if __name__ == "__main__":
    main()