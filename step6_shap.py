"""
Step 6: SHAP analysis — feature importance + dependence plots.
Menggunakan XGBoost pada data nasional.

FIX v2: Model XGBoost sekarang dilatih sebagai 1-step ahead
(features[i] -> target[i+1]), konsisten dengan Step 5 forecasting.
Sebelumnya menggunakan 0-step ahead (features[i] -> target[i])
yang menyebabkan target leakage karena rolling mean (rm_w)
mengandung harga di waktu i itu sendiri.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False

import xgboost as xgb
import shap

from config import *
from step5_forecasting import create_features


def shap_analysis(commodity_name):
    series = pd.read_csv(os.path.join(CSV_DIR, f"{commodity_name}_national.csv"),
                         index_col="date", parse_dates=True).iloc[:, 0].dropna()
    feat_df = create_features(series)
    target = feat_df["price"]
    features = feat_df.drop(columns=["price"])

    train_size = int(len(features) * TRAIN_RATIO)

    # ============================================================
    # FIX: 1-step ahead — konsisten dengan Step 5 forecasting
    # ============================================================
    # Sebelumnya (SALAH — target leakage):
    #   X_train = features.iloc[:train_size]
    #   y_train = target.iloc[:train_size]          ← 0-step ahead
    #   model.fit(X_train, y_train)
    #   shap_values = explainer.shap_values(X_test)
    #
    # Masalah: rm_3[i] = mean(price[i-2], price[i-1], price[i])
    #          dan target[i] = price[i]
    #          Jadi rm_3 ≈ target → model "melihat jawaban"
    #
    # Sesudah (BENAR — 1-step ahead):
    #   features[i] → target[i+1]
    #   rm_3[i] = mean(price[i-2], price[i-1], price[i])
    #   target[i+1] = price[i+1]  ← rm_3 TIDAK mengandung target
    # ============================================================
    X_train = features.iloc[:train_size]
    y_train = target.iloc[1:train_size + 1]       # FIX: shift +1 (1-step ahead)
    X_test = features.iloc[train_size:]
    y_test = target.iloc[train_size + 1:]         # test target juga shift +1

    # Pastikan panjang X dan y sama
    min_len = min(len(X_train), len(y_train))
    X_train = X_train.iloc[:min_len]
    y_train = y_train.iloc[:min_len]

    min_len_test = min(len(X_test), len(y_test))
    X_test = X_test.iloc[:min_len_test]
    y_test = y_test.iloc[:min_len_test]

    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Data terlalu pendek setelah alignment")

    model = xgb.XGBRegressor(**XGBOOST_PARAMS, verbosity=0)
    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    return model, X_test, shap_values, explainer


def fig_shap_summary(shap_values, X_test, commodity_name):
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, show=False, max_display=15)
    ax.set_title(f"SHAP Feature Importance (1-Step Ahead) - {COMMODITY_MAP[commodity_name]}",
                 fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"fig11_shap_summary_{commodity_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> fig11_shap_summary_{commodity_name}.png")


def fig_shap_bar(shap_values, X_test, commodity_name):
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False, max_display=15)
    ax.set_title(f"Mean |SHAP Value| (1-Step Ahead) - {COMMODITY_MAP[commodity_name]}",
                 fontsize=13, fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"fig12_shap_bar_{commodity_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> fig12_shap_bar_{commodity_name}.png")


def fig_shap_dependence(shap_values, X_test, commodity_name):
    mean_abs = np.abs(shap_values).mean(axis=0)
    top4_idx = np.argsort(mean_abs)[-4:]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for idx, fi in enumerate(top4_idx):
        ax = axes[idx // 2, idx % 2]
        shap.dependence_plot(fi, shap_values, X_test, show=False, ax=ax)
        ax.set_title(X_test.columns[fi], fontsize=11, fontweight="bold")
    fig.suptitle(f"SHAP Dependence Plots (1-Step Ahead) - {COMMODITY_MAP[commodity_name]}",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"fig13_shap_dependence_{commodity_name}.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  -> fig13_shap_dependence_{commodity_name}.png")


def fig_shap_comparison(all_importance):
    df_imp = pd.DataFrame(all_importance)
    top_features = df_imp.groupby("Feature")["Mean_SHAP"].mean().sort_values(ascending=False).head(8).index

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(top_features))
    width = 0.08
    for i, name in enumerate(SHEET_NAMES):
        vals = []
        for f in top_features:
            row = df_imp[(df_imp["Commodity"] == COMMODITY_MAP[name]) & (df_imp["Feature"] == f)]
            vals.append(row["Mean_SHAP"].values[0] if len(row) > 0 else 0)
        ax.bar(x + i * width, vals, width, label=COMMODITY_MAP[name], color=COLORS[i], alpha=0.85)

    ax.set_xticks(x + width * 4.5)
    ax.set_xticklabels(top_features, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Mean |SHAP Value|", fontsize=10)
    ax.set_title("Top Feature Importance Across All Commodities (1-Step Ahead)", fontsize=13, fontweight="bold")
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig14_shap_comparison_all.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig14_shap_comparison_all.png")


def main():
    print("Step 6: SHAP Analysis (1-Step Ahead)...")
    print("  [FIX] Model 1-step ahead — konsisten dengan forecasting")
    all_importance = []

    full_analysis = ["rice", "red_chili", "chicken_eggs"]
    for name in full_analysis:
        print(f"\n  {COMMODITY_MAP[name]}:")
        model, X_test, shap_values, explainer = shap_analysis(name)
        fig_shap_summary(shap_values, X_test, name)
        fig_shap_bar(shap_values, X_test, name)
        fig_shap_dependence(shap_values, X_test, name)

        mean_abs = np.abs(shap_values).mean(axis=0)
        for i, feat in enumerate(X_test.columns):
            all_importance.append({
                "Commodity": COMMODITY_MAP[name],
                "Feature": feat,
                "Mean_SHAP": round(mean_abs[i], 4),
            })

    for name in SHEET_NAMES:
        if name in full_analysis:
            continue
        print(f"  {COMMODITY_MAP[name]} (ringkas)...", end=" ")
        try:
            model, X_test, shap_values, explainer = shap_analysis(name)
            mean_abs = np.abs(shap_values).mean(axis=0)
            for i, feat in enumerate(X_test.columns):
                all_importance.append({
                    "Commodity": COMMODITY_MAP[name],
                    "Feature": feat,
                    "Mean_SHAP": round(mean_abs[i], 4),
                })
            print("ok")
        except Exception as e:
            print(f"gagal: {e}")

    pd.DataFrame(all_importance).to_csv(os.path.join(TBL_DIR, "shap_feature_importance.csv"), index=False)
    fig_shap_comparison(all_importance)
    print("\nStep 6 selesai.")


if __name__ == "__main__":
    main()