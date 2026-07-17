"""
Step 2: Exploratory Data Analysis.
Output: tabel missing value, heatmap, time series, distribusi hari.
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

from config import *

def load_all():
    data = {}
    for name in SHEET_NAMES:
        data[name] = pd.read_csv(os.path.join(CSV_DIR, f"{name}.csv"), index_col="date", parse_dates=True)
    return data

def missing_stats(data):
    all_stats = []
    for name in SHEET_NAMES:
        df = data[name]
        for prov in PROVINCES:
            n_miss = df[prov].isna().sum()
            all_stats.append({
                "Commodity": COMMODITY_MAP[name],
                "Province": prov,
                "Missing_Count": n_miss,
                "Total_Rows": len(df),
                "Missing_Pct": round(n_miss / len(df) * 100, 2),
            })
    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(os.path.join(TBL_DIR, "missing_value_statistics.csv"), index=False)
    return stats_df

def fig_missing_heatmap(data):
    pivot = {}
    for name in SHEET_NAMES:
        df = data[name]
        pivot[COMMODITY_MAP[name]] = (df.isna().sum() / len(df) * 100).round(2)
    df_pivot = pd.DataFrame(pivot, index=PROVINCES)

    fig, ax = plt.subplots(figsize=(14, 10))
    im = ax.imshow(df_pivot.values, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(COMMODITY_MAP)))
    ax.set_xticklabels(list(COMMODITY_MAP.values()), rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(PROVINCES)))
    ax.set_yticklabels(PROVINCES, fontsize=7)
    ax.set_title("Missing Value Proportion (%) by Province and Commodity", fontsize=12, fontweight="bold")
    for i in range(len(PROVINCES)):
        for j in range(len(COMMODITY_MAP)):
            v = df_pivot.values[i, j]
            if v > 0:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 4 else "black")
    plt.colorbar(im, ax=ax, label="Missing %", shrink=0.8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_missing_heatmap.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig1_missing_heatmap.png")

def fig_missing_top_provinces(stats_df):
    top = stats_df.groupby("Province")["Missing_Count"].sum().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(range(len(top)), top.values, color=COLORS[0])
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top.index, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Total Missing Values (across all commodities)", fontsize=10)
    ax.set_title("Top 10 Provinces with Highest Missing Values", fontsize=12, fontweight="bold")
    for i, v in enumerate(top.values):
        ax.text(v + 5, i, str(v), va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_missing_top_provinces.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig2_missing_top_provinces.png")

def fig_time_series_sample(data):
    sample = ["rice", "red_chili", "shallot"]
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    for idx, name in enumerate(sample):
        df = data[name]
        national = df.mean(axis=1)
        axes[idx].plot(national.index, national.values, linewidth=0.6, color=COLORS[idx])
        axes[idx].set_ylabel("Price (IDR/kg)", fontsize=9)
        axes[idx].set_title(COMMODITY_MAP[name], fontsize=11, fontweight="bold")
        axes[idx].grid(True, alpha=0.3)
    axes[-1].set_xlabel("Date", fontsize=10)
    fig.suptitle("National Average Price Time Series (Selected Commodities)", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_time_series_sample.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig3_time_series_sample.png")

def fig_day_of_week(data):
    df = data[SHEET_NAMES[0]]
    counts = df.index.dayofweek.value_counts().sort_index()
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(7), [counts.get(i, 0) for i in range(7)], color=COLORS[0])
    ax.set_xticks(range(7))
    ax.set_xticklabels(day_labels, fontsize=10)
    ax.set_xlabel("Day of Week", fontsize=10)
    ax.set_ylabel("Number of Observations", fontsize=10)
    ax.set_title("Distribution of Observations by Day of Week", fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_day_of_week.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig4_day_of_week.png")
    print(f"\nRentang data: {df.index.min().date()} s/d {df.index.max().date()}")
    print(f"Total hari observasi: {len(df)}")

def dataset_summary(data):
    rows = []
    for name in SHEET_NAMES:
        df = data[name]
        national = df.mean(axis=1)
        rows.append({
            "Commodity": COMMODITY_MAP[name],
            "Observations": len(df),
            "Missing_Total": int(df.isna().sum().sum()),
            "Missing_Pct": round(df.isna().sum().sum() / df.size * 100, 2),
            "Mean_Price": round(national.mean(), 0),
            "Std_Price": round(national.std(), 0),
            "Min_Price": round(national.min(), 0),
            "Max_Price": round(national.max(), 0),
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(TBL_DIR, "dataset_summary.csv"), index=False)
    print("\nRingkasan dataset:")
    print(summary.to_string(index=False))

def main():
    print("Step 2: EDA...")
    data = load_all()
    stats = missing_stats(data)
    fig_missing_heatmap(data)
    fig_missing_top_provinces(stats)
    fig_time_series_sample(data)
    fig_day_of_week(data)
    dataset_summary(data)
    print("Step 2 selesai.")

if __name__ == "__main__":
    main()