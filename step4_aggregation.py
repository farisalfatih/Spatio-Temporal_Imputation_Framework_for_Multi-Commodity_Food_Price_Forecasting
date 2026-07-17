"""
Step 4: Agregasi nasional — rata-rata 34 provinsi per komoditas per hari.
Output: CSV harga nasional + time series plot.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Liberation Sans"]
plt.rcParams["axes.unicode_minus"] = False

from config import *

def main():
    print("Step 4: Agregasi nasional...")

    all_national = {}
    for name in SHEET_NAMES:
        df = pd.read_csv(os.path.join(CSV_DIR, f"{name}_imputed.csv"), index_col="date", parse_dates=True)
        national = df.mean(axis=1)
        national.name = COMMODITY_MAP[name]
        national.to_csv(os.path.join(CSV_DIR, f"{name}_national.csv"), header=True)
        all_national[COMMODITY_MAP[name]] = national
        print(f"  {COMMODITY_MAP[name]}: {len(national)} hari, mean={national.mean():.0f}")

    df_all = pd.DataFrame(all_national)
    df_all.to_csv(os.path.join(CSV_DIR, "national_all_commodities.csv"))

    # 10 komoditas dalam grid
    fig, axes = plt.subplots(5, 2, figsize=(16, 20))
    for idx, name in enumerate(SHEET_NAMES):
        ax = axes[idx // 2, idx % 2]
        series = all_national[COMMODITY_MAP[name]]
        ax.plot(series.index, series.values, linewidth=0.5, color=COLORS[idx])
        ax.set_title(COMMODITY_MAP[name], fontsize=11, fontweight="bold")
        ax.set_ylabel("IDR/kg", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis="x", labelsize=7)
    fig.suptitle("National Average Price - All 10 Commodities (Post-Imputation)", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig7_national_all_commodities.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig7_national_all_commodities.png")

    # 4 komoditas kunci
    fig, ax = plt.subplots(figsize=(14, 6))
    highlight = ["rice", "red_chili", "chicken_eggs", "beef"]
    for i, name in enumerate(highlight):
        s = all_national[COMMODITY_MAP[name]]
        ax.plot(s.index, s.values, linewidth=0.6, label=COMMODITY_MAP[name], color=COLORS[i])
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Price (IDR/kg)", fontsize=10)
    ax.set_title("National Average Price - Key Commodities Comparison", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig8_national_key_commodities.png"), dpi=300, bbox_inches="tight")
    plt.close()
    print("  -> fig8_national_key_commodities.png")

    print("Step 4 selesai.")

if __name__ == "__main__":
    main()