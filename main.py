"""
Runner utama — jalankan semua step secara berurutan.
"""
import subprocess
import sys
import os

BASE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("Step 1: Extract xlsx -> CSV", "step1_extract.py"),
    ("Step 2: EDA", "step2_eda.py"),
    ("Step 3: Imputasi", "step3_imputation.py"),
    ("Step 4: Agregasi Nasional", "step4_aggregation.py"),
    ("Step 5: Forecasting", "step5_forecasting.py"),
    ("Step 6: SHAP Analysis", "step6_shap.py"),
]

def main():
    print("=" * 60)
    print("PREDIKSI HARGA BAHAN POKOK INDONESIA")
    print("Spatio-Temporal Imputation-Aware Framework")
    print("=" * 60)

    for label, script in STEPS:
        print(f"\n{'=' * 60}")
        print(f">>> {label}")
        print(f"{'=' * 60}")
        result = subprocess.run(
            [sys.executable, os.path.join(BASE, script)],
            capture_output=True, text=True, timeout=3600
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"ERROR di {script}:")
            print(result.stderr)
            print("\nMenghentikan eksekusi. Perbaiki error lalu jalankan ulang.")
            break

    print("\n" + "=" * 60)
    print("SEMUA STEP SELESAI")
    print("=" * 60)
    print(f"\nOutput ada di folder: {os.path.join(BASE, 'output')}")

if __name__ == "__main__":
    main()