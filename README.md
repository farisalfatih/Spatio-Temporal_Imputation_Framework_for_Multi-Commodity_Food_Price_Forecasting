# Food Price Forecasting — Indonesia

## Penelitian: Spatio-Temporal Imputation-Aware Multi-Task Framework for Food Commodity Price Forecasting

### Struktur Folder
```
food_price_forecasting/
├── data/                          ← Taruh file xlsx di sini
│   └── food_commodity_prices.xlsx
├── output/
│   ├── csv/                       ← CSV hasil ekstraksi & imputasi
│   ├── figures/                   ← Semua gambar untuk jurnal
│   └── tables/                    ← Tabel evaluasi
├── config.py                      ← Konfigurasi utama
├── main.py                        ← Runner (jalankan ini)
├── step1_extract.py               ← Extract xlsx ke CSV
├── step2_eda.py                   ← EDA & missing value analysis
├── step3_imputation.py            ← 5 metode imputasi + evaluasi
├── step4_aggregation.py           ← Agregasi harga nasional
├── step5_forecasting.py           ← 5 model forecasting + evaluasi
├── step6_shap.py                  ← SHAP analysis & interpretasi
└── requirements.txt
```

### Cara Menjalankan
```bash
pip install -r requirements.txt
python main.py
```

### Jika ingin menjalankan per step
```bash
python step1_extract.py
python step2_eda.py
python step3_imputation.py
python step4_aggregation.py
python step5_forecasting.py
python step6_shap.py
```

### Gambar yang Dihasilkan
| No | File | Deskripsi |
|----|------|-----------|
| 1 | fig1_missing_heatmap.png | Heatmap missing value per provinsi per komoditas |
| 2 | fig2_missing_top_provinces.png | Top 10 provinsi dengan missing terbanyak |
| 3 | fig3_time_series_sample.png | Time series 3 komoditas representatif |
| 4 | fig4_day_of_week.png | Distribusi observasi per hari |
| 5 | fig5_imputation_comparison.png | Perbandingan 5 metode imputasi |
| 6 | fig6_imputation_example.png | Contoh hasil imputasi |
| 7 | fig7_national_all_commodities.png | Time series nasional 10 komoditas |
| 8 | fig8_national_key_commodities.png | Perbandingan 4 komoditas kunci |
| 9 | fig9_forecast_rmse_heatmap.png | Heatmap RMSE per model per komoditas |
| 10 | fig10_prediction_vs_actual.png | Prediksi vs aktual (XGBoost) |
| 11-13 | fig11-13_shap_*.png | SHAP summary, bar, dependence (per komoditas) |
| 14 | fig14_shap_comparison_all.png | Perbandingan SHAP antar komoditas |