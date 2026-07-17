"""
Konfigurasi utama penelitian prediksi harga bahan pokok Indonesia.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CSV_DIR = os.path.join(OUTPUT_DIR, "csv")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TBL_DIR = os.path.join(OUTPUT_DIR, "tables")
XLSX_PATH = os.path.join(DATA_DIR, "food_commodity_prices.xlsx")

for d in [CSV_DIR, FIG_DIR, TBL_DIR]:
    os.makedirs(d, exist_ok=True)

COMMODITY_MAP = {
    "shallot": "Shallot",
    "garlic": "Garlic",
    "rice": "Rice",
    "red_chili": "Red Chili",
    "birds_eye_chili": "Bird's Eye Chili",
    "chicken_meat": "Chicken Meat",
    "beef": "Beef",
    "granulated_sugar": "Granulated Sugar",
    "cooking_oil": "Cooking Oil",
    "chicken_eggs": "Chicken Eggs",
}
SHEET_NAMES = list(COMMODITY_MAP.keys())

PROVINCES = [
    "Aceh", "Sumatera Utara", "Sumatera Barat", "Riau",
    "Kepulauan Riau", "Jambi", "Bengkulu", "Sumatera Selatan",
    "Kepulauan Bangka Belitung", "Lampung", "Banten", "Jawa Barat",
    "DKI Jakarta", "Jawa Tengah", "DI Yogyakarta", "Jawa Timur",
    "Bali", "Nusa Tenggara Barat", "Nusa Tenggara Timur",
    "Kalimantan Barat", "Kalimantan Selatan", "Kalimantan Tengah",
    "Kalimantan Timur", "Kalimantan Utara", "Gorontalo",
    "Sulawesi Selatan", "Sulawesi Tenggara", "Sulawesi Tengah",
    "Sulawesi Utara", "Sulawesi Barat", "Maluku", "Maluku Utara",
    "Papua", "Papua Barat",
]

COORDINATES = {
    "Aceh": (5.5537, 95.3174),
    "Sumatera Utara": (3.5952, 98.6722),
    "Sumatera Barat": (-0.9471, 100.4172),
    "Riau": (0.5071, 101.4478),
    "Kepulauan Riau": (0.9133, 104.4733),
    "Jambi": (-1.6101, 103.6131),
    "Bengkulu": (-3.8004, 102.2655),
    "Sumatera Selatan": (-2.9761, 104.7754),
    "Kepulauan Bangka Belitung": (-2.1290, 106.1136),
    "Lampung": (-5.4500, 105.2667),
    "Banten": (-6.1200, 106.1503),
    "Jawa Barat": (-6.9175, 107.6191),
    "DKI Jakarta": (-6.2088, 106.8456),
    "Jawa Tengah": (-6.9666, 110.4196),
    "DI Yogyakarta": (-7.7956, 110.3695),
    "Jawa Timur": (-7.2575, 112.7521),
    "Bali": (-8.6500, 115.2167),
    "Nusa Tenggara Barat": (-8.6500, 116.3250),
    "Nusa Tenggara Timur": (-10.1634, 123.6068),
    "Kalimantan Barat": (-0.0263, 109.3425),
    "Kalimantan Selatan": (-3.4428, 114.8361),
    "Kalimantan Tengah": (-1.6815, 113.3825),
    "Kalimantan Timur": (-0.5022, 117.1536),
    "Kalimantan Utara": (2.8500, 117.3667),
    "Gorontalo": (0.5408, 123.0594),
    "Sulawesi Selatan": (-5.1477, 119.4327),
    "Sulawesi Tenggara": (-3.9766, 122.5153),
    "Sulawesi Tengah": (-0.8917, 121.4320),
    "Sulawesi Utara": (1.4748, 124.8421),
    "Sulawesi Barat": (-2.6816, 118.8881),
    "Maluku": (-3.6954, 128.1814),
    "Maluku Utara": (0.7347, 127.8417),
    "Papua": (-2.5916, 140.6690),
    "Papua Barat": (-1.8166, 133.9253),
}

IMPUTE_METHODS = ["linear", "temporal_knn", "spatio_temporal_knn", "mice", "transformer"]
K_KNN = 5
MICE_MAX_ITER = 5
HOLDOUT_FRAC = 0.20
ALPHA_GRID = [0.0, 0.3, 0.5, 0.7, 1.0]

SEQ_LENGTH = 30
HORIZONS = [1, 7, 14]
TRAIN_RATIO = 0.80
N_ENSEMBLE = 3

XGBOOST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
}

LSTM_PARAMS = {
    "epochs": 50,
    "patience": 10,
    "learning_rate": 0.001,
    "batch_size": 64,
}

COLORS = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
]