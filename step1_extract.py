"""
Step 1: Ekstrak data dari xlsx ke CSV per komoditas.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import openpyxl
import pandas as pd
from datetime import datetime
from config import *

def parse_date(raw):
    if raw is None:
        return None
    s = str(raw).replace(" ", "")
    try:
        return datetime.strptime(s, "%d/%m/%Y")
    except ValueError:
        return None

def extract_sheet(wb, sheet_name):
    ws = wb[sheet_name]
    rows = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        dt = parse_date(row[0])
        if dt is None:
            continue
        values = [row[i+1] for i in range(34)]
        rows.append({"date": dt, **{PROVINCES[i]: values[i] for i in range(34)}})
    return pd.DataFrame(rows).set_index("date")

def main():
    print("Membuka file xlsx...")
    wb = openpyxl.load_workbook(XLSX_PATH)

    for name in SHEET_NAMES:
        print(f"  Ekstrak: {COMMODITY_MAP[name]}")
        df = extract_sheet(wb, name)
        df.index.name = "date"
        out = os.path.join(CSV_DIR, f"{name}.csv")
        df.to_csv(out)
        print(f"    -> {len(df)} baris -> {out}")

    wb.close()
    print("Selesai.")

if __name__ == "__main__":
    main()
