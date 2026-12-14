from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dataset" / "raw" / "banknote_authentication.csv"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# Mengambil dataset Banknote Authentication resmi dari UCI (dataset ID 267).
dataset = fetch_ucirepo(id=267)
X = dataset.data.features.reset_index(drop=True)
y = dataset.data.targets.reset_index(drop=True)

df = pd.concat([X, y], axis=1)
df.columns = ["variance", "skewness", "curtosis", "entropy", "class"]
df.to_csv(OUTPUT, index=False)

print(f"Dataset tersimpan: {OUTPUT}")
print(f"Jumlah observasi: {len(df)}")
print(f"Jumlah kolom: {len(df.columns)}")
print(f"Nilai kosong: {int(df.isna().sum().sum())}")
print(df.head())
