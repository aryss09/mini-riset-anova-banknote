from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "dataset/raw/banknote_authentication.csv"
OUTPUT = ROOT / "dataset/processed/dataset_audit.csv"

def main():
    if not SOURCE.exists() or SOURCE.stat().st_size == 0:
        raise FileNotFoundError(f"Dataset belum tersedia: {SOURCE}")
    df = pd.read_csv(SOURCE)
    audit = [
        ("jumlah_baris", len(df)),
        ("jumlah_kolom", len(df.columns)),
        ("nilai_kosong", int(df.isna().sum().sum())),
        ("duplikasi", int(df.duplicated().sum())),
    ]
    pd.DataFrame(audit, columns=["item", "nilai"]).to_csv(OUTPUT, index=False)
    print(pd.DataFrame(audit, columns=["item", "nilai"]))

if __name__ == "__main__":
    main()
