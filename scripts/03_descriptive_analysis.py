"""
03_descriptive_analysis.py

Analisis statistik deskriptif hasil eksperimen klasifikasi
keaslian uang kertas menggunakan SVM.

Faktor penelitian:
A. Normalisasi:
   - StandardScaler
   - MinMaxScaler
   - RobustScaler

B. Rasio data pelatihan:
   - 60:40
   - 70:30
   - 80:20

Total eksperimen:
3 x 3 x 12 = 108 eksperimen.

Output:
results/descriptive/
    descriptive_by_treatment.csv
    descriptive_by_normalization.csv
    descriptive_by_ratio.csv
    overall_summary.csv
    partition_consistency.csv
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats


# ============================================================
# 1. KONFIGURASI DIREKTORI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "experiment"
    / "experiment_results.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "descriptive"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. KONFIGURASI EKSPERIMEN
# ============================================================

EXPECTED_NORMALIZATION = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler"
]

EXPECTED_RATIOS = [
    "60:40",
    "70:30",
    "80:20"
]

EXPECTED_REPETITIONS = 12

EXPECTED_EXPERIMENTS = (
    len(EXPECTED_NORMALIZATION)
    * len(EXPECTED_RATIOS)
    * EXPECTED_REPETITIONS
)

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "training_time"
]

CONFIDENCE_LEVEL = 0.95


# ============================================================
# 3. MEMBACA DATA EKSPERIMEN
# ============================================================

def load_experiment_data():
    """
    Membaca hasil eksperimen dari CSV.
    """

    print("=" * 65)
    print("ANALISIS STATISTIK DESKRIPTIF")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File hasil eksperimen tidak ditemukan:\n{INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("\n[INFO] Dataset berhasil dibaca.")
    print(f"Jumlah baris : {len(df)}")
    print(f"Jumlah kolom : {len(df.columns)}")

    return df


# ============================================================
# 4. VALIDASI DATA
# ============================================================

def validate_data(df):
    """
    Memvalidasi struktur dan kelengkapan hasil eksperimen.
    """

    print("\n" + "=" * 65)
    print("VALIDASI DATA EKSPERIMEN")
    print("=" * 65)

    required_columns = [
        "split_id",
        "partition_id",
        "normalisasi",
        "rasio",
        "random_state",
        "n_train",
        "n_test",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "training_time"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom berikut tidak ditemukan: {missing_columns}"
        )

    # Memeriksa jumlah eksperimen
    if len(df) != EXPECTED_EXPERIMENTS:
        raise ValueError(
            f"Jumlah eksperimen tidak sesuai. "
            f"Seharusnya {EXPECTED_EXPERIMENTS}, "
            f"ditemukan {len(df)}."
        )

    print("[OK] Jumlah eksperimen sesuai.")

    # Memeriksa nilai kosong
    missing_values = df[required_columns].isnull().sum()

    if missing_values.sum() > 0:
        print("\n[ERROR] Ditemukan nilai kosong:")
        print(missing_values[missing_values > 0])

        raise ValueError(
            "Analisis dihentikan karena terdapat nilai kosong."
        )

    print("[OK] Tidak ditemukan nilai kosong.")

    # Memeriksa metode normalisasi
    actual_normalization = set(df["normalisasi"].unique())
    expected_normalization = set(EXPECTED_NORMALIZATION)

    if actual_normalization != expected_normalization:
        raise ValueError(
            "Daftar metode normalisasi tidak sesuai."
        )

    print("[OK] Tiga metode normalisasi tersedia.")

    # Memeriksa rasio data
    actual_ratios = set(df["rasio"].unique())
    expected_ratios = set(EXPECTED_RATIOS)

    if actual_ratios != expected_ratios:
        raise ValueError(
            "Daftar rasio data tidak sesuai."
        )

    print("[OK] Tiga rasio pembagian data tersedia.")

    # Memeriksa jumlah pengulangan setiap perlakuan
    treatment_counts = (
        df.groupby(["normalisasi", "rasio"])
        .size()
    )

    if not (treatment_counts == EXPECTED_REPETITIONS).all():
        print("\n[ERROR] Jumlah pengulangan perlakuan:")
        print(treatment_counts)

        raise ValueError(
            "Setiap kombinasi perlakuan harus memiliki "
            f"{EXPECTED_REPETITIONS} pengulangan."
        )

    print("[OK] Setiap kombinasi perlakuan memiliki 12 pengulangan.")

    # Memeriksa nilai metrik numerik
    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric],
            errors="coerce"
        )

        if df[metric].isnull().any():
            raise ValueError(
                f"Metrik {metric} mengandung nilai nonnumerik."
            )

        if not np.isfinite(df[metric]).all():
            raise ValueError(
                f"Metrik {metric} mengandung nilai tidak terhingga."
            )

    # Validasi rentang metrik klasifikasi
    classification_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]

    for metric in classification_metrics:
        if not df[metric].between(0, 1).all():
            raise ValueError(
                f"Nilai {metric} harus berada pada rentang 0 sampai 1."
            )

    if (df["training_time"] < 0).any():
        raise ValueError(
            "Training time tidak boleh bernilai negatif."
        )

    print("[OK] Seluruh metrik memiliki nilai yang valid.")

    print("\nRingkasan jumlah eksperimen:")
    print(treatment_counts)

    print("\n[INFO] Validasi data selesai.")


# ============================================================
# 5. FUNGSI STATISTIK DESKRIPTIF
# ============================================================

def calculate_descriptive_statistics(data, metric):
    """
    Menghitung statistik deskriptif dan interval kepercayaan 95%.
    """

    values = data[metric].dropna()

    n = len(values)

    mean_value = values.mean()
    std_value = values.std(ddof=1)
    variance_value = values.var(ddof=1)

    median_value = values.median()
    minimum_value = values.min()
    maximum_value = values.max()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    # Interval kepercayaan 95%
    if n > 1:
        standard_error = stats.sem(values)

        margin_error = (
            stats.t.ppf(
                (1 + CONFIDENCE_LEVEL) / 2,
                df=n - 1
            )
            * standard_error
        )

        ci_lower = mean_value - margin_error
        ci_upper = mean_value + margin_error

    else:
        standard_error = np.nan
        ci_lower = np.nan
        ci_upper = np.nan

    return {
        "n": n,
        "mean": mean_value,
        "std": std_value,
        "variance": variance_value,
        "median": median_value,
        "min": minimum_value,
        "max": maximum_value,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "standard_error": standard_error,
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper
    }


# ============================================================
# 6. DESKRIPTIF SEMBILAN KOMBINASI PERLAKUAN
# ============================================================

def analyze_by_treatment(df):
    """
    Analisis berdasarkan kombinasi normalisasi dan rasio data.
    """

    print("\n" + "=" * 65)
    print("STATISTIK DESKRIPTIF BERDASARKAN PERLAKUAN")
    print("=" * 65)

    results = []

    grouped = df.groupby(
        ["normalisasi", "rasio"],
        sort=False
    )

    for (normalization, ratio), group in grouped:

        for metric in METRICS:

            descriptive = calculate_descriptive_statistics(
                group,
                metric
            )

            row = {
                "normalisasi": normalization,
                "rasio": ratio,
                "metrik": metric,
                **descriptive
            }

            results.append(row)

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "descriptive_by_treatment.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print("\n[OK] Statistik deskriptif perlakuan disimpan.")
    print(output_file)

    return result_df


# ============================================================
# 7. DESKRIPTIF BERDASARKAN METODE NORMALISASI
# ============================================================

def analyze_by_normalization(df):
    """
    Menghitung statistik deskriptif berdasarkan normalisasi.
    """

    print("\n" + "=" * 65)
    print("STATISTIK BERDASARKAN NORMALISASI")
    print("=" * 65)

    results = []

    grouped = df.groupby(
        "normalisasi",
        sort=False
    )

    for normalization, group in grouped:

        for metric in METRICS:

            descriptive = calculate_descriptive_statistics(
                group,
                metric
            )

            results.append({
                "normalisasi": normalization,
                "metrik": metric,
                **descriptive
            })

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "descriptive_by_normalization.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print("[OK] Statistik berdasarkan normalisasi disimpan.")
    print(output_file)

    return result_df


# ============================================================
# 8. DESKRIPTIF BERDASARKAN RASIO DATA
# ============================================================

def analyze_by_ratio(df):
    """
    Menghitung statistik deskriptif berdasarkan rasio data.
    """

    print("\n" + "=" * 65)
    print("STATISTIK BERDASARKAN RASIO DATA")
    print("=" * 65)

    results = []

    grouped = df.groupby(
        "rasio",
        sort=False
    )

    for ratio, group in grouped:

        for metric in METRICS:

            descriptive = calculate_descriptive_statistics(
                group,
                metric
            )

            results.append({
                "rasio": ratio,
                "metrik": metric,
                **descriptive
            })

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "descriptive_by_ratio.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print("[OK] Statistik berdasarkan rasio disimpan.")
    print(output_file)

    return result_df


# ============================================================
# 9. STATISTIK DESKRIPTIF KESELURUHAN
# ============================================================

def analyze_overall(df):
    """
    Menghitung statistik deskriptif seluruh hasil eksperimen.
    """

    print("\n" + "=" * 65)
    print("STATISTIK DESKRIPTIF KESELURUHAN")
    print("=" * 65)

    results = []

    for metric in METRICS:

        descriptive = calculate_descriptive_statistics(
            df,
            metric
        )

        results.append({
            "metrik": metric,
            **descriptive
        })

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "overall_summary.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print(result_df.to_string(index=False))

    print("\n[OK] Statistik keseluruhan disimpan.")
    print(output_file)

    return result_df


# ============================================================
# 10. VALIDASI KONSISTENSI PARTITION
# ============================================================

def analyze_partition_consistency(df):
    """
    Memeriksa apakah setiap partition menggunakan ketiga
    metode normalisasi.

    Pemeriksaan ini penting karena hasil normalisasi pada
    partition yang sama merupakan pengukuran berpasangan.
    """

    print("\n" + "=" * 65)
    print("PEMERIKSAAN KONSISTENSI PARTITION")
    print("=" * 65)

    partition_summary = (
        df.groupby(
            ["rasio", "partition_id"]
        )
        .agg(
            jumlah_eksperimen=("normalisasi", "size"),
            jumlah_normalisasi=("normalisasi", "nunique"),
            jumlah_test=("n_test", "nunique"),
            jumlah_train=("n_train", "nunique")
        )
        .reset_index()
    )

    partition_summary["konsisten"] = (
        (partition_summary["jumlah_eksperimen"] == 3)
        & (partition_summary["jumlah_normalisasi"] == 3)
        & (partition_summary["jumlah_test"] == 1)
        & (partition_summary["jumlah_train"] == 1)
    )

    output_file = (
        OUTPUT_DIR
        / "partition_consistency.csv"
    )

    partition_summary.to_csv(
        output_file,
        index=False
    )

    if partition_summary["konsisten"].all():

        print(
            "[OK] Seluruh partition menggunakan "
            "tiga metode normalisasi secara konsisten."
        )

    else:

        print(
            "[PERINGATAN] Ditemukan partition yang "
            "tidak konsisten."
        )

        print(
            partition_summary[
                ~partition_summary["konsisten"]
            ]
        )

    print("\nRingkasan partition:")
    print(
        partition_summary.groupby("rasio")[
            "partition_id"
        ].count()
    )

    print("\n[OK] Pemeriksaan partition selesai.")
    print(output_file)

    return partition_summary


# ============================================================
# 11. MENAMPILKAN RINGKASAN HASIL
# ============================================================

def display_treatment_summary(df):
    """
    Menampilkan rata-rata dan standar deviasi
    Accuracy, Precision, Recall, dan F1-score.
    """

    print("\n" + "=" * 75)
    print("RINGKASAN RATA-RATA DAN STANDAR DEVIASI")
    print("=" * 75)

    summary = (
        df.groupby(
            ["normalisasi", "rasio"],
            sort=False
        )[METRICS]
        .agg(["mean", "std"])
        .round(6)
    )

    print(summary.to_string())


# ============================================================
# 12. PROGRAM UTAMA
# ============================================================

def main():

    try:

        # Membaca data
        df = load_experiment_data()

        # Validasi data
        validate_data(df)

        # Analisis berdasarkan perlakuan
        treatment_result = analyze_by_treatment(df)

        # Analisis berdasarkan normalisasi
        normalization_result = analyze_by_normalization(df)

        # Analisis berdasarkan rasio
        ratio_result = analyze_by_ratio(df)

        # Analisis keseluruhan
        overall_result = analyze_overall(df)

        # Pemeriksaan konsistensi partition
        partition_result = analyze_partition_consistency(df)

        # Ringkasan rata-rata dan standar deviasi
        display_treatment_summary(df)

        print("\n" + "=" * 65)
        print("ANALISIS DESKRIPTIF SELESAI")
        print("=" * 65)

        print("\nFile hasil analisis:")

        output_files = [
            "descriptive_by_treatment.csv",
            "descriptive_by_normalization.csv",
            "descriptive_by_ratio.csv",
            "overall_summary.csv",
            "partition_consistency.csv"
        ]

        for filename in output_files:
            print(f"- results/descriptive/{filename}")

        print(
            "\nTotal kombinasi perlakuan : "
            f"{treatment_result['normalisasi'].nunique() * treatment_result['rasio'].nunique()}"
        )

        print(
            "Total eksperimen          : "
            f"{len(df)}"
        )

        print(
            "Total partition           : "
            f"{partition_result['partition_id'].nunique()}"
        )

        print(
            "\nCatatan: statistik deskriptif tidak "
            "menentukan signifikansi pengaruh faktor. "
            "Analisis inferensial dilakukan pada tahap berikutnya."
        )

    except Exception as error:

        print("\n[ERROR] Analisis gagal dijalankan.")
        print(f"Penyebab: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
