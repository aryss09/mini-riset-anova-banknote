
"""
05_validate_confusion_matrix.py

Validasi confusion matrix untuk 108 eksperimen
klasifikasi keaslian uang kertas menggunakan SVM.

Pemeriksaan:
1. Format confusion matrix 2x2.
2. Jumlah seluruh elemen sama dengan n_test.
3. Jumlah prediksi benar dan salah.
4. Rekonstruksi Accuracy.
5. Rekonstruksi Macro Precision.
6. Rekonstruksi Macro Recall.
7. Rekonstruksi Macro F1-score.
8. Konsistensi metrik dengan experiment_results.csv.

Output:
results/validation/
    confusion_matrix_validation.csv
    confusion_matrix_summary.csv
"""

from pathlib import Path
import ast
import re
import sys

import numpy as np
import pandas as pd


# ============================================================
# 1. KONFIGURASI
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
    / "validation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EXPECTED_EXPERIMENTS = 108

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

TOLERANCE = 1e-6


# ============================================================
# 2. MEMBACA DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("VALIDASI CONFUSION MATRIX")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File eksperimen tidak ditemukan: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("\n[INFO] File eksperimen berhasil dibaca.")
    print(f"Jumlah baris : {len(df)}")
    print(f"Jumlah kolom : {len(df.columns)}")

    return df


# ============================================================
# 3. VALIDASI STRUKTUR DATA
# ============================================================

def validate_structure(df):

    required_columns = [
        "split_id",
        "partition_id",
        "normalisasi",
        "rasio",
        "n_test",
        "confusion_matrix"
    ] + METRICS

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom tidak ditemukan: {missing_columns}"
        )

    if len(df) != EXPECTED_EXPERIMENTS:
        raise ValueError(
            f"Jumlah eksperimen seharusnya "
            f"{EXPECTED_EXPERIMENTS}, ditemukan {len(df)}."
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Terdapat nilai kosong pada kolom yang diperlukan."
        )

    for column in ["n_test"] + METRICS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

        if df[column].isnull().any():
            raise ValueError(
                f"Kolom {column} mengandung nilai nonnumerik."
            )

    if (df["n_test"] <= 0).any():
        raise ValueError(
            "Jumlah data pengujian harus lebih besar dari nol."
        )

    print("[OK] Struktur data valid.")
    print("[OK] Jumlah eksperimen sesuai.")

    return df


# ============================================================
# 4. PARSING CONFUSION MATRIX
# ============================================================

def parse_confusion_matrix(value):

    """
    Mengubah representasi confusion matrix dari CSV
    menjadi array NumPy berukuran 2x2.

    Mendukung format:
    [[100, 0], [0, 200]]

    dan format string NumPy:
    [[100   0]
     [  0 200]]
    """

    if isinstance(value, np.ndarray):

        matrix = value

    elif isinstance(value, (list, tuple)):

        matrix = np.asarray(value)

    else:

        text = str(value).strip()

        if not text:
            raise ValueError(
                "Confusion matrix kosong."
            )

        # Percobaan pertama: format literal Python.
        try:

            parsed = ast.literal_eval(text)

            matrix = np.asarray(parsed)

        except (ValueError, SyntaxError):

            # Percobaan kedua: format string NumPy.
            numbers = re.findall(
                r"-?\d+",
                text
            )

            if len(numbers) != 4:
                raise ValueError(
                    f"Format confusion matrix tidak valid: {text}"
                )

            matrix = np.asarray(
                [int(number) for number in numbers]
            ).reshape(2, 2)

    if matrix.shape != (2, 2):
        raise ValueError(
            f"Confusion matrix harus 2x2, "
            f"ditemukan {matrix.shape}."
        )

    if not np.issubdtype(matrix.dtype, np.number):
        raise ValueError(
            "Confusion matrix harus berisi angka."
        )

    if not np.isfinite(matrix).all():
        raise ValueError(
            "Confusion matrix mengandung nilai tidak terhingga."
        )

    if (matrix < 0).any():
        raise ValueError(
            "Confusion matrix tidak boleh memiliki nilai negatif."
        )

    if not np.equal(matrix, np.floor(matrix)).all():
        raise ValueError(
            "Jumlah confusion matrix harus berupa bilangan bulat."
        )

    return matrix.astype(int)


# ============================================================
# 5. MENGHITUNG METRIK DARI CONFUSION MATRIX
# ============================================================

def calculate_metrics(matrix):

    """
    Susunan confusion matrix:
    
    [[TN, FP],
     [FN, TP]]
    """

    tn, fp, fn, tp = matrix.ravel()

    total = tn + fp + fn + tp

    correct = tn + tp
    incorrect = fp + fn

    # Accuracy
    accuracy = correct / total if total > 0 else np.nan

    # Precision setiap kelas
    precision_0 = (
        tn / (tn + fn)
        if (tn + fn) > 0
        else 0.0
    )

    precision_1 = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    macro_precision = np.mean([
        precision_0,
        precision_1
    ])

    # Recall setiap kelas
    recall_0 = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    recall_1 = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    macro_recall = np.mean([
        recall_0,
        recall_1
    ])

    # F1 setiap kelas
    f1_0 = (
        2 * precision_0 * recall_0
        / (precision_0 + recall_0)
        if (precision_0 + recall_0) > 0
        else 0.0
    )

    f1_1 = (
        2 * precision_1 * recall_1
        / (precision_1 + recall_1)
        if (precision_1 + recall_1) > 0
        else 0.0
    )

    macro_f1 = np.mean([
        f1_0,
        f1_1
    ])

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "total_test": total,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "accuracy_recalculated": accuracy,
        "precision_macro_recalculated": macro_precision,
        "recall_macro_recalculated": macro_recall,
        "f1_macro_recalculated": macro_f1
    }


# ============================================================
# 6. MEMBANDINGKAN METRIK
# ============================================================

def compare_metrics(original, recalculated):

    comparisons = {
        "accuracy_match": np.isclose(
            original["accuracy"],
            recalculated["accuracy_recalculated"],
            atol=TOLERANCE,
            rtol=0
        ),

        "precision_match": np.isclose(
            original["precision"],
            recalculated["precision_macro_recalculated"],
            atol=TOLERANCE,
            rtol=0
        ),

        "recall_match": np.isclose(
            original["recall"],
            recalculated["recall_macro_recalculated"],
            atol=TOLERANCE,
            rtol=0
        ),

        "f1_match": np.isclose(
            original["f1_score"],
            recalculated["f1_macro_recalculated"],
            atol=TOLERANCE,
            rtol=0
        )
    }

    return comparisons


# ============================================================
# 7. VALIDASI SELURUH EKSPERIMEN
# ============================================================

def validate_all_experiments(df):

    print("\n" + "=" * 70)
    print("VALIDASI 108 CONFUSION MATRIX")
    print("=" * 70)

    results = []

    for index, row in df.iterrows():

        experiment_number = index + 1

        try:

            matrix = parse_confusion_matrix(
                row["confusion_matrix"]
            )

            metrics = calculate_metrics(
                matrix
            )

            # Memeriksa jumlah sampel pengujian.
            test_count_match = (
                metrics["total_test"] == int(row["n_test"])
            )

            # Metrik yang tersimpan pada CSV.
            original_metrics = {
                "accuracy": row["accuracy"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1_score": row["f1_score"]
            }

            # Membandingkan metrik.
            comparisons = compare_metrics(
                original_metrics,
                metrics
            )

            all_metrics_match = all(
                comparisons.values()
            )

            valid = (
                test_count_match
                and all_metrics_match
            )

            result = {
                "experiment_number": experiment_number,
                "split_id": row["split_id"],
                "partition_id": row["partition_id"],
                "normalisasi": row["normalisasi"],
                "rasio": row["rasio"],

                **metrics,

                "n_test_original": int(row["n_test"]),
                "test_count_match": test_count_match,

                "accuracy_original": row["accuracy"],
                "precision_original": row["precision"],
                "recall_original": row["recall"],
                "f1_score_original": row["f1_score"],

                **comparisons,

                "validation_status": (
                    "VALID"
                    if valid
                    else "INVALID"
                ),

                "error_message": ""
            }

        except Exception as error:

            result = {
                "experiment_number": experiment_number,
                "split_id": row["split_id"],
                "partition_id": row["partition_id"],
                "normalisasi": row["normalisasi"],
                "rasio": row["rasio"],
                "validation_status": "ERROR",
                "error_message": str(error)
            }

        results.append(result)

        print(
            f"[{experiment_number:03d}/108] "
            f"{row['normalisasi']:15s} "
            f"{row['rasio']:5s} "
            f"-> {result['validation_status']}"
        )

    result_df = pd.DataFrame(results)

    return result_df


# ============================================================
# 8. MEMBUAT RINGKASAN VALIDASI
# ============================================================

def create_validation_summary(result_df):

    print("\n" + "=" * 70)
    print("RINGKASAN VALIDASI")
    print("=" * 70)

    valid_count = (
        result_df["validation_status"] == "VALID"
    ).sum()

    invalid_count = (
        result_df["validation_status"] == "INVALID"
    ).sum()

    error_count = (
        result_df["validation_status"] == "ERROR"
    ).sum()

    total = len(result_df)

    summary = {
        "total_experiments": total,
        "valid_experiments": valid_count,
        "invalid_experiments": invalid_count,
        "error_experiments": error_count,
        "validation_percentage": (
            valid_count / total * 100
            if total > 0
            else 0
        )
    }

    summary_df = pd.DataFrame(
        [summary]
    )

    print(f"Total eksperimen : {total}")
    print(f"Valid            : {valid_count}")
    print(f"Invalid          : {invalid_count}")
    print(f"Error            : {error_count}")

    print(
        f"Persentase valid : "
        f"{summary['validation_percentage']:.2f}%"
    )

    return summary_df


# ============================================================
# 9. RINGKASAN JUMLAH PREDIKSI BENAR DAN SALAH
# ============================================================

def create_prediction_summary(result_df):

    valid_df = result_df[
        result_df["validation_status"] == "VALID"
    ].copy()

    if valid_df.empty:

        print(
            "\n[PERINGATAN] Tidak ada eksperimen valid "
            "untuk diringkas."
        )

        return pd.DataFrame()

    summary = (
        valid_df.groupby(
            ["normalisasi", "rasio"],
            sort=False
        )
        .agg(
            jumlah_eksperimen=("experiment_number", "count"),
            total_data_uji=("total_test", "sum"),
            total_prediksi_benar=(
                "correct_predictions",
                "sum"
            ),
            total_prediksi_salah=(
                "incorrect_predictions",
                "sum"
            ),
            rata_rata_accuracy=(
                "accuracy_recalculated",
                "mean"
            ),
            minimum_accuracy=(
                "accuracy_recalculated",
                "min"
            ),
            maksimum_accuracy=(
                "accuracy_recalculated",
                "max"
            )
        )
        .reset_index()
    )

    summary["persentase_prediksi_benar"] = (
        summary["total_prediksi_benar"]
        / summary["total_data_uji"]
    )

    summary["persentase_prediksi_salah"] = (
        summary["total_prediksi_salah"]
        / summary["total_data_uji"]
    )

    return summary


# ============================================================
# 10. MENYIMPAN HASIL
# ============================================================

def save_results(
    validation_df,
    summary_df,
    prediction_summary_df
):

    validation_file = (
        OUTPUT_DIR
        / "confusion_matrix_validation.csv"
    )

    summary_file = (
        OUTPUT_DIR
        / "confusion_matrix_summary.csv"
    )

    validation_df.to_csv(
        validation_file,
        index=False
    )

    summary_df.to_csv(
        OUTPUT_DIR
        / "validation_overview.csv",
        index=False
    )

    prediction_summary_df.to_csv(
        summary_file,
        index=False
    )

    print("\n[OK] File hasil validasi disimpan:")
    print(validation_file)

    print(
        OUTPUT_DIR
        / "validation_overview.csv"
    )

    print(summary_file)


# ============================================================
# 11. PROGRAM UTAMA
# ============================================================

def main():

    try:

        # Membaca data
        df = load_data()

        # Validasi struktur
        df = validate_structure(df)

        # Validasi seluruh confusion matrix
        validation_df = validate_all_experiments(df)

        # Ringkasan validasi
        overview_df = create_validation_summary(
            validation_df
        )

        # Ringkasan prediksi benar dan salah
        prediction_summary_df = create_prediction_summary(
            validation_df
        )

        # Menyimpan hasil
        save_results(
            validation_df,
            overview_df,
            prediction_summary_df
        )

        # Menampilkan ringkasan prediksi
        if not prediction_summary_df.empty:

            print("\n" + "=" * 70)
            print("RINGKASAN PREDIKSI BENAR DAN SALAH")
            print("=" * 70)

            print(
                prediction_summary_df.to_string(
                    index=False
                )
            )

        print("\n" + "=" * 70)

        if (
            overview_df.loc[0, "valid_experiments"]
            == EXPECTED_EXPERIMENTS
        ):

            print(
                "VALIDASI BERHASIL: "
                "SELURUH CONFUSION MATRIX KONSISTEN."
            )

        else:

            print(
                "VALIDASI BELUM LULUS: "
                "PERIKSA EKSPERIMEN INVALID ATAU ERROR."
            )

        print("=" * 70)

    except Exception as error:

        print("\n[ERROR] Validasi gagal.")
        print(f"Penyebab: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
