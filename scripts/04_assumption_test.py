"""
04_assumption_test.py

Pengujian diagnostik asumsi untuk eksperimen faktorial
klasifikasi keaslian uang kertas menggunakan SVM.

Desain eksperimen:
- Faktor A: Metode normalisasi (3 level)
- Faktor B: Rasio data (3 level)
- Repetisi: 12 kali
- Total eksperimen: 108

Struktur data:
- Tiga metode normalisasi menggunakan partition yang sama.
- Partition berbeda untuk setiap rasio.
- Partition dimodelkan sebagai efek acak.

Model diagnostik:
Linear Mixed-Effects Model (LMM)

Formula:
metric ~ C(normalisasi) * C(rasio)

Random effect:
Random intercept berdasarkan partition yang bersarang
di dalam rasio.

Pengujian:
1. Shapiro-Wilk pada residual.
2. Levene sebagai diagnostik homogenitas varians.
3. Pemeriksaan ceiling effect.
4. Pemeriksaan variasi setiap kombinasi perlakuan.
5. Visualisasi Q-Q plot.
6. Visualisasi residual vs fitted.

Output:
results/assumption_tests/
    assumption_test_results.csv
    treatment_diagnostics.csv
    mixed_model_summary.csv
    residuals/
    figures/
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy import stats
from statsmodels.formula.api import mixedlm
from statsmodels.graphics.gofplots import qqplot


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
    / "assumption_tests"
)

RESIDUAL_DIR = OUTPUT_DIR / "residuals"
FIGURE_DIR = OUTPUT_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESIDUAL_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. KONFIGURASI PENELITIAN
# ============================================================

NORMALIZATION_METHODS = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler"
]

TRAIN_TEST_RATIOS = [
    "60:40",
    "70:30",
    "80:20"
]

EXPECTED_REPETITIONS = 12
EXPECTED_EXPERIMENTS = 108

ALPHA = 0.05

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "training_time"
]

CLASSIFICATION_METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]


# ============================================================
# 3. MEMBACA DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("PENGUJIAN ASUMSI STATISTIK")
    print("=" * 70)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("\n[INFO] Data berhasil dibaca.")
    print(f"Jumlah baris : {len(df)}")
    print(f"Jumlah kolom : {len(df.columns)}")

    return df


# ============================================================
# 4. VALIDASI DATA
# ============================================================

def validate_data(df):

    print("\n" + "=" * 70)
    print("VALIDASI DATA")
    print("=" * 70)

    required_columns = [
        "partition_id",
        "normalisasi",
        "rasio",
        "n_train",
        "n_test"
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
            f"Jumlah eksperimen harus {EXPECTED_EXPERIMENTS}, "
            f"tetapi ditemukan {len(df)}."
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Terdapat nilai kosong pada data eksperimen."
        )

    for metric in METRICS:

        df[metric] = pd.to_numeric(
            df[metric],
            errors="coerce"
        )

        if df[metric].isnull().any():
            raise ValueError(
                f"Metrik {metric} mengandung data nonnumerik."
            )

        if not np.isfinite(df[metric]).all():
            raise ValueError(
                f"Metrik {metric} mengandung nilai tidak terhingga."
            )

    if set(df["normalisasi"].unique()) != set(
        NORMALIZATION_METHODS
    ):
        raise ValueError(
            "Metode normalisasi tidak sesuai konfigurasi."
        )

    if set(df["rasio"].unique()) != set(
        TRAIN_TEST_RATIOS
    ):
        raise ValueError(
            "Rasio data tidak sesuai konfigurasi."
        )

    treatment_counts = (
        df.groupby(["normalisasi", "rasio"])
        .size()
    )

    if not (treatment_counts == EXPECTED_REPETITIONS).all():
        raise ValueError(
            "Jumlah pengulangan setiap perlakuan tidak sesuai."
        )

    # Setiap partition harus memiliki tiga normalisasi.
    partition_check = (
        df.groupby(["rasio", "partition_id"])
        .agg(
            jumlah_data=("normalisasi", "size"),
            jumlah_normalisasi=("normalisasi", "nunique"),
            jumlah_train=("n_train", "nunique"),
            jumlah_test=("n_test", "nunique")
        )
    )

    valid_partition = (
        (partition_check["jumlah_data"] == 3)
        & (partition_check["jumlah_normalisasi"] == 3)
        & (partition_check["jumlah_train"] == 1)
        & (partition_check["jumlah_test"] == 1)
    )

    if not valid_partition.all():
        raise ValueError(
            "Struktur partition tidak konsisten."
        )

    # Membentuk identitas partition bersarang dalam rasio.
    df["partition_group"] = (
        df["rasio"].astype(str)
        + "::"
        + df["partition_id"].astype(str)
    )

    print("[OK] Jumlah eksperimen sesuai.")
    print("[OK] Sembilan kombinasi perlakuan tersedia.")
    print("[OK] Setiap perlakuan memiliki 12 pengulangan.")
    print("[OK] Setiap partition memiliki tiga normalisasi.")
    print("[OK] Struktur partition berhasil divalidasi.")

    return df


# ============================================================
# 5. DIAGNOSTIK VARIASI SETIAP PERLAKUAN
# ============================================================

def analyze_treatment_variation(df):

    print("\n" + "=" * 70)
    print("DIAGNOSTIK VARIASI SETIAP PERLAKUAN")
    print("=" * 70)

    results = []

    grouped = df.groupby(
        ["normalisasi", "rasio"],
        sort=False
    )

    for (normalisasi, rasio), group in grouped:

        for metric in METRICS:

            values = group[metric]

            row = {
                "normalisasi": normalisasi,
                "rasio": rasio,
                "metrik": metric,
                "n": len(values),
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "variance": values.var(ddof=1),
                "minimum": values.min(),
                "maximum": values.max(),
                "unique_values": values.nunique(),
                "zero_variance": (
                    values.var(ddof=1) < 1e-12
                )
            }

            if metric in CLASSIFICATION_METRICS:

                row["ceiling_proportion"] = (
                    values >= 0.999999
                ).mean()

            else:

                row["ceiling_proportion"] = np.nan

            results.append(row)

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "treatment_diagnostics.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print("\nRingkasan variasi:")
    print(
        result_df[
            [
                "normalisasi",
                "rasio",
                "metrik",
                "mean",
                "std",
                "variance",
                "unique_values",
                "zero_variance",
                "ceiling_proportion"
            ]
        ].to_string(index=False)
    )

    print("\n[OK] Diagnostik variasi disimpan.")
    print(output_file)

    return result_df


# ============================================================
# 6. MEMBENTUK MODEL LINEAR MIXED-EFFECTS
# ============================================================

def fit_mixed_model(df, metric):

    """
    Model:
    metric ~ C(normalisasi) * C(rasio)

    Random intercept:
    partition_group

    partition_group menggabungkan rasio dan partition_id.
    Dengan demikian, partition dimodelkan sebagai kelompok
    yang bersarang di dalam rasio.
    """

    formula = (
        f"{metric} ~ "
        "C(normalisasi) * C(rasio)"
    )

    model = mixedlm(
        formula=formula,
        data=df,
        groups=df["partition_group"],
        re_formula="1"
    )

    fit_result = None
    fit_messages = []

    # Mencoba optimasi dengan beberapa metode.
    for method in ["lbfgs", "powell"]:

        try:

            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter("always")

                result = model.fit(
                    reml=True,
                    method=method,
                    maxiter=2000,
                    disp=False
                )

                warning_messages = [
                    str(item.message)
                    for item in caught
                ]

            fit_messages.extend(warning_messages)

            if result.converged:

                fit_result = result
                break

            fit_result = result

        except Exception as error:

            fit_messages.append(
                f"{method}: {str(error)}"
            )

    return fit_result, formula, fit_messages


# ============================================================
# 7. PENGUJIAN NORMALITAS RESIDUAL
# ============================================================

def test_residual_normality(residuals):

    residuals = np.asarray(residuals)
    residuals = residuals[np.isfinite(residuals)]

    if len(residuals) < 3:
        return {
            "shapiro_statistic": np.nan,
            "shapiro_pvalue": np.nan,
            "normality_status": "Tidak dapat diuji"
        }

    if np.std(residuals) < 1e-12:
        return {
            "shapiro_statistic": np.nan,
            "shapiro_pvalue": np.nan,
            "normality_status": "Residual konstan"
        }

    # Shapiro-Wilk dibatasi maksimal 5000 observasi.
    sample = residuals

    if len(sample) > 5000:

        rng = np.random.default_rng(42)

        sample = rng.choice(
            sample,
            size=5000,
            replace=False
        )

    statistic, p_value = stats.shapiro(sample)

    if p_value > ALPHA:
        status = "Tidak ada bukti penyimpangan normalitas"
    else:
        status = "Terdapat indikasi penyimpangan normalitas"

    return {
        "shapiro_statistic": statistic,
        "shapiro_pvalue": p_value,
        "normality_status": status
    }


# ============================================================
# 8. PENGUJIAN HOMOGENITAS RESIDUAL
# ============================================================

def test_residual_homogeneity(df, residuals):

    """
    Levene digunakan sebagai pemeriksaan diagnostik
    kesamaan varians residual antar kombinasi perlakuan.

    Interpretasi p-value perlu hati-hati karena residual
    memiliki struktur pengukuran berpasangan.
    """

    diagnostic_data = df[
        ["normalisasi", "rasio"]
    ].copy()

    diagnostic_data["residual"] = np.asarray(residuals)

    groups = []

    for _, group in diagnostic_data.groupby(
        ["normalisasi", "rasio"],
        sort=False
    ):

        values = group["residual"].dropna().values

        if len(values) >= 2:
            groups.append(values)

    if len(groups) < 2:

        return {
            "levene_statistic": np.nan,
            "levene_pvalue": np.nan,
            "homogeneity_status": "Tidak dapat diuji"
        }

    try:

        statistic, p_value = stats.levene(
            *groups,
            center="median"
        )

        if p_value > ALPHA:

            status = (
                "Tidak ada bukti perbedaan varians residual"
            )

        else:

            status = (
                "Terdapat indikasi perbedaan varians residual"
            )

        return {
            "levene_statistic": statistic,
            "levene_pvalue": p_value,
            "homogeneity_status": status
        }

    except Exception as error:

        return {
            "levene_statistic": np.nan,
            "levene_pvalue": np.nan,
            "homogeneity_status": (
                f"Gagal diuji: {str(error)}"
            )
        }


# ============================================================
# 9. VISUALISASI DIAGNOSTIK RESIDUAL
# ============================================================

def create_diagnostic_plots(
    metric,
    residuals,
    fitted_values
):

    residuals = np.asarray(residuals)
    fitted_values = np.asarray(fitted_values)

    # --------------------------------------------------------
    # A. Q-Q PLOT
    # --------------------------------------------------------

    fig = plt.figure(figsize=(8, 6))

    qqplot(
        residuals,
        line="45",
        fit=True
    )

    plt.title(
        f"Q-Q Plot Residual - {metric}"
    )

    plt.xlabel("Theoretical Quantiles")
    plt.ylabel("Sample Quantiles")

    plt.tight_layout()

    qq_file = (
        FIGURE_DIR
        / f"qqplot_{metric}.png"
    )

    plt.savefig(
        qq_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------------------------
    # B. RESIDUAL VS FITTED
    # --------------------------------------------------------

    plt.figure(figsize=(8, 6))

    plt.scatter(
        fitted_values,
        residuals,
        alpha=0.65
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.title(
        f"Residual vs Fitted - {metric}"
    )

    plt.xlabel("Fitted Values")
    plt.ylabel("Residuals")

    plt.tight_layout()

    residual_file = (
        FIGURE_DIR
        / f"residual_vs_fitted_{metric}.png"
    )

    plt.savefig(
        residual_file,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"[OK] Grafik Q-Q plot: {qq_file.name}")
    print(
        f"[OK] Grafik residual vs fitted: "
        f"{residual_file.name}"
    )


# ============================================================
# 10. ANALISIS ASUMSI SETIAP METRIK
# ============================================================

def analyze_metric(df, metric):

    print("\n" + "=" * 70)
    print(f"ANALISIS ASUMSI: {metric.upper()}")
    print("=" * 70)

    fit_result, formula, fit_messages = fit_mixed_model(
        df,
        metric
    )

    if fit_result is None:

        print(
            "[PERINGATAN] Model Mixed-Effects gagal diestimasi."
        )

        return {
            "metrik": metric,
            "model_formula": formula,
            "model_converged": False,
            "random_effect_variance": np.nan,
            "residual_variance": np.nan,
            "shapiro_statistic": np.nan,
            "shapiro_pvalue": np.nan,
            "normality_status": "Tidak dapat diuji",
            "levene_statistic": np.nan,
            "levene_pvalue": np.nan,
            "homogeneity_status": "Tidak dapat diuji",
            "model_message": " | ".join(fit_messages)
        }

    residuals = np.asarray(fit_result.resid)
    fitted_values = np.asarray(fit_result.fittedvalues)

    # --------------------------------------------------------
    # Normalitas residual
    # --------------------------------------------------------

    normality = test_residual_normality(
        residuals
    )

    # --------------------------------------------------------
    # Homogenitas residual
    # --------------------------------------------------------

    homogeneity = test_residual_homogeneity(
        df,
        residuals
    )

    # --------------------------------------------------------
    # Varians random effect
    # --------------------------------------------------------

    try:

        random_variance = float(
            np.asarray(fit_result.cov_re)[0, 0]
        )

    except Exception:

        random_variance = np.nan

    residual_variance = float(
        fit_result.scale
    )

    # --------------------------------------------------------
    # Menyimpan residual
    # --------------------------------------------------------

    residual_df = df[
        [
            "partition_id",
            "partition_group",
            "normalisasi",
            "rasio"
        ]
    ].copy()

    residual_df["metrik"] = metric
    residual_df["fitted_value"] = fitted_values
    residual_df["residual"] = residuals

    residual_file = (
        RESIDUAL_DIR
        / f"residuals_{metric}.csv"
    )

    residual_df.to_csv(
        residual_file,
        index=False,
        float_format="%.10f"
    )

    # --------------------------------------------------------
    # Membuat grafik
    # --------------------------------------------------------

    create_diagnostic_plots(
        metric,
        residuals,
        fitted_values
    )

    # --------------------------------------------------------
    # Informasi hasil model
    # --------------------------------------------------------

    result = {
        "metrik": metric,
        "model_formula": formula,
        "model_converged": bool(fit_result.converged),
        "random_effect_variance": random_variance,
        "residual_variance": residual_variance,
        **normality,
        **homogeneity,
        "model_message": " | ".join(fit_messages)
    }

    print("\nHasil pengujian:")
    print(f"Model converged       : {fit_result.converged}")
    print(
        f"Varians random effect : "
        f"{random_variance:.8f}"
    )
    print(
        f"Varians residual      : "
        f"{residual_variance:.8f}"
    )

    print("\nUji Shapiro-Wilk:")
    print(
        f"Statistic : "
        f"{normality['shapiro_statistic']}"
    )
    print(
        f"p-value   : "
        f"{normality['shapiro_pvalue']}"
    )
    print(
        f"Status    : "
        f"{normality['normality_status']}"
    )

    print("\nUji Levene:")
    print(
        f"Statistic : "
        f"{homogeneity['levene_statistic']}"
    )
    print(
        f"p-value   : "
        f"{homogeneity['levene_pvalue']}"
    )
    print(
        f"Status    : "
        f"{homogeneity['homogeneity_status']}"
    )

    print("\n[OK] Diagnostik metrik selesai.")

    return result


# ============================================================
# 11. MENYIMPAN RINGKASAN MODEL
# ============================================================

def save_model_summary(results):

    summary_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "mixed_model_summary.csv"
    )

    summary_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print("\n[OK] Ringkasan model disimpan.")
    print(output_file)

    return summary_df


# ============================================================
# 12. MENYIMPAN HASIL PENGUJIAN ASUMSI
# ============================================================

def save_assumption_results(results):

    result_df = pd.DataFrame(results)

    output_file = (
        OUTPUT_DIR
        / "assumption_test_results.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        float_format="%.8f"
    )

    print("\n[OK] Hasil pengujian asumsi disimpan.")
    print(output_file)

    return result_df


# ============================================================
# 13. MENAMPILKAN INTERPRETASI DIAGNOSTIK
# ============================================================

def display_interpretation(result_df):

    print("\n" + "=" * 70)
    print("RINGKASAN DIAGNOSTIK ASUMSI")
    print("=" * 70)

    columns = [
        "metrik",
        "model_converged",
        "shapiro_pvalue",
        "normality_status",
        "levene_pvalue",
        "homogeneity_status"
    ]

    print(
        result_df[columns].to_string(index=False)
    )

    print("\nCATATAN INTERPRETASI:")
    print(
        "1. Shapiro-Wilk menguji normalitas residual model."
    )

    print(
        "2. Levene digunakan sebagai diagnostik awal "
        "kesamaan varians residual."
    )

    print(
        "3. p-value > 0.05 bukan bukti bahwa asumsi "
        "pasti terpenuhi."
    )

    print(
        "4. Model yang tidak konvergen tidak boleh "
        "diinterpretasikan sebagai hasil diagnostik "
        "yang valid."
    )

    print(
        "5. Struktur pengukuran berpasangan tetap harus "
        "dipertimbangkan dalam analisis inferensial."
    )

    print(
        "6. Akurasi yang mendekati 100% dapat menyebabkan "
        "ceiling effect dan membatasi kemampuan pengujian."
    )


# ============================================================
# 14. PROGRAM UTAMA
# ============================================================

def main():

    try:

        # Membaca data
        df = load_data()

        # Validasi data
        df = validate_data(df)

        # Diagnostik variasi perlakuan
        treatment_result = analyze_treatment_variation(
            df
        )

        # Pengujian asumsi setiap metrik
        assumption_results = []

        for metric in METRICS:

            result = analyze_metric(
                df,
                metric
            )

            assumption_results.append(result)

        # Menyimpan ringkasan model
        model_summary = save_model_summary(
            assumption_results
        )

        # Menyimpan hasil pengujian asumsi
        assumption_df = save_assumption_results(
            assumption_results
        )

        # Menampilkan interpretasi
        display_interpretation(
            assumption_df
        )

        print("\n" + "=" * 70)
        print("PENGUJIAN ASUMSI SELESAI")
        print("=" * 70)

        print("\nFile yang dihasilkan:")

        print(
            "- results/assumption_tests/"
            "assumption_test_results.csv"
        )

        print(
            "- results/assumption_tests/"
            "treatment_diagnostics.csv"
        )

        print(
            "- results/assumption_tests/"
            "mixed_model_summary.csv"
        )

        print(
            "- results/assumption_tests/residuals/"
        )

        print(
            "- results/assumption_tests/figures/"
        )

        print("\nJumlah metrik dianalisis:", len(METRICS))

        print(
            "Jumlah kombinasi perlakuan:",
            len(treatment_result) // len(METRICS)
        )

        print(
            "\nCatatan: hasil diagnostik tidak otomatis "
            "menetapkan kelayakan ANOVA faktorial biasa. "
            "Pemilihan model inferensial memerlukan "
            "evaluasi struktur data dan hasil diagnostik."
        )

    except Exception as error:

        print("\n[ERROR] Pengujian asumsi gagal.")
        print(f"Penyebab: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
