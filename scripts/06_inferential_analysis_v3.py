#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_inferential_analysis_v3.py

Analisis accuracy sebagai metrik primer pada eksperimen faktorial 3 x 3
SVM Banknote Authentication.

STRUKTUR EKSPERIMEN
- Faktor dalam-cluster (repeated measure): metode normalisasi.
- Faktor antar-cluster: rasio train:test.
- Setiap partition_group berisi tiga observasi, satu untuk setiap scaler.
- Diharapkan terdapat 12 cluster per rasio dan 36 cluster seluruhnya.

METODE UTAMA VERSI 3
1. Efek normalisasi:
   Friedman permutation test dengan pengacakan label scaler di dalam
   setiap cluster. Struktur pengukuran berpasangan dipertahankan.

2. Efek rasio:
   Restricted/null-centered cluster bootstrap pada statistik F rerata
   accuracy per cluster. Residual di-resample di dalam setiap rasio agar
   dispersi empiris per kelompok tidak digabungkan. Kruskal-Wallis
   permutation disajikan sebagai analisis sensitivitas.

3. Interaksi normalisasi x rasio:
   Restricted/null-centered cluster bootstrap pada pseudo-F multivariat
   dua kontras dalam-cluster: StandardScaler - MinMaxScaler dan
   RobustScaler - MinMaxScaler. Bootstrap dilakukan terpisah di setiap
   kelompok rasio untuk mempertahankan pola dispersi empiris.
   PERMANOVA-like permutation disajikan sebagai sensitivitas.

4. Diagnostik dispersi:
   Uji permutasi berbasis peringkat terhadap jarak setiap vektor kontras
   dari centroid kelompok rasio. Hasil ini membantu membaca uji
   permutation sensitivitas.

5. Interval kepercayaan:
   Cluster bootstrap berstrata berdasarkan rasio. Ketiga hasil scaler
   dari cluster yang terpilih selalu diambil bersama.

6. Analisis sensitivitas:
   OLS faktorial dengan kovarians cluster-robust CR1. Analisis ini
   bukan metode inferensi utama. Term yang kovariansnya singular
   ditandai dan tidak dipaksakan menghasilkan p-value.

BATASAN INTERPRETASI
- Bootstrap restricted mempertahankan pola residual empiris tiap rasio,
  tetapi hanya memiliki 12 cluster per kelompok.
- Uji permutation untuk rasio dan interaksi disediakan sebagai sensitivitas
  dan mengasumsikan exchangeability cluster antarrasio.
- Perbedaan dispersi dapat memengaruhi interpretasi uji pseudo-F permutation.
- Accuracy memiliki batas 0-1 dan pada data ini dapat mengalami
  ceiling effect. Uji berbasis peringkat dan bootstrap dipilih untuk
  mengurangi ketergantungan pada asumsi normalitas, bukan untuk
  menghilangkan seluruh keterbatasan data.
- Hasil permutation test bukan bukti kausal apabila penempatan rasio
  tidak dilakukan melalui randomisasi eksperimental.
- Skrip hanya membaca experiment_results.csv. Skrip tidak mengubah
  dataset, hasil eksperimen, atau output versi sebelumnya.
"""

from __future__ import annotations

import argparse
import ast
import json
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import rankdata, f as f_distribution
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "experiment" / "experiment_results.csv"
OUTPUT_ROOT = BASE_DIR / "results" / "inferential_analysis_v3"

NORMALIZATION_ORDER = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
]
RATIO_ORDER = ["60:40", "70:30", "80:20"]

ALPHA = 0.05
DEFAULT_PERMUTATIONS = 20_000
DEFAULT_BOOTSTRAPS = 5_000
DEFAULT_SEED = 20261207


# ============================================================
# 2. UTILITAS
# ============================================================

def section(title: str) -> None:
    print("\n" + "=" * 82)
    print(title)
    print("=" * 82)


def save_csv(frame: pd.DataFrame, run_dir: Path, filename: str) -> None:
    path = run_dir / filename
    frame.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def parse_confusion_matrix(value) -> np.ndarray:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    matrix = np.asarray(value, dtype=int)

    if matrix.shape != (2, 2):
        raise ValueError(
            f"Confusion matrix harus berukuran 2x2, ditemukan {matrix.shape}."
        )
    if (matrix < 0).any():
        raise ValueError("Confusion matrix tidak boleh berisi angka negatif.")

    return matrix


def percentile_ci(values: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        return np.nan, np.nan

    lower = np.quantile(values, alpha / 2)
    upper = np.quantile(values, 1 - alpha / 2)
    return float(lower), float(upper)


def monte_carlo_p(observed: float, simulated: np.ndarray) -> float:
    """P-value Monte Carlo dengan koreksi plus-one."""
    simulated = np.asarray(simulated, dtype=float)
    # Statistik tak hingga tetap sah ketika within-group SS bernilai nol.
    simulated = simulated[~np.isnan(simulated)]

    if not np.isfinite(observed) or simulated.size == 0:
        return np.nan

    return float(
        (1 + np.sum(simulated >= observed - 1e-12))
        / (simulated.size + 1)
    )


def tie_correction(values: np.ndarray) -> float:
    values = np.asarray(values)
    n = values.size

    if n <= 1:
        return 0.0

    _, counts = np.unique(values, return_counts=True)
    tie_sum = np.sum(counts**3 - counts)
    denominator = n**3 - n

    if denominator == 0:
        return 0.0

    return float(1 - tie_sum / denominator)


def make_run_directory() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "figures").mkdir()
    return run_dir


# ============================================================
# 3. MEMUAT DAN MEMVALIDASI DATA
# ============================================================

def load_and_validate() -> tuple[pd.DataFrame, pd.DataFrame]:
    section("1. MEMUAT DAN MEMVALIDASI DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan:\n{INPUT_FILE}\n\n"
            "Pastikan skrip disimpan di folder scripts/ dan file "
            "results/experiment/experiment_results.csv tersedia."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "partition_id",
        "normalisasi",
        "rasio",
        "n_train",
        "n_test",
        "accuracy",
        "confusion_matrix",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    for column in ["n_train", "n_test", "accuracy"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[required].isna().any().any():
        bad_columns = df[required].columns[
            df[required].isna().any()
        ].tolist()
        raise ValueError(f"Nilai kosong/invalid ditemukan: {bad_columns}")

    if (df["n_test"] <= 0).any():
        raise ValueError("Seluruh nilai n_test harus lebih besar dari nol.")

    if not df["accuracy"].between(0, 1).all():
        raise ValueError("Accuracy harus berada pada rentang 0 sampai 1.")

    df["normalisasi"] = df["normalisasi"].astype(str)
    df["rasio"] = df["rasio"].astype(str)

    unknown_norm = set(df["normalisasi"]) - set(NORMALIZATION_ORDER)
    unknown_ratio = set(df["rasio"]) - set(RATIO_ORDER)
    if unknown_norm or unknown_ratio:
        raise ValueError(
            "Kategori tidak dikenal. "
            f"normalisasi={unknown_norm}; rasio={unknown_ratio}"
        )

    df["partition_group"] = (
        df["rasio"].astype(str) + "::" + df["partition_id"].astype(str)
    )

    if df.duplicated(["partition_group", "normalisasi"]).any():
        raise ValueError(
            "Ditemukan duplikasi kombinasi partition_group dan normalisasi."
        )

    matrices = df["confusion_matrix"].apply(parse_confusion_matrix)
    df["correct_from_cm"] = matrices.apply(
        lambda matrix: int(matrix[0, 0] + matrix[1, 1])
    )
    df["cm_total"] = matrices.apply(lambda matrix: int(matrix.sum()))

    if (df["cm_total"] != df["n_test"]).any():
        raise ValueError(
            "Total confusion matrix tidak sama dengan n_test pada sebagian baris."
        )

    accuracy_recomputed = df["correct_from_cm"] / df["n_test"]
    if not np.allclose(
        accuracy_recomputed.to_numpy(dtype=float),
        df["accuracy"].to_numpy(dtype=float),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError(
            "Accuracy pada CSV tidak konsisten dengan confusion matrix."
        )

    cluster_size = df.groupby("partition_group", sort=False).size()
    scaler_count = df.groupby("partition_group", sort=False)[
        "normalisasi"
    ].nunique()
    ratio_count = df.groupby("partition_group", sort=False)["rasio"].nunique()
    test_size_count = df.groupby("partition_group", sort=False)["n_test"].nunique()

    if not (cluster_size == 3).all():
        raise ValueError("Setiap cluster harus memiliki tepat tiga observasi.")
    if not (scaler_count == 3).all():
        raise ValueError("Setiap cluster harus memiliki tiga metode normalisasi.")
    if not (ratio_count == 1).all():
        raise ValueError("Satu partition_group tidak boleh memiliki beberapa rasio.")
    if not (test_size_count == 1).all():
        raise ValueError(
            "Nilai n_test harus sama untuk tiga normalisasi dalam satu cluster."
        )

    counts = (
        df.groupby(["rasio", "normalisasi"], observed=False)
        .size()
        .reindex(
            pd.MultiIndex.from_product(
                [RATIO_ORDER, NORMALIZATION_ORDER],
                names=["rasio", "normalisasi"],
            ),
            fill_value=0,
        )
    )

    if len(df) != 108:
        raise ValueError(f"Diharapkan 108 baris eksperimen, ditemukan {len(df)}.")
    if df["partition_group"].nunique() != 36:
        raise ValueError(
            "Diharapkan 36 cluster, ditemukan "
            f"{df['partition_group'].nunique()}."
        )
    if not (counts == 12).all():
        raise ValueError(
            "Setiap kombinasi rasio dan normalisasi harus memiliki 12 replikasi."
        )

    validation = pd.DataFrame([{
        "n_observations": len(df),
        "n_clusters": df["partition_group"].nunique(),
        "n_ratios": df["rasio"].nunique(),
        "n_normalizations": df["normalisasi"].nunique(),
        "all_clusters_have_3_scalers": bool((cluster_size == 3).all()),
        "all_clusters_have_one_ratio": bool((ratio_count == 1).all()),
        "n_test_consistent_within_cluster": bool((test_size_count == 1).all()),
        "confusion_matrix_total_valid": bool((df["cm_total"] == df["n_test"]).all()),
        "accuracy_matches_confusion_matrix": bool(
            np.allclose(accuracy_recomputed, df["accuracy"], atol=1e-6, rtol=0)
        ),
        "all_treatment_cells_have_12_repetitions": bool((counts == 12).all()),
        "source_file": str(INPUT_FILE),
        "source_modified_time": datetime.fromtimestamp(
            INPUT_FILE.stat().st_mtime
        ).isoformat(timespec="seconds"),
    }])

    print(f"Jumlah observasi : {len(df)}")
    print(f"Jumlah cluster   : {df['partition_group'].nunique()}")
    print("\nJumlah eksperimen per kombinasi:")
    print(counts.unstack("normalisasi"))

    return df, validation


# ============================================================
# 4. MEMBENTUK UNIT ANALISIS CLUSTER
# ============================================================

def build_cluster_table(df: pd.DataFrame) -> pd.DataFrame:
    wide = (
        df.pivot(
            index=["partition_group", "rasio"],
            columns="normalisasi",
            values="accuracy",
        )
        .reset_index()
    )

    wide.columns.name = None
    wide["rasio"] = wide["rasio"].astype(str)

    for scaler in NORMALIZATION_ORDER:
        if scaler not in wide.columns:
            raise ValueError(f"Kolom accuracy {scaler} tidak ditemukan setelah pivot.")

    wide["cluster_mean_accuracy"] = wide[NORMALIZATION_ORDER].mean(axis=1)

    # Dua kontras independen membentuk ruang efek normalisasi 3 level.
    wide["contrast_standard_minmax"] = (
        wide["StandardScaler"] - wide["MinMaxScaler"]
    )
    wide["contrast_robust_minmax"] = (
        wide["RobustScaler"] - wide["MinMaxScaler"]
    )

    wide["ratio_order"] = pd.Categorical(
        wide["rasio"], categories=RATIO_ORDER, ordered=True
    )
    wide = wide.sort_values(["ratio_order", "partition_group"]).reset_index(drop=True)

    return wide


# ============================================================
# 5. UJI EFEK NORMALISASI: FRIEDMAN PERMUTATION
# ============================================================

def friedman_statistic(matrix: np.ndarray) -> tuple[float, float]:
    """
    Friedman Q dengan koreksi ties.
    matrix: baris = cluster, kolom = scaler.
    """
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape

    ranks = rankdata(matrix, axis=1, method="average")
    rank_sums = ranks.sum(axis=0)

    q_raw = (
        12.0 / (n * k * (k + 1))
        * np.sum(rank_sums**2)
        - 3.0 * n * (k + 1)
    )

    tie_sum = 0.0
    for row in matrix:
        _, counts = np.unique(row, return_counts=True)
        tie_sum += np.sum(counts**3 - counts)

    tie_denominator = n * (k**3 - k)
    correction = (
        1.0 - tie_sum / tie_denominator
        if tie_denominator > 0 else 0.0
    )

    if correction <= 1e-14:
        return 0.0, 0.0

    return float(max(q_raw / correction, 0.0)), float(correction)


def friedman_permutation_test(
    matrix: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    observed, tie_factor = friedman_statistic(matrix)

    if tie_factor <= 1e-14:
        return {
            "statistic": 0.0,
            "df": k - 1,
            "p_permutation": 1.0,
            "effect_size_kendall_w": 0.0,
            "status": "all_within_cluster_values_tied",
        }

    ranks = rankdata(matrix, axis=1, method="average")
    permutation_indices = np.argsort(
        rng.random((n_permutations, n, k)),
        axis=2,
    )
    expanded_ranks = np.broadcast_to(
        ranks,
        (n_permutations, n, k),
    )
    permuted_ranks = np.take_along_axis(
        expanded_ranks,
        permutation_indices,
        axis=2,
    )
    rank_sums = permuted_ranks.sum(axis=1)

    q_raw = (
        12.0 / (n * k * (k + 1))
        * np.sum(rank_sums**2, axis=1)
        - 3.0 * n * (k + 1)
    )
    simulated = np.maximum(q_raw / tie_factor, 0.0)

    p_value = monte_carlo_p(observed, simulated)
    kendall_w = observed / (n * (k - 1))

    return {
        "statistic": observed,
        "df": k - 1,
        "p_permutation": p_value,
        "effect_size_kendall_w": float(kendall_w),
        "status": "ok",
    }


# ============================================================
# 6. UJI EFEK RASIO: KRUSKAL-WALLIS PERMUTATION
# ============================================================

def kruskal_statistic(
    values: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    group_codes = np.asarray(group_codes, dtype=int)
    n = len(values)

    ranks = rankdata(values, method="average")
    rank_sums = np.array([
        ranks[group_codes == group].sum()
        for group in range(n_groups)
    ])
    group_sizes = np.array([
        np.sum(group_codes == group)
        for group in range(n_groups)
    ])

    h_raw = (
        12.0 / (n * (n + 1))
        * np.sum(rank_sums**2 / group_sizes)
        - 3.0 * (n + 1)
    )
    correction = tie_correction(values)

    if correction <= 1e-14:
        return 0.0, 0.0

    return float(max(h_raw / correction, 0.0)), correction


def kruskal_permutation_test(
    values: np.ndarray,
    labels: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=str)

    codes = np.array([RATIO_ORDER.index(value) for value in labels], dtype=int)
    group_sizes = np.array([np.sum(codes == i) for i in range(3)])

    observed, tie_factor = kruskal_statistic(values, codes, 3)

    if tie_factor <= 1e-14:
        return {
            "statistic": 0.0,
            "df": 2,
            "p_permutation": 1.0,
            "effect_size_epsilon_squared": 0.0,
            "status": "all_cluster_means_tied",
        }

    ranks = rankdata(values, method="average")
    n = len(values)

    permutation_indices = np.argsort(
        rng.random((n_permutations, n)),
        axis=1,
    )
    permuted_ranks = ranks[permutation_indices]

    rank_sums = np.zeros((n_permutations, 3), dtype=float)
    start = 0
    for group_index, group_size in enumerate(group_sizes):
        stop = start + int(group_size)
        rank_sums[:, group_index] = permuted_ranks[:, start:stop].sum(axis=1)
        start = stop

    raw_h = (
        12.0 / (n * (n + 1))
        * np.sum(rank_sums**2 / group_sizes, axis=1)
        - 3.0 * (n + 1)
    )
    simulated = np.maximum(raw_h / tie_factor, 0.0)

    p_value = monte_carlo_p(observed, simulated)
    epsilon_squared = max(
        0.0,
        (observed - 3 + 1) / (n - 3),
    )

    return {
        "statistic": observed,
        "df": 2,
        "p_permutation": p_value,
        "effect_size_epsilon_squared": float(epsilon_squared),
        "status": "ok",
    }


# ============================================================
# 6A. NULL-CENTERED STRATIFIED CLUSTER BOOTSTRAP
# ============================================================

def one_way_f_statistic(
    values: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int = 3,
) -> tuple[float, float, float, float]:
    """Statistik F antar-rerata kelompok pada unit cluster independen."""
    y = np.asarray(values, dtype=float).reshape(-1)
    codes = np.asarray(group_codes, dtype=int)
    n = len(y)
    grand_mean = float(y.mean())
    total_ss = float(np.sum((y - grand_mean) ** 2))

    if total_ss <= 1e-14:
        return np.nan, np.nan, 0.0, 0.0

    between_ss = 0.0
    for group in range(n_groups):
        subset = y[codes == group]
        if len(subset) == 0:
            return np.nan, np.nan, np.nan, np.nan
        between_ss += len(subset) * float((subset.mean() - grand_mean) ** 2)

    within_ss = max(total_ss - between_ss, 0.0)
    if within_ss <= 1e-14:
        statistic = np.inf if between_ss > 1e-14 else np.nan
    else:
        statistic = (
            (between_ss / (n_groups - 1))
            / (within_ss / (n - n_groups))
        )

    return (
        float(statistic),
        float(between_ss / total_ss),
        float(between_ss),
        float(within_ss),
    )


def null_centered_stratified_cluster_bootstrap(
    response: np.ndarray,
    labels: np.ndarray,
    statistic_function,
    n_bootstraps: int,
    rng: np.random.Generator,
    min_valid_fraction: float = 0.80,
) -> dict:
    """
    Restricted bootstrap di bawah H0 kesamaan rerata/centroid.

    Residual di-resample di dalam setiap rasio, sehingga distribusi dan
    dispersi empiris tiap rasio tidak digabungkan. Setiap unit resampling
    adalah cluster partisi, bukan baris scaler.
    """
    y = np.asarray(response, dtype=float)
    labels = np.asarray(labels, dtype=str)
    if y.ndim == 1:
        y_work = y.reshape(-1, 1)
        scalar_response = True
    elif y.ndim == 2:
        y_work = y
        scalar_response = False
    else:
        raise ValueError("response harus berupa vektor atau matriks 2D.")

    codes = np.array([RATIO_ORDER.index(value) for value in labels], dtype=int)
    observed, effect_size, between_ss, within_ss = statistic_function(
        y_work[:, 0] if scalar_response else y_work,
        codes,
        n_groups=3,
    )

    if not np.isfinite(observed) and not np.isinf(observed):
        return {
            "statistic": observed,
            "effect_size": effect_size,
            "p_bootstrap": np.nan,
            "n_valid_bootstrap": 0,
            "n_requested_bootstrap": n_bootstraps,
            "status": "observed_statistic_not_estimable",
        }

    # H0: seluruh kelompok memiliki centroid/rerata yang sama.
    common_mean = y_work.mean(axis=0)
    group_residuals = {}
    group_positions = {}
    for group, ratio in enumerate(RATIO_ORDER):
        positions = np.flatnonzero(codes == group)
        group_positions[group] = positions
        group_values = y_work[positions]
        group_residuals[group] = group_values - group_values.mean(axis=0)

    simulated = np.full(n_bootstraps, np.nan, dtype=float)

    for b in range(n_bootstraps):
        y_star = np.empty_like(y_work)

        for group in range(3):
            positions = group_positions[group]
            residuals = group_residuals[group]
            sampled = rng.integers(0, len(residuals), size=len(residuals))
            y_star[positions] = common_mean + residuals[sampled]

        response_star = y_star[:, 0] if scalar_response else y_star
        statistic_star = statistic_function(
            response_star,
            codes,
            n_groups=3,
        )[0]
        simulated[b] = statistic_star

    valid_simulated = simulated[~np.isnan(simulated)]
    valid_fraction = len(valid_simulated) / n_bootstraps

    if valid_fraction < min_valid_fraction:
        p_value = np.nan
        status = "too_many_degenerate_bootstrap_replicates"
    else:
        p_value = monte_carlo_p(observed, valid_simulated)
        status = "ok_null_centered_stratified_cluster_bootstrap"

    return {
        "statistic": observed,
        "effect_size": effect_size,
        "p_bootstrap": p_value,
        "n_valid_bootstrap": int(len(valid_simulated)),
        "n_requested_bootstrap": int(n_bootstraps),
        "valid_bootstrap_fraction": float(valid_fraction),
        "between_ss": between_ss,
        "within_ss": within_ss,
        "status": status,
    }


# ============================================================
# 7. UJI INTERAKSI: MULTIVARIATE CLUSTER-LEVEL PERMUTATION
# ============================================================

def pseudo_f_statistic(
    response_matrix: np.ndarray,
    group_codes: np.ndarray,
    n_groups: int = 3,
) -> tuple[float, float, float, float]:
    """
    One-way multivariate pseudo-F dengan jarak Euclidean.

    Respons terdiri dari dua kontras scaler pada setiap cluster.
    Dengan demikian, unit observasi tetap 36 cluster independen.
    """
    y = np.asarray(response_matrix, dtype=float)
    codes = np.asarray(group_codes, dtype=int)
    n, n_dimensions = y.shape

    grand_mean = y.mean(axis=0)
    total_ss = float(np.sum((y - grand_mean) ** 2))

    if total_ss <= 1e-14:
        return np.nan, np.nan, 0.0, 0.0

    between_ss = 0.0
    group_sizes = []

    for group in range(n_groups):
        subset = y[codes == group]
        group_size = len(subset)
        group_sizes.append(group_size)

        if group_size == 0:
            return np.nan, np.nan, np.nan, np.nan

        group_mean = subset.mean(axis=0)
        between_ss += group_size * float(
            np.sum((group_mean - grand_mean) ** 2)
        )

    within_ss = max(total_ss - between_ss, 0.0)

    df_between = n_groups - 1
    df_within = n - n_groups

    if within_ss <= 1e-14:
        pseudo_f = np.inf if between_ss > 1e-14 else np.nan
    else:
        pseudo_f = (
            (between_ss / df_between)
            / (within_ss / df_within)
        )

    r_squared = between_ss / total_ss if total_ss > 0 else np.nan
    return (
        float(pseudo_f),
        float(r_squared),
        float(between_ss),
        float(within_ss),
    )


def interaction_permutation_test(
    response_matrix: np.ndarray,
    labels: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    response_matrix = np.asarray(response_matrix, dtype=float)
    labels = np.asarray(labels, dtype=str)
    codes = np.array([RATIO_ORDER.index(value) for value in labels], dtype=int)

    observed_f, r_squared, between_ss, within_ss = pseudo_f_statistic(
        response_matrix, codes, n_groups=3
    )

    if not np.isfinite(observed_f):
        return {
            "pseudo_f": np.nan,
            "df_between": 2,
            "df_within": len(labels) - 3,
            "pseudo_r_squared": r_squared,
            "p_permutation": np.nan,
            "between_ss": between_ss,
            "within_ss": within_ss,
            "status": "no_or_degenerate_contrast_variation",
        }

    n = len(labels)
    permutation_indices = np.argsort(
        rng.random((n_permutations, n)),
        axis=1,
    )
    permuted_codes = codes[permutation_indices]

    grand_mean = response_matrix.mean(axis=0)
    total_ss = float(np.sum((response_matrix - grand_mean) ** 2))

    if total_ss <= 1e-14:
        return {
            "pseudo_f": np.nan,
            "df_between": 2,
            "df_within": n - 3,
            "pseudo_r_squared": np.nan,
            "p_permutation": np.nan,
            "between_ss": 0.0,
            "within_ss": 0.0,
            "status": "no_contrast_variation",
        }

    group_sizes = np.array([
        np.sum(codes == group) for group in range(3)
    ])
    permuted_between = np.zeros(n_permutations, dtype=float)

    for group in range(3):
        membership = (permuted_codes == group)
        group_sums = membership.astype(float) @ response_matrix
        group_means = group_sums / group_sizes[group]
        deviations = group_means - grand_mean
        permuted_between += (
            group_sizes[group] * np.sum(deviations**2, axis=1)
        )

    permuted_within = np.maximum(total_ss - permuted_between, 0.0)
    df_between = 2
    df_within = n - 3

    simulated_f = np.full(n_permutations, np.inf, dtype=float)
    valid = permuted_within > 1e-14
    simulated_f[valid] = (
        (permuted_between[valid] / df_between)
        / (permuted_within[valid] / df_within)
    )
    simulated_f[
        (~valid) & (permuted_between <= 1e-14)
    ] = np.nan

    p_value = monte_carlo_p(observed_f, simulated_f)

    status = "ok"
    if not np.isfinite(within_ss) or within_ss <= 1e-14:
        status = "zero_within_group_variation"

    return {
        "pseudo_f": observed_f,
        "df_between": df_between,
        "df_within": df_within,
        "pseudo_r_squared": r_squared,
        "p_permutation": p_value,
        "between_ss": between_ss,
        "within_ss": within_ss,
        "status": status,
    }


# ============================================================
# 8. DIAGNOSTIK DISPERSI INTERAKSI
# ============================================================

def distances_to_group_centroid(
    response_matrix: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    y = np.asarray(response_matrix, dtype=float)
    labels = np.asarray(labels, dtype=str)

    distances = np.zeros(len(y), dtype=float)

    for ratio in RATIO_ORDER:
        mask = labels == ratio
        if not mask.any():
            continue
        centroid = y[mask].mean(axis=0)
        distances[mask] = np.sqrt(
            np.sum((y[mask] - centroid) ** 2, axis=1)
        )

    return distances


def interaction_dispersion_diagnostic(
    response_matrix: np.ndarray,
    labels: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    distances = distances_to_group_centroid(response_matrix, labels)
    result = kruskal_permutation_test(
        distances,
        labels,
        n_permutations,
        rng,
    )

    return {
        "dispersion_rank_statistic": result["statistic"],
        "df": result["df"],
        "p_permutation": result["p_permutation"],
        "mean_distance_60_40": float(
            distances[np.asarray(labels) == "60:40"].mean()
        ),
        "mean_distance_70_30": float(
            distances[np.asarray(labels) == "70:30"].mean()
        ),
        "mean_distance_80_20": float(
            distances[np.asarray(labels) == "80:20"].mean()
        ),
        "interpretation": (
            "Ada indikasi perbedaan dispersi antarrasio; pseudo-F interaksi "
            "perlu ditafsirkan hati-hati."
            if np.isfinite(result["p_permutation"])
            and result["p_permutation"] < ALPHA
            else
            "Tidak ditemukan indikasi perbedaan dispersi pada diagnostik ini."
        ),
        "status": result["status"],
    }


# ============================================================
# 9. CLUSTER BOOTSTRAP
# ============================================================

def cluster_bootstrap(
    wide: pd.DataFrame,
    n_bootstraps: int,
    rng: np.random.Generator,
) -> dict:
    """
    Bootstrap berstrata rasio. Satu cluster memuat semua tiga scaler,
    sehingga struktur paired/repeated measure tidak terpecah.
    """
    n_ratio = len(RATIO_ORDER)
    n_scaler = len(NORMALIZATION_ORDER)

    grouped_arrays = {}
    for ratio in RATIO_ORDER:
        subset = wide.loc[wide["rasio"] == ratio, NORMALIZATION_ORDER]
        array = subset.to_numpy(dtype=float)
        if len(array) != 12:
            raise ValueError(
                f"Bootstrap mengharapkan 12 cluster untuk rasio {ratio}."
            )
        grouped_arrays[ratio] = array

    boot_cells = np.zeros(
        (n_bootstraps, n_ratio, n_scaler),
        dtype=float,
    )

    for b in range(n_bootstraps):
        for ratio_index, ratio in enumerate(RATIO_ORDER):
            array = grouped_arrays[ratio]
            sampled = rng.integers(0, len(array), size=len(array))
            boot_cells[b, ratio_index, :] = array[sampled].mean(axis=0)

    boot_normalization_means = boot_cells.mean(axis=1)
    boot_ratio_means = boot_cells.mean(axis=2)

    norm_pairs = [
        ("StandardScaler", "MinMaxScaler", 0, 1),
        ("StandardScaler", "RobustScaler", 0, 2),
        ("MinMaxScaler", "RobustScaler", 1, 2),
    ]
    ratio_pairs = [
        ("60:40", "70:30", 0, 1),
        ("60:40", "80:20", 0, 2),
        ("70:30", "80:20", 1, 2),
    ]

    return {
        "boot_cells": boot_cells,
        "boot_normalization_means": boot_normalization_means,
        "boot_ratio_means": boot_ratio_means,
        "normalization_pairs": norm_pairs,
        "ratio_pairs": ratio_pairs,
    }


def create_bootstrap_outputs(
    wide: pd.DataFrame,
    bootstrap: dict,
    run_dir: Path,
) -> None:
    boot_cells = bootstrap["boot_cells"]
    boot_norm = bootstrap["boot_normalization_means"]
    boot_ratio = bootstrap["boot_ratio_means"]

    # Sel perlakuan 3 x 3.
    cell_rows = []
    for ratio_index, ratio in enumerate(RATIO_ORDER):
        for scaler_index, scaler in enumerate(NORMALIZATION_ORDER):
            values = wide.loc[
                wide["rasio"] == ratio, scaler
            ].to_numpy(dtype=float)
            lower, upper = percentile_ci(
                boot_cells[:, ratio_index, scaler_index]
            )
            cell_rows.append({
                "rasio": ratio,
                "normalisasi": scaler,
                "n_clusters": len(values),
                "mean_accuracy": float(values.mean()),
                "sd_accuracy": float(values.std(ddof=1)),
                "median_accuracy": float(np.median(values)),
                "min_accuracy": float(values.min()),
                "max_accuracy": float(values.max()),
                "bootstrap_ci_95_lower": lower,
                "bootstrap_ci_95_upper": upper,
            })

    pd.DataFrame(cell_rows).to_csv(
        run_dir / "accuracy_cell_summary_bootstrap.csv",
        index=False,
    )

    # Efek utama normalisasi.
    norm_rows = []
    for scaler_index, scaler in enumerate(NORMALIZATION_ORDER):
        values = wide[scaler].to_numpy(dtype=float)
        lower, upper = percentile_ci(boot_norm[:, scaler_index])
        norm_rows.append({
            "normalisasi": scaler,
            "mean_accuracy_equal_weighted_across_ratios": float(
                np.mean([
                    wide.loc[wide["rasio"] == ratio, scaler].mean()
                    for ratio in RATIO_ORDER
                ])
            ),
            "sd_cluster_accuracy": float(values.std(ddof=1)),
            "bootstrap_ci_95_lower": lower,
            "bootstrap_ci_95_upper": upper,
        })

    pd.DataFrame(norm_rows).to_csv(
        run_dir / "accuracy_main_effect_normalization.csv",
        index=False,
    )

    norm_pair_rows = []
    for name_a, name_b, index_a, index_b in bootstrap["normalization_pairs"]:
        observed = (
            wide[name_a].mean() - wide[name_b].mean()
        )
        boot_diff = boot_norm[:, index_a] - boot_norm[:, index_b]
        lower, upper = percentile_ci(boot_diff)

        norm_pair_rows.append({
            "comparison": f"{name_a} - {name_b}",
            "mean_difference_accuracy": float(observed),
            "bootstrap_ci_95_lower": lower,
            "bootstrap_ci_95_upper": upper,
        })

    pd.DataFrame(norm_pair_rows).to_csv(
        run_dir / "accuracy_pairwise_normalization_bootstrap.csv",
        index=False,
    )

    # Efek utama rasio dihitung dari rerata tiga scaler dalam setiap cluster.
    ratio_rows = []
    for ratio_index, ratio in enumerate(RATIO_ORDER):
        values = wide.loc[
            wide["rasio"] == ratio, "cluster_mean_accuracy"
        ].to_numpy(dtype=float)
        lower, upper = percentile_ci(boot_ratio[:, ratio_index])
        ratio_rows.append({
            "rasio": ratio,
            "n_clusters": len(values),
            "mean_cluster_accuracy": float(values.mean()),
            "sd_cluster_accuracy": float(values.std(ddof=1)),
            "median_cluster_accuracy": float(np.median(values)),
            "bootstrap_ci_95_lower": lower,
            "bootstrap_ci_95_upper": upper,
        })

    pd.DataFrame(ratio_rows).to_csv(
        run_dir / "accuracy_main_effect_ratio.csv",
        index=False,
    )

    ratio_pair_rows = []
    for name_a, name_b, index_a, index_b in bootstrap["ratio_pairs"]:
        observed_a = wide.loc[
            wide["rasio"] == name_a, "cluster_mean_accuracy"
        ].mean()
        observed_b = wide.loc[
            wide["rasio"] == name_b, "cluster_mean_accuracy"
        ].mean()

        boot_diff = boot_ratio[:, index_a] - boot_ratio[:, index_b]
        lower, upper = percentile_ci(boot_diff)

        ratio_pair_rows.append({
            "comparison": f"{name_a} - {name_b}",
            "mean_difference_accuracy": float(observed_a - observed_b),
            "bootstrap_ci_95_lower": lower,
            "bootstrap_ci_95_upper": upper,
        })

    pd.DataFrame(ratio_pair_rows).to_csv(
        run_dir / "accuracy_pairwise_ratio_bootstrap.csv",
        index=False,
    )

    # Kontras normalization di setiap rasio.
    contrast_by_ratio = []
    contrast_names = [
        ("StandardScaler - MinMaxScaler", 0, 1),
        ("RobustScaler - MinMaxScaler", 2, 1),
    ]

    boot_contrasts = np.zeros(
        (boot_cells.shape[0], 3, 2),
        dtype=float,
    )
    boot_contrasts[:, :, 0] = boot_cells[:, :, 0] - boot_cells[:, :, 1]
    boot_contrasts[:, :, 1] = boot_cells[:, :, 2] - boot_cells[:, :, 1]

    for ratio_index, ratio in enumerate(RATIO_ORDER):
        for contrast_index, (contrast_name, _, _) in enumerate(contrast_names):
            if contrast_index == 0:
                observed = (
                    wide.loc[wide["rasio"] == ratio, "StandardScaler"]
                    - wide.loc[wide["rasio"] == ratio, "MinMaxScaler"]
                ).mean()
            else:
                observed = (
                    wide.loc[wide["rasio"] == ratio, "RobustScaler"]
                    - wide.loc[wide["rasio"] == ratio, "MinMaxScaler"]
                ).mean()

            lower, upper = percentile_ci(
                boot_contrasts[:, ratio_index, contrast_index]
            )
            contrast_by_ratio.append({
                "rasio": ratio,
                "contrast": contrast_name,
                "mean_contrast": float(observed),
                "bootstrap_ci_95_lower": lower,
                "bootstrap_ci_95_upper": upper,
            })

    pd.DataFrame(contrast_by_ratio).to_csv(
        run_dir / "accuracy_interaction_contrast_by_ratio.csv",
        index=False,
    )

    # Difference-in-differences: perubahan kontras terhadap rasio 60:40.
    did_rows = []
    reference_index = 0

    for ratio_index in [1, 2]:
        for contrast_index, (contrast_name, _, _) in enumerate(contrast_names):
            if contrast_index == 0:
                observed_by_ratio = []
                for ratio in RATIO_ORDER:
                    subset = wide.loc[wide["rasio"] == ratio]
                    observed_by_ratio.append(
                        (subset["StandardScaler"] - subset["MinMaxScaler"]).mean()
                    )
            else:
                observed_by_ratio = []
                for ratio in RATIO_ORDER:
                    subset = wide.loc[wide["rasio"] == ratio]
                    observed_by_ratio.append(
                        (subset["RobustScaler"] - subset["MinMaxScaler"]).mean()
                    )

            observed_delta = (
                observed_by_ratio[ratio_index]
                - observed_by_ratio[reference_index]
            )
            boot_delta = (
                boot_contrasts[:, ratio_index, contrast_index]
                - boot_contrasts[:, reference_index, contrast_index]
            )
            lower, upper = percentile_ci(boot_delta)

            did_rows.append({
                "comparison_of_ratios": (
                    f"{RATIO_ORDER[ratio_index]} - {RATIO_ORDER[reference_index]}"
                ),
                "normalization_contrast": contrast_name,
                "difference_in_difference": float(observed_delta),
                "bootstrap_ci_95_lower": lower,
                "bootstrap_ci_95_upper": upper,
            })

    pd.DataFrame(did_rows).to_csv(
        run_dir / "accuracy_interaction_difference_in_difference.csv",
        index=False,
    )


# ============================================================
# 10. ANALISIS SENSITIVITAS CR1
# ============================================================

def cr1_sensitivity_analysis(
    df: pd.DataFrame,
    run_dir: Path,
) -> pd.DataFrame:
    """
    Pemeriksaan pembanding menggunakan OLS faktorial + CR1.

    Jika kovarians term singular, hasil diberi status rank_deficient.
    P-value tidak dipaksakan menggunakan pseudoinverse.
    """
    rows = []

    try:
        import statsmodels.formula.api as smf
        from patsy import dmatrices

        data = df.copy()
        data["normalisasi"] = pd.Categorical(
            data["normalisasi"],
            categories=NORMALIZATION_ORDER,
            ordered=True,
        )
        data["rasio"] = pd.Categorical(
            data["rasio"],
            categories=RATIO_ORDER,
            ordered=True,
        )

        formula = (
            "accuracy ~ C(normalisasi, Sum) * C(rasio, Sum)"
        )
        model = smf.ols(formula, data=data)
        result = model.fit(
            cov_type="cluster",
            cov_kwds={
                "groups": data["partition_group"],
                "use_correction": True,
            },
            use_t=True,
        )

        _, design = dmatrices(
            formula,
            data=data,
            return_type="dataframe",
        )
        design_info = design.design_info

        parameter_names = list(result.params.index)
        beta = result.params.to_numpy(dtype=float)
        covariance = result.cov_params().loc[
            parameter_names, parameter_names
        ].to_numpy(dtype=float)
        name_to_index = {
            name: index for index, name in enumerate(parameter_names)
        }

        df_cluster = data["partition_group"].nunique() - 1

        for term, term_slice in design_info.term_name_slices.items():
            if term == "Intercept":
                continue

            term_columns = list(design_info.column_names[term_slice])
            indices = [name_to_index[name] for name in term_columns]
            term_beta = beta[indices]
            term_covariance = covariance[np.ix_(indices, indices)]
            q = len(indices)

            rank = int(np.linalg.matrix_rank(term_covariance, tol=1e-10))
            if (
                rank < q
                or not np.isfinite(term_covariance).all()
                or not np.isfinite(term_beta).all()
            ):
                rows.append({
                    "effect": term,
                    "wald_f": np.nan,
                    "df1": q,
                    "df2_cluster_minus_1": df_cluster,
                    "p_value": np.nan,
                    "covariance_rank": rank,
                    "required_rank": q,
                    "status": "rank_deficient_or_invalid_covariance",
                })
                continue

            statistic = float(
                term_beta.T
                @ np.linalg.solve(term_covariance, term_beta)
            )
            f_value = statistic / q
            p_value = float(
                f_distribution.sf(f_value, q, df_cluster)
            )

            rows.append({
                "effect": term,
                "wald_f": f_value,
                "df1": q,
                "df2_cluster_minus_1": df_cluster,
                "p_value": p_value,
                "covariance_rank": rank,
                "required_rank": q,
                "status": "ok_CR1_sensitivity_only",
            })

        with open(
            run_dir / "cr1_sensitivity_model_summary.txt",
            "w",
            encoding="utf-8",
        ) as file:
            file.write(str(result.summary()))

    except Exception as exc:
        rows.append({
            "effect": "all",
            "wald_f": np.nan,
            "df1": np.nan,
            "df2_cluster_minus_1": np.nan,
            "p_value": np.nan,
            "covariance_rank": np.nan,
            "required_rank": np.nan,
            "status": f"failed: {exc}",
        })

    return pd.DataFrame(rows)


# ============================================================
# 11. LEAVE-ONE-CLUSTER-OUT SENSITIVITY
# ============================================================

def leave_one_cluster_out_interaction(
    wide: pd.DataFrame,
) -> pd.DataFrame:
    labels = wide["rasio"].to_numpy(dtype=str)
    response = wide[
        ["contrast_standard_minmax", "contrast_robust_minmax"]
    ].to_numpy(dtype=float)

    rows = []

    for index in range(len(wide)):
        keep = np.arange(len(wide)) != index
        f_value, r_squared, between_ss, within_ss = pseudo_f_statistic(
            response[keep],
            np.array([
                RATIO_ORDER.index(value)
                for value in labels[keep]
            ]),
            n_groups=3,
        )

        rows.append({
            "cluster_removed": wide.iloc[index]["partition_group"],
            "ratio_removed": labels[index],
            "pseudo_f_without_cluster": f_value,
            "pseudo_r_squared_without_cluster": r_squared,
            "between_ss": between_ss,
            "within_ss": within_ss,
        })

    return pd.DataFrame(rows)


# ============================================================
# 12. RINGKASAN DESKRIPTIF DAN GRAFIK
# ============================================================

def create_descriptive_outputs(
    wide: pd.DataFrame,
    run_dir: Path,
) -> None:
    summary_rows = []

    for ratio in RATIO_ORDER:
        subset = wide.loc[wide["rasio"] == ratio]
        for scaler in NORMALIZATION_ORDER:
            values = subset[scaler].to_numpy(dtype=float)
            summary_rows.append({
                "rasio": ratio,
                "normalisasi": scaler,
                "n_clusters": len(values),
                "mean_accuracy": float(values.mean()),
                "sd_accuracy": float(values.std(ddof=1)),
                "median_accuracy": float(np.median(values)),
                "q1": float(np.quantile(values, 0.25)),
                "q3": float(np.quantile(values, 0.75)),
                "min": float(values.min()),
                "max": float(values.max()),
                "n_perfect_accuracy": int(np.sum(values == 1.0)),
            })

    pd.DataFrame(summary_rows).to_csv(
        run_dir / "accuracy_descriptive_by_treatment.csv",
        index=False,
    )

    means = (
        wide.melt(
            id_vars=["partition_group", "rasio"],
            value_vars=NORMALIZATION_ORDER,
            var_name="normalisasi",
            value_name="accuracy",
        )
        .groupby(["rasio", "normalisasi"], observed=False)["accuracy"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for scaler in NORMALIZATION_ORDER:
        subset = means.loc[means["normalisasi"] == scaler]
        ax.plot(
            subset["rasio"],
            subset["accuracy"],
            marker="o",
            linewidth=2,
            label=scaler,
        )

    ax.set_title("Interaction Plot Accuracy: Rerata per Cluster")
    ax.set_xlabel("Rasio train:test")
    ax.set_ylabel("Rerata accuracy")
    ax.set_ylim(
        max(0.0, float(means["accuracy"].min()) - 0.005),
        1.002,
    )
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        run_dir / "figures" / "accuracy_interaction_plot.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    # Visualisasi kontras dalam-cluster untuk melihat pola interaksi.
    contrast_means = (
        wide.groupby("rasio", observed=False)[
            ["contrast_standard_minmax", "contrast_robust_minmax"]
        ]
        .mean()
        .reindex(RATIO_ORDER)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        contrast_means["rasio"],
        contrast_means["contrast_standard_minmax"],
        marker="o",
        linewidth=2,
        label="StandardScaler - MinMaxScaler",
    )
    ax.plot(
        contrast_means["rasio"],
        contrast_means["contrast_robust_minmax"],
        marker="s",
        linewidth=2,
        label="RobustScaler - MinMaxScaler",
    )
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_title("Kontras Normalisasi per Rasio")
    ax.set_xlabel("Rasio train:test")
    ax.set_ylabel("Selisih accuracy dalam cluster")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        run_dir / "figures" / "accuracy_normalization_contrasts.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# ============================================================
# 13. LAPORAN METODOLOGI DAN KEPUTUSAN
# ============================================================

def write_method_note(
    run_dir: Path,
    n_permutations: int,
    n_bootstraps: int,
    seed: int,
    tests: pd.DataFrame,
    dispersion: dict,
) -> None:
    interaction_row = tests.loc[
        tests["effect"] == "Interaksi normalisasi x rasio"
    ]
    interaction_p = (
        interaction_row.iloc[0]["p_value"]
        if not interaction_row.empty else np.nan
    )

    if not np.isfinite(interaction_p):
        interaction_decision = (
            "Uji interaksi tidak menghasilkan p-value yang valid. "
            "Jangan menyimpulkan signifikan atau tidak signifikan."
        )
    elif interaction_p < ALPHA:
        interaction_decision = (
            "Terdapat bukti bahwa centroid vektor kontras normalisasi "
            "berbeda antarrasio pada uji bootstrap berstrata. Periksa "
            "ukuran efek, interval bootstrap, dan analisis sensitivitas."
        )
    else:
        interaction_decision = (
            "Tidak ditemukan bukti yang cukup bahwa centroid vektor kontras "
            "normalisasi berbeda antarrasio pada taraf 5%."
        )

    note = f"""
CATATAN METODOLOGI ANALISIS V3

Data masukan:
{INPUT_FILE}

Unit analisis:
- 108 pengukuran metode-normalisasi.
- 36 cluster partisi independen.
- 12 cluster pada setiap rasio.
- Tiga metode normalisasi merupakan pengukuran berpasangan dalam cluster.

Pengujian utama:
1. Normalisasi: Friedman permutation test dengan permutasi label scaler
   di dalam setiap cluster.
2. Rasio: restricted/null-centered cluster bootstrap pada statistik F
   rerata tiga scaler per cluster. Unit analisis adalah cluster, bukan
   108 baris. Residual di-resample di dalam kelompok rasio untuk
   mempertahankan pola dispersi empiris tiap rasio.
4. Interaksi: restricted/null-centered cluster bootstrap pada pseudo-F
   multivariat dari dua kontras dalam-cluster: StandardScaler - MinMaxScaler
   dan RobustScaler - MinMaxScaler.
5. Sensitivitas: Kruskal-Wallis permutation dan PERMANOVA-like permutation
   pseudo-F, disertai diagnostik dispersi. Hasil permutasi sensitif terhadap
   asumsi exchangeability antarrasio.
6. Interval: percentile cluster bootstrap berstrata rasio yang mengambil
   ketiga scaler dari cluster yang sama secara bersama-sama.
7. CR1: analisis sensitivitas. Jika matriks kovarians term singular,
   skrip tidak memaksakan p-value.

Jumlah permutation: {n_permutations}
Jumlah bootstrap: {n_bootstraps}
Random seed: {seed}
Taraf signifikansi: {ALPHA}

Asumsi penting:
- Permutasi normalisasi mengasumsikan label scaler dapat dipertukarkan
  di dalam cluster di bawah hipotesis nol.
- Uji rasio dan interaksi utama memakai restricted/null-centered bootstrap
  berstrata rasio. Metode ini mempertahankan residual empiris per kelompok,
  sehingga tidak menyatukan dispersi antarrasio. Validitasnya tetap bergantung
  pada keterwakilan distribusi cluster oleh 12 cluster per rasio.
- Uji permutasi Kruskal-Wallis dan pseudo-F disajikan sebagai sensitivitas.
  Uji tersebut mengasumsikan exchangeability antarrasio dan dapat sensitif
  terhadap perbedaan dispersi.
- Hasil permutation test tidak otomatis memiliki interpretasi kausal
  apabila rasio tidak dialokasikan secara acak.

Keputusan interaksi:
{interaction_decision}

Diagnostik dispersi:
{dispersion.get("interpretation", "Tidak tersedia")}

Batasan:
Accuracy memiliki rentang 0 sampai 1 dan dapat mengalami ceiling effect.
Bootstrap restricted mempertahankan residual empiris masing-masing rasio,
tetapi hanya menggunakan 12 cluster per kelompok. Uji permutation yang
disajikan sebagai sensitivitas tetap memerlukan asumsi exchangeability
antarrasio dan dapat sensitif terhadap perbedaan dispersi.
"""
    (run_dir / "methodology_and_interpretation_notes.txt").write_text(
        note.strip() + "\n",
        encoding="utf-8",
    )


# ============================================================
# 14. PROGRAM UTAMA
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Analisis inferensial accuracy primer dengan unit analisis "
            "36 cluster partisi."
        )
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help=f"Jumlah permutasi Monte Carlo (default: {DEFAULT_PERMUTATIONS}).",
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=DEFAULT_BOOTSTRAPS,
        help=f"Jumlah cluster bootstrap (default: {DEFAULT_BOOTSTRAPS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    if args.permutations < 999:
        raise ValueError(
            "Gunakan minimal 999 permutasi agar resolusi p-value memadai."
        )
    if args.bootstraps < 1000:
        raise ValueError(
            "Gunakan minimal 1000 bootstrap untuk interval kepercayaan."
        )

    run_dir = make_run_directory()
    rng_tests = np.random.default_rng(args.seed)
    rng_bootstrap = np.random.default_rng(args.seed + 1)

    section("ANALISIS ACCURACY PRIMER: VERSI 3")
    print("Input :", INPUT_FILE)
    print("Output:", run_dir)
    print("Permutasi:", args.permutations)
    print("Bootstrap:", args.bootstraps)
    print("Seed:", args.seed)

    df, validation = load_and_validate()
    save_csv(validation, run_dir, "data_design_validation.csv")

    wide = build_cluster_table(df)
    save_csv(wide, run_dir, "accuracy_cluster_level_data.csv")

    create_descriptive_outputs(wide, run_dir)

    # Matriks berpasangan untuk metode normalisasi.
    accuracy_matrix = wide[NORMALIZATION_ORDER].to_numpy(dtype=float)

    # 1. Normalisasi: repeated measures di dalam cluster.
    section("2. EFEK UTAMA NORMALISASI: FRIEDMAN PERMUTATION")
    normalization_test = friedman_permutation_test(
        accuracy_matrix,
        args.permutations,
        rng_tests,
    )
    print(normalization_test)

    # 2. Rasio: satu ringkasan accuracy per cluster.
    section("3. EFEK UTAMA RASIO: NULL-CENTERED CLUSTER BOOTSTRAP")
    ratio_values = wide["cluster_mean_accuracy"].to_numpy(dtype=float)
    ratio_labels = wide["rasio"].to_numpy(dtype=str)

    # Uji utama rasio: bootstrap null-centered yang mempertahankan dispersi
    # dalam masing-masing kelompok rasio.
    ratio_bootstrap_test = null_centered_stratified_cluster_bootstrap(
        ratio_values,
        ratio_labels,
        one_way_f_statistic,
        args.bootstraps,
        rng_bootstrap,
    )
    print("Uji bootstrap utama:", ratio_bootstrap_test)

    # Uji peringkat permutasi sebagai sensitivitas, bukan uji mean primer.
    ratio_test = kruskal_permutation_test(
        ratio_values,
        ratio_labels,
        args.permutations,
        rng_tests,
    )
    print("Uji sensitivitas Kruskal-Wallis:", ratio_test)

    # 3. Interaksi: vektor dua kontras scaler per cluster.
    section("4. INTERAKSI: NULL-CENTERED MULTIVARIATE CLUSTER BOOTSTRAP")
    contrast_matrix = wide[
        [
            "contrast_standard_minmax",
            "contrast_robust_minmax",
        ]
    ].to_numpy(dtype=float)

    interaction_labels = wide["rasio"].to_numpy(dtype=str)

    # Uji utama interaksi: restricted/null-centered bootstrap per kelompok.
    interaction_bootstrap_test = null_centered_stratified_cluster_bootstrap(
        contrast_matrix,
        interaction_labels,
        pseudo_f_statistic,
        args.bootstraps,
        rng_bootstrap,
    )
    print("Uji bootstrap utama:", interaction_bootstrap_test)

    # PERMANOVA-like permutation pseudo-F dipertahankan sebagai sensitivitas.
    interaction_test = interaction_permutation_test(
        contrast_matrix,
        interaction_labels,
        args.permutations,
        rng_tests,
    )
    print("Uji sensitivitas pseudo-F permutation:", interaction_test)

    # 4. Pemeriksaan dispersi untuk interpretasi uji sensitivitas.
    section("5. DIAGNOSTIK DISPERSI VEKTOR KONTRAS")
    dispersion = interaction_dispersion_diagnostic(
        contrast_matrix,
        wide["rasio"].to_numpy(dtype=str),
        args.permutations,
        rng_tests,
    )
    print(dispersion)

    # Konsolidasi tiga uji primer dan koreksi Holm.
    tests = pd.DataFrame([
        {
            "effect": "Efek utama normalisasi",
            "primary_test": "Friedman permutation within-cluster",
            "statistic": normalization_test["statistic"],
            "df": normalization_test["df"],
            "p_value": normalization_test["p_permutation"],
            "effect_size": normalization_test.get("effect_size_kendall_w", np.nan),
            "effect_size_name": "Kendall_W",
            "status": normalization_test["status"],
            "unit_of_analysis": "36 paired clusters",
            "secondary_sensitivity_p": np.nan,
        },
        {
            "effect": "Efek utama rasio",
            "primary_test": "Null-centered stratified cluster bootstrap F",
            "statistic": ratio_bootstrap_test["statistic"],
            "df": "2,33",
            "p_value": ratio_bootstrap_test["p_bootstrap"],
            "effect_size": ratio_bootstrap_test.get("effect_size", np.nan),
            "effect_size_name": "cluster_mean_R_squared",
            "status": ratio_bootstrap_test["status"],
            "unit_of_analysis": "36 cluster means",
            "secondary_sensitivity_p": ratio_test["p_permutation"],
        },
        {
            "effect": "Interaksi normalisasi x rasio",
            "primary_test": "Null-centered stratified cluster bootstrap multivariate pseudo-F",
            "statistic": interaction_bootstrap_test["statistic"],
            "df": "2,33",
            "p_value": interaction_bootstrap_test["p_bootstrap"],
            "effect_size": interaction_bootstrap_test.get("effect_size", np.nan),
            "effect_size_name": "contrast_pseudo_R_squared",
            "status": interaction_bootstrap_test["status"],
            "unit_of_analysis": "36 paired cluster contrast vectors",
            "secondary_sensitivity_p": interaction_test["p_permutation"],
        },
    ])

    valid_p = tests["p_value"].notna()
    tests["p_holm_three_primary_tests"] = np.nan
    if valid_p.any():
        adjusted = multipletests(
            tests.loc[valid_p, "p_value"].to_numpy(),
            alpha=ALPHA,
            method="holm",
        )[1]
        tests.loc[valid_p, "p_holm_three_primary_tests"] = adjusted

    tests["alpha"] = ALPHA
    tests["significant_raw"] = (
        tests["p_value"].notna() & (tests["p_value"] < ALPHA)
    )
    tests["significant_holm"] = (
        tests["p_holm_three_primary_tests"].notna()
        & (tests["p_holm_three_primary_tests"] < ALPHA)
    )
    save_csv(tests, run_dir, "accuracy_primary_inferential_tests.csv")

    dispersion_frame = pd.DataFrame([dispersion])
    save_csv(
        dispersion_frame,
        run_dir,
        "accuracy_interaction_dispersion_diagnostic.csv",
    )

    bootstrap_test_diagnostics = pd.DataFrame([
        {"effect": "ratio", **ratio_bootstrap_test},
        {"effect": "interaction", **interaction_bootstrap_test},
    ])
    save_csv(
        bootstrap_test_diagnostics,
        run_dir,
        "accuracy_null_bootstrap_test_diagnostics.csv",
    )

    secondary_tests = pd.DataFrame([
        {
            "effect": "ratio_distribution",
            "test": "Kruskal-Wallis permutation",
            "statistic": ratio_test["statistic"],
            "df": ratio_test["df"],
            "p_permutation": ratio_test["p_permutation"],
            "status": ratio_test["status"],
        },
        {
            "effect": "normalization_x_ratio_centroids",
            "test": "Multivariate pseudo-F permutation",
            "statistic": interaction_test["pseudo_f"],
            "df": f'{interaction_test["df_between"]},{interaction_test["df_within"]}',
            "p_permutation": interaction_test["p_permutation"],
            "status": interaction_test["status"],
        },
    ])
    save_csv(
        secondary_tests,
        run_dir,
        "accuracy_secondary_permutation_tests.csv",
    )

    # 5. Bootstrap cluster-berstrata untuk interval estimasi.
    section("6. CLUSTER BOOTSTRAP DAN INTERVAL KEPERCAYAAN")
    bootstrap = cluster_bootstrap(
        wide,
        args.bootstraps,
        rng_bootstrap,
    )
    create_bootstrap_outputs(wide, bootstrap, run_dir)

    # 6. CR1 sebagai analisis sensitivitas.
    section("7. ANALISIS SENSITIVITAS CLUSTER-ROBUST CR1")
    cr1_results = cr1_sensitivity_analysis(df, run_dir)
    save_csv(cr1_results, run_dir, "accuracy_CR1_sensitivity.csv")
    print(cr1_results.to_string(index=False))

    # 7. Leave-one-cluster-out untuk menguji pengaruh cluster individual.
    section("8. LEAVE-ONE-CLUSTER-OUT INTERACTION SENSITIVITY")
    loco = leave_one_cluster_out_interaction(wide)
    save_csv(loco, run_dir, "accuracy_interaction_leave_one_cluster_out.csv")

    loco_summary = pd.DataFrame([{
        "n_clusters": len(loco),
        "pseudo_f_min": float(loco["pseudo_f_without_cluster"].min()),
        "pseudo_f_max": float(loco["pseudo_f_without_cluster"].max()),
        "pseudo_r_squared_min": float(
            loco["pseudo_r_squared_without_cluster"].min()
        ),
        "pseudo_r_squared_max": float(
            loco["pseudo_r_squared_without_cluster"].max()
        ),
        "interpretation": (
            "Periksa apakah penghapusan satu cluster mengubah besar efek "
            "interaksi secara ekstrem. Analisis ini merupakan diagnostik "
            "pengaruh, bukan pengujian p-value."
        ),
    }])
    save_csv(
        loco_summary,
        run_dir,
        "accuracy_interaction_leave_one_cluster_out_summary.csv",
    )

    write_method_note(
        run_dir,
        args.permutations,
        args.bootstraps,
        args.seed,
        tests,
        dispersion,
    )

    metadata = {
        "script": "06_inferential_analysis_v3.py",
        "input_file": str(INPUT_FILE),
        "run_directory": str(run_dir),
        "n_permutations": args.permutations,
        "n_bootstraps": args.bootstraps,
        "random_seed": args.seed,
        "n_observations": int(len(df)),
        "n_clusters": int(df["partition_group"].nunique()),
        "ratios": RATIO_ORDER,
        "normalizations": NORMALIZATION_ORDER,
        "primary_metric": "accuracy",
        "primary_ratio_interaction_inference": "null_centered_stratified_cluster_bootstrap",
        "secondary_inference": "permutation_rank_and_pseudo_F_sensitivity",
        "previous_outputs_modified": False,
        "dataset_modified": False,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    section("ANALISIS V3 SELESAI")
    print("Folder hasil:", run_dir)
    print("\nFile utama:")
    for filename in [
        "data_design_validation.csv",
        "accuracy_primary_inferential_tests.csv",
        "accuracy_cell_summary_bootstrap.csv",
        "accuracy_main_effect_normalization.csv",
        "accuracy_main_effect_ratio.csv",
        "accuracy_interaction_difference_in_difference.csv",
        "accuracy_interaction_dispersion_diagnostic.csv",
        "accuracy_null_bootstrap_test_diagnostics.csv",
        "accuracy_secondary_permutation_tests.csv",
        "accuracy_CR1_sensitivity.csv",
        "accuracy_interaction_leave_one_cluster_out_summary.csv",
        "methodology_and_interpretation_notes.txt",
    ]:
        path = run_dir / filename
        if path.exists():
            print(" -", path.name)

    print(
        "\nPENTING: Gunakan accuracy_primary_inferential_tests.csv sebagai "
        "ringkasan tiga pengujian primer. Periksa juga diagnostik dispersi, "
        "interval bootstrap, serta analisis CR1 sebelum menyusun kesimpulan."
    )


if __name__ == "__main__":
    warnings.filterwarnings("default", category=RuntimeWarning)
    main()
