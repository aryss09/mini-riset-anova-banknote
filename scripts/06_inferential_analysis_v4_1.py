#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_inferential_analysis_v4_1.py

Analisis accuracy primer + post-hoc bootstrap berpasangan untuk desain
faktorial 3 x 3 dengan 36 cluster.

STRUKTUR DATA
- Setiap cluster = satu partition pada satu rasio.
- Setiap cluster memiliki 3 accuracy: StandardScaler, MinMaxScaler,
  dan RobustScaler.
- Normalisasi adalah faktor repeated-measures (within-cluster).
- Rasio adalah faktor between-cluster.
- Unit resampling selalu cluster, bukan baris eksperimen individual.

PENGUJIAN GLOBAL DAN POST-HOC
- Omnibus tiap faktor memakai joint max-|t| dari keluarga kontras yang sama
  dengan post-hoc, sehingga gatekeeping global dan pasangan selaras.
- Interval simultan memakai max-standardized-deviation dengan fixed bootstrap SD;
  metode ini berbeda dari studentized max-|t| agar tidak kehilangan replikasi
  hanya karena standard error per-replikasi bernilai nol.
- Friedman dan bootstrap F/pseudo-F versi 3 disimpan sebagai sensitivitas.

POST-HOC
1. Normalisasi:
   - Tiga perbandingan berpasangan.
   - Selisih dihitung dalam cluster, lalu dirata-ratakan dengan bobot
     sama untuk setiap rasio.
   - Null bootstrap mempertahankan stratifikasi rasio dan struktur pasangan.

2. Rasio:
   - Tiga perbandingan cluster mean accuracy antarrasio.
   - Null bootstrap men-center residual di dalam masing-masing kelompok.
   - Standard error menggunakan bentuk Welch untuk mengakomodasi
     varians kelompok yang berbeda.

3. Interaksi:
   - Dua kontras independen: StandardScaler-MinMaxScaler dan
     RobustScaler-MinMaxScaler.
   - Setiap pasangan rasio dibandingkan pada kedua kontras (6 pengujian).
   - Null bootstrap mempertahankan vektor kontras dua dimensi per cluster.

KOREKSI DAN INTERVAL
- Koreksi Holm dan p-value single-step max-T disediakan dalam setiap
  keluarga post-hoc.
- Interval simultan 95% dihitung dengan bootstrap
  max-standardized-deviation (max-|Z|) dengan skala tetap per kontras.
- Interval simultan mempertimbangkan korelasi antarperbandingan.
- P-value bootstrap dan interval simultan memiliki pendekatan resampling
  yang konsisten, tetapi tidak identik dengan uji parametrik klasik.

CATATAN
- Hasil post-hoc tetap eksploratif/sekunder apabila uji omnibus faktor
  yang bersangkutan tidak signifikan.
- Interval simultan tidak mengubah hasil omnibus.
- Efek rasio dan interaksi perlu ditafsirkan dengan memperhatikan
  perbedaan dispersi dan ceiling effect.
- Skrip hanya membaca experiment_results.csv.
- Semua keluaran disimpan pada folder inferential_analysis_v4_1 dengan
  subfolder run timestamp baru. Tidak ada dataset, skrip lama, atau
  hasil versi sebelumnya yang diubah.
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

from scipy.stats import rankdata, f as f_dist
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "experiment" / "experiment_results.csv"
OUTPUT_ROOT = BASE_DIR / "results" / "inferential_analysis_v4_1"

NORMALIZATION_ORDER = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
]
RATIO_ORDER = ["60:40", "70:30", "80:20"]

ALPHA = 0.05
DEFAULT_PERMUTATIONS = 100_000
DEFAULT_BOOTSTRAPS = 20_000
DEFAULT_SEED = 20261209

NORMALIZATION_PAIRS = [
    ("StandardScaler", "MinMaxScaler"),
    ("StandardScaler", "RobustScaler"),
    ("MinMaxScaler", "RobustScaler"),
]
RATIO_PAIRS = [
    ("60:40", "70:30"),
    ("60:40", "80:20"),
    ("70:30", "80:20"),
]
INTERACTION_CONTRASTS = [
    ("StandardScaler - MinMaxScaler", "contrast_standard_minmax", 0),
    ("RobustScaler - MinMaxScaler", "contrast_robust_minmax", 1),
]


# ============================================================
# 2. UTILITAS
# ============================================================

def section(title: str) -> None:
    print("\n" + "=" * 84)
    print(title)
    print("=" * 84)


def save_csv(frame: pd.DataFrame, run_dir: Path, filename: str) -> None:
    path = run_dir / filename
    frame.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def parse_confusion_matrix(value) -> np.ndarray:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    matrix = np.asarray(value, dtype=int)
    if matrix.shape != (2, 2):
        raise ValueError(f"Confusion matrix harus 2x2, ditemukan {matrix.shape}.")
    if (matrix < 0).any():
        raise ValueError("Confusion matrix tidak boleh berisi nilai negatif.")
    return matrix


def monte_carlo_p(observed: float, simulated: np.ndarray) -> float:
    simulated = np.asarray(simulated, dtype=float)
    simulated = simulated[~np.isnan(simulated)]
    if np.isnan(observed) or simulated.size == 0:
        return np.nan
    return float(
        (1 + np.sum(simulated >= observed - 1e-12))
        / (simulated.size + 1)
    )


def two_sided_bootstrap_p(observed_t: float, simulated_t: np.ndarray) -> float:
    simulated_t = np.asarray(simulated_t, dtype=float)
    simulated_t = simulated_t[~np.isnan(simulated_t)]
    if not np.isfinite(observed_t) or simulated_t.size == 0:
        return np.nan
    return float(
        (1 + np.sum(np.abs(simulated_t) >= abs(observed_t) - 1e-12))
        / (simulated_t.size + 1)
    )


def studentized_values(
    numerator: np.ndarray,
    standard_error: np.ndarray,
    tolerance: float = 1e-14,
) -> np.ndarray:
    numerator = np.asarray(numerator, dtype=float)
    standard_error = np.asarray(standard_error, dtype=float)
    output = np.full(np.broadcast_shapes(numerator.shape, standard_error.shape),
                     np.nan, dtype=float)

    numerator, standard_error = np.broadcast_arrays(
        numerator, standard_error
    )
    valid = standard_error > tolerance
    output[valid] = numerator[valid] / standard_error[valid]

    zero_se = ~valid
    zero_num = np.abs(numerator) <= tolerance
    output[zero_se & zero_num] = 0.0
    output[zero_se & ~zero_num] = np.sign(
        numerator[zero_se & ~zero_num]
    ) * np.inf

    return output



def max_t_adjusted_p_values(observed_t: np.ndarray, null_t: np.ndarray) -> np.ndarray:
    """Single-step family-wise adjusted p-values from joint max-|t| bootstrap."""
    observed_t = np.asarray(observed_t, dtype=float).reshape(-1)
    null_t = np.asarray(null_t, dtype=float)
    valid = ~np.isnan(null_t).any(axis=1)
    valid_null = null_t[valid]
    if len(valid_null) == 0:
        return np.full(len(observed_t), np.nan)
    simulated_max = np.max(np.abs(valid_null), axis=1)
    adjusted = []
    for value in observed_t:
        if np.isnan(value):
            adjusted.append(np.nan)
        else:
            adjusted.append(float(
                (1 + np.sum(simulated_max >= abs(value) - 1e-12))
                / (len(simulated_max) + 1)
            ))
    return np.asarray(adjusted, dtype=float)


def max_t_bootstrap_p(observed_t: np.ndarray, null_t: np.ndarray) -> tuple[float, float, int]:
    """Global max-|t| p-value from a joint null bootstrap family."""
    observed_t = np.asarray(observed_t, dtype=float).reshape(-1)
    null_t = np.asarray(null_t, dtype=float)
    if null_t.ndim != 2 or null_t.shape[1] != len(observed_t):
        raise ValueError("Dimensi bootstrap max-T tidak konsisten.")

    valid = ~np.isnan(null_t).any(axis=1)
    valid_null = null_t[valid]
    if len(valid_null) == 0 or np.isnan(observed_t).any():
        return np.nan, 0.0, 0

    observed_max = float(np.max(np.abs(observed_t)))
    simulated_max = np.max(np.abs(valid_null), axis=1)
    p_value = float(
        (1 + np.sum(simulated_max >= observed_max - 1e-12))
        / (len(simulated_max) + 1)
    )
    return p_value, float(len(valid_null) / len(null_t)), int(len(valid_null))

def sample_variance_axis1(samples: np.ndarray) -> np.ndarray:
    return np.var(samples, axis=1, ddof=1)


def make_run_directory() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# ============================================================
# 3. MEMUAT DATA DAN MEMVALIDASI STRUKTUR CLUSTER
# ============================================================

def load_and_prepare() -> tuple[pd.DataFrame, pd.DataFrame]:
    section("1. MEMUAT DAN MEMVALIDASI DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {INPUT_FILE}\n"
            "Simpan skrip di folder scripts/ dan pastikan file eksperimen ada."
        )

    df = pd.read_csv(INPUT_FILE)
    required = [
        "partition_id", "normalisasi", "rasio", "n_test",
        "accuracy", "confusion_matrix",
    ]
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    for column in ["n_test", "accuracy"]:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    if df[required].isna().any().any():
        raise ValueError("Terdapat nilai kosong/invalid pada kolom wajib.")

    if not df["accuracy"].between(0, 1).all():
        raise ValueError("Accuracy harus berada pada rentang 0 sampai 1.")
    if (df["n_test"] <= 0).any():
        raise ValueError("n_test harus lebih besar dari nol.")

    df["normalisasi"] = df["normalisasi"].astype(str)
    df["rasio"] = df["rasio"].astype(str)

    if set(df["normalisasi"]) != set(NORMALIZATION_ORDER):
        raise ValueError("Kategori normalisasi tidak sesuai konfigurasi.")
    if set(df["rasio"]) != set(RATIO_ORDER):
        raise ValueError("Kategori rasio tidak sesuai konfigurasi.")

    df["partition_group"] = (
        df["rasio"] + "::" + df["partition_id"].astype(str)
    )

    if df.duplicated(["partition_group", "normalisasi"]).any():
        raise ValueError("Ditemukan duplikasi partition_group x normalisasi.")

    matrices = df["confusion_matrix"].apply(parse_confusion_matrix)
    df["correct_from_cm"] = matrices.apply(
        lambda m: int(m[0, 0] + m[1, 1])
    )
    df["cm_total"] = matrices.apply(lambda m: int(m.sum()))

    if not (df["cm_total"] == df["n_test"]).all():
        raise ValueError("Total confusion matrix tidak sama dengan n_test.")

    recomputed = df["correct_from_cm"] / df["n_test"]
    if not np.allclose(recomputed, df["accuracy"], atol=1e-6, rtol=0):
        raise ValueError("Accuracy tidak konsisten dengan confusion matrix.")

    cluster_n = df.groupby("partition_group").size()
    scaler_n = df.groupby("partition_group")["normalisasi"].nunique()
    ratio_n = df.groupby("partition_group")["rasio"].nunique()
    test_n = df.groupby("partition_group")["n_test"].nunique()

    if not (cluster_n == 3).all():
        raise ValueError("Setiap cluster harus memiliki tepat tiga baris.")
    if not (scaler_n == 3).all():
        raise ValueError("Setiap cluster harus memiliki ketiga scaler.")
    if not (ratio_n == 1).all():
        raise ValueError("Satu cluster tidak boleh mencakup beberapa rasio.")
    if not (test_n == 1).all():
        raise ValueError("n_test harus sama untuk tiga scaler dalam cluster.")

    wide = (
        df.pivot(
            index=["partition_group", "rasio"],
            columns="normalisasi",
            values="accuracy",
        )
        .reset_index()
    )
    wide.columns.name = None

    for scaler in NORMALIZATION_ORDER:
        if scaler not in wide.columns:
            raise ValueError(f"Kolom {scaler} tidak ditemukan.")

    wide["cluster_mean_accuracy"] = wide[NORMALIZATION_ORDER].mean(axis=1)
    wide["contrast_standard_minmax"] = (
        wide["StandardScaler"] - wide["MinMaxScaler"]
    )
    wide["contrast_robust_minmax"] = (
        wide["RobustScaler"] - wide["MinMaxScaler"]
    )

    wide["rasio"] = wide["rasio"].astype(str)
    wide = wide.sort_values(
        ["rasio", "partition_group"],
        key=lambda s: s.map(
            {ratio: i for i, ratio in enumerate(RATIO_ORDER)}
        ) if s.name == "rasio" else s,
    ).reset_index(drop=True)

    cell_n = df.groupby(["rasio", "normalisasi"]).size()
    if len(df) != 108:
        raise ValueError(f"Diharapkan 108 baris, ditemukan {len(df)}.")
    if wide["partition_group"].nunique() != 36:
        raise ValueError("Diharapkan 36 cluster partisi.")
    if not (cell_n == 12).all():
        raise ValueError("Setiap kombinasi perlakuan harus memiliki 12 replikasi.")

    validation = pd.DataFrame([{
        "n_experiment_rows": len(df),
        "n_clusters": wide["partition_group"].nunique(),
        "n_ratios": df["rasio"].nunique(),
        "n_normalizations": df["normalisasi"].nunique(),
        "rows_per_cluster": 3,
        "clusters_per_ratio": 12,
        "all_confusion_matrices_valid": True,
        "accuracy_matches_confusion_matrix": True,
        "all_treatment_cells_have_12_repetitions": True,
        "dataset_modified": False,
        "previous_results_modified": False,
    }])

    print(f"Jumlah eksperimen: {len(df)}")
    print(f"Jumlah cluster    : {wide['partition_group'].nunique()}")
    print("\nJumlah pengamatan per kombinasi:")
    print(cell_n.unstack("normalisasi"))

    return df, wide, validation


# ============================================================
# 4. UJI GLOBAL: FRIEDMAN
# ============================================================

def friedman_statistic(matrix: np.ndarray) -> tuple[float, float]:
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

    correction = 1.0 - tie_sum / (n * (k**3 - k))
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
            "statistic": observed,
            "p_value": 1.0,
            "n_valid": n_permutations,
            "status": "all_within_cluster_values_tied",
        }

    ranks = rankdata(matrix, axis=1, method="average")
    simulated = np.empty(n_permutations, dtype=float)

    # Chunking menjaga penggunaan memori untuk 100.000+ permutasi.
    chunk_size = 5000
    written = 0

    while written < n_permutations:
        batch = min(chunk_size, n_permutations - written)
        random_order = np.argsort(
            rng.random((batch, n, k)),
            axis=2,
        )
        tiled = np.broadcast_to(ranks, (batch, n, k))
        permuted = np.take_along_axis(tiled, random_order, axis=2)
        rank_sums = permuted.sum(axis=1)

        q_raw = (
            12.0 / (n * k * (k + 1))
            * np.sum(rank_sums**2, axis=1)
            - 3.0 * n * (k + 1)
        )
        simulated[written:written + batch] = np.maximum(
            q_raw / tie_factor, 0.0
        )
        written += batch

    return {
        "statistic": observed,
        "p_value": monte_carlo_p(observed, simulated),
        "n_valid": int(np.isfinite(simulated).sum()),
        "status": "ok",
    }


# ============================================================
# 5. UJI GLOBAL RASIO: NULL-CENTERED BOOTSTRAP
# ============================================================

def one_way_f_statistic(
    values: np.ndarray,
    group_codes: np.ndarray,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float).reshape(-1)
    codes = np.asarray(group_codes, dtype=int)
    n = len(values)
    k = len(np.unique(codes))
    grand = values.mean()
    total_ss = np.sum((values - grand) ** 2)

    if total_ss <= 1e-14:
        return np.nan, np.nan

    between_ss = 0.0
    for group in range(k):
        subset = values[codes == group]
        if len(subset) == 0:
            return np.nan, np.nan
        between_ss += len(subset) * (subset.mean() - grand) ** 2

    within_ss = max(total_ss - between_ss, 0.0)
    if within_ss <= 1e-14:
        statistic = np.inf
    else:
        statistic = (
            (between_ss / (k - 1))
            / (within_ss / (n - k))
        )
    return float(statistic), float(between_ss / total_ss)


def pseudo_f_statistic(
    response: np.ndarray,
    group_codes: np.ndarray,
) -> tuple[float, float]:
    y = np.asarray(response, dtype=float)
    codes = np.asarray(group_codes, dtype=int)
    n, p = y.shape
    k = len(np.unique(codes))
    grand = y.mean(axis=0)
    total_ss = float(np.sum((y - grand) ** 2))

    if total_ss <= 1e-14:
        return np.nan, np.nan

    between_ss = 0.0
    for group in range(k):
        subset = y[codes == group]
        if len(subset) == 0:
            return np.nan, np.nan
        between_ss += len(subset) * float(
            np.sum((subset.mean(axis=0) - grand) ** 2)
        )

    within_ss = max(total_ss - between_ss, 0.0)
    df_between = (k - 1) * p
    df_within = (n - k) * p

    if within_ss <= 1e-14:
        statistic = np.inf
    else:
        statistic = (
            (between_ss / df_between)
            / (within_ss / df_within)
        )

    return float(statistic), float(between_ss / total_ss)


def null_centered_group_bootstrap_test(
    response: np.ndarray,
    labels: np.ndarray,
    statistic_kind: str,
    n_bootstraps: int,
    rng: np.random.Generator,
) -> dict:
    """
    Restricted bootstrap H0: centroid/mean semua kelompok sama.
    Residual cluster di-resample di dalam kelompok asal sehingga
    dispersi dan kovarians dalam kelompok tidak digabungkan.
    """
    y = np.asarray(response, dtype=float)
    scalar = y.ndim == 1
    if scalar:
        y = y[:, None]

    labels = np.asarray(labels, dtype=str)
    group_positions = [
        np.flatnonzero(labels == ratio)
        for ratio in RATIO_ORDER
    ]
    codes = np.array([RATIO_ORDER.index(v) for v in labels], dtype=int)

    if statistic_kind == "ratio":
        observed, effect = one_way_f_statistic(y[:, 0], codes)
    elif statistic_kind == "interaction":
        observed, effect = pseudo_f_statistic(y, codes)
    else:
        raise ValueError("statistic_kind harus 'ratio' atau 'interaction'.")

    if not np.isfinite(observed):
        return {
            "statistic": observed,
            "effect_size": effect,
            "p_value": np.nan,
            "n_valid": 0,
            "status": "observed_statistic_not_finite",
        }

    common = y.mean(axis=0)
    residuals = []
    for positions in group_positions:
        group_values = y[positions]
        residuals.append(group_values - group_values.mean(axis=0))

    simulated = np.full(n_bootstraps, np.nan, dtype=float)

    for b in range(n_bootstraps):
        null_y = np.empty_like(y)
        for group, positions in enumerate(group_positions):
            res = residuals[group]
            sample_index = rng.integers(0, len(res), size=len(res))
            null_y[positions] = common + res[sample_index]

        if statistic_kind == "ratio":
            simulated[b] = one_way_f_statistic(
                null_y[:, 0], codes
            )[0]
        else:
            simulated[b] = pseudo_f_statistic(null_y, codes)[0]

    finite = simulated[~np.isnan(simulated)]
    p_value = monte_carlo_p(observed, finite)

    return {
        "statistic": observed,
        "effect_size": effect,
        "p_value": p_value,
        "n_valid": int(len(finite)),
        "n_requested": int(n_bootstraps),
        "valid_fraction": float(len(finite) / n_bootstraps),
        "status": "ok" if len(finite) >= 0.80 * n_bootstraps else "unstable",
    }


# ============================================================
# 6. BOOTSTRAP HELPER: RESAMPLING DALAM STRATA
# ============================================================

def resample_1d_by_group(
    group_arrays: list[np.ndarray],
    n_bootstraps: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    samples = []
    means = []
    for values in group_arrays:
        values = np.asarray(values, dtype=float)
        n = len(values)
        indices = rng.integers(0, n, size=(n_bootstraps, n))
        sampled = values[indices]
        samples.append(sampled)
        means.append(sampled.mean(axis=1))
    return samples, means


def resample_2d_by_group(
    group_arrays: list[np.ndarray],
    n_bootstraps: int,
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    samples = []
    means = []
    for values in group_arrays:
        values = np.asarray(values, dtype=float)
        n = len(values)
        indices = rng.integers(0, n, size=(n_bootstraps, n))
        sampled = values[indices, :]
        samples.append(sampled)
        means.append(sampled.mean(axis=1))
    return samples, means


def max_standardized_deviation_critical(
    estimate: np.ndarray,
    bootstrap_estimates: np.ndarray,
    alpha: float = ALPHA,
) -> tuple[float, np.ndarray, float, int, str]:
    """
    Critical value interval simultan max-standardized-deviation.

    Perbedaan dari max-|t| versi 4:
    - Tidak membagi setiap replikasi dengan standard error bootstrap replikasi itu.
    - Skala standardisasi ditetapkan sekali per kontras menggunakan SD dari
      seluruh distribusi bootstrap unrestricted.
    - Dengan demikian, replikasi yang dahulu gagal hanya karena standard error
      replikasi bernilai nol tetap dapat digunakan selama estimasi bootstrap
      kontrasnya finite.

    Definisi:
        s_j = SD(theta*_bj)
        Z*_bj = (theta*_bj - theta_hat_j) / s_j
        M*_b = max_j |Z*_bj|
        CI_j = theta_hat_j +/- quantile_0.95(M*) * s_j

    Ini disebut max-standardized-deviation bootstrap simultaneous CI.
    Ini BUKAN studentized max-t CI. Jika seluruh distribusi bootstrap untuk
    salah satu kontras degeneratif (SD=0), CI simultan untuk keluarga penuh
    tidak dihitung dan status menyatakan alasan kegagalan.
    """
    estimate = np.asarray(estimate, dtype=float).reshape(-1)
    boot_est = np.asarray(bootstrap_estimates, dtype=float)

    if boot_est.ndim != 2:
        raise ValueError("bootstrap_estimates harus berupa matriks B x m.")
    if boot_est.shape[1] != estimate.size:
        raise ValueError("Jumlah kolom bootstrap tidak sama dengan jumlah estimasi.")
    if boot_est.shape[0] < 2:
        return np.nan, np.full(estimate.size, np.nan), 0.0, 0, "too_few_bootstrap_replicates"

    finite_rows = np.isfinite(boot_est).all(axis=1)
    valid_n = int(finite_rows.sum())
    valid_fraction = float(valid_n / len(boot_est))

    # Jangan membuang replikasi diam-diam. Jika ada estimasi nonfinite,
    # tandai keluarga CI tidak valid sehingga pengguna dapat menelusurinya.
    if valid_n != len(boot_est):
        return (
            np.nan,
            np.full(estimate.size, np.nan),
            valid_fraction,
            valid_n,
            "nonfinite_bootstrap_estimates_present",
        )

    scales = np.std(boot_est, axis=0, ddof=1)
    tolerance = 1e-14

    if not np.isfinite(scales).all():
        return (
            np.nan,
            scales,
            valid_fraction,
            valid_n,
            "nonfinite_bootstrap_scale",
        )

    if np.any(scales <= tolerance):
        return (
            np.nan,
            scales,
            valid_fraction,
            valid_n,
            "degenerate_bootstrap_scale_for_at_least_one_contrast",
        )

    standardized_deviations = (boot_est - estimate[None, :]) / scales[None, :]
    max_abs = np.max(np.abs(standardized_deviations), axis=1)

    if not np.isfinite(max_abs).all():
        return (
            np.nan,
            scales,
            valid_fraction,
            valid_n,
            "nonfinite_max_standardized_deviation",
        )

    critical = float(np.quantile(max_abs, 1 - alpha, method="linear"))
    return critical, scales, valid_fraction, valid_n, "ok"


def apply_holm(frame: pd.DataFrame, p_column: str = "p_bootstrap") -> pd.DataFrame:
    out = frame.copy()
    out["p_holm"] = np.nan
    out["p_bonferroni"] = np.nan
    valid = out[p_column].notna()

    if valid.any():
        p = out.loc[valid, p_column].to_numpy(dtype=float)
        out.loc[valid, "p_holm"] = multipletests(
            p, alpha=ALPHA, method="holm"
        )[1]
        out.loc[valid, "p_bonferroni"] = np.minimum(p * valid.sum(), 1.0)

    out["significant_raw"] = out[p_column].notna() & (out[p_column] < ALPHA)
    out["significant_holm"] = out["p_holm"].notna() & (out["p_holm"] < ALPHA)
    out["alpha"] = ALPHA
    return out


# ============================================================
# 7. POST-HOC NORMALISASI: PAIRED CLUSTER BOOTSTRAP
# ============================================================

def normalization_pairwise_posthoc(
    wide: pd.DataFrame,
    n_bootstraps: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired, ratio-stratified null bootstrap + family max-T CI.

    Main-effect estimand: equal-weighted mean paired difference across the
    three ratios. The null bootstrap shifts the three scaler marginal means
    to a common value while preserving ratio-specific contrast patterns and
    the three measurements within each cluster.
    """
    group_arrays = [
        wide.loc[wide["rasio"] == ratio, NORMALIZATION_ORDER].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]
    n_groups = len(group_arrays)
    pairs = [
        (NORMALIZATION_ORDER.index(a), NORMALIZATION_ORDER.index(b), f"{a} - {b}")
        for a, b in NORMALIZATION_PAIRS
    ]

    group_means = np.stack([x.mean(axis=0) for x in group_arrays], axis=0)
    marginal_means = group_means.mean(axis=0)
    common_mean = marginal_means.mean()
    shift = marginal_means - common_mean
    null_groups = [x - shift[None, :] for x in group_arrays]

    # Joint null bootstrap: preserve all three scaler values for each sampled cluster.
    null_samples, _ = resample_2d_by_group(null_groups, n_bootstraps, rng)
    null_t_columns = []
    observed_t = []
    observed_estimates = []
    observed_ses = []

    for ia, ib, _ in pairs:
        diff_groups = [x[:, ia] - x[:, ib] for x in group_arrays]
        estimate = float(np.mean([d.mean() for d in diff_groups]))
        variance_by_group = [np.var(d, ddof=1) for d in diff_groups]
        n_by_group = [len(d) for d in diff_groups]
        se = float(np.sqrt(sum(v / n for v, n in zip(variance_by_group, n_by_group)) / n_groups**2))
        t_obs = estimate / se if se > 1e-14 else (0.0 if abs(estimate) <= 1e-14 else np.inf)

        null_diff_means = []
        null_diff_vars = []
        for sample in null_samples:
            d_star = sample[:, :, ia] - sample[:, :, ib]
            null_diff_means.append(d_star.mean(axis=1))
            null_diff_vars.append(d_star.var(axis=1, ddof=1))
        null_means = np.stack(null_diff_means, axis=1)
        null_vars = np.stack(null_diff_vars, axis=1)
        null_estimate = null_means.mean(axis=1)
        n_vector = np.array(n_by_group, dtype=float)
        null_se = np.sqrt(np.sum(null_vars / n_vector[None, :], axis=1) / n_groups**2)
        t_star = studentized_values(null_estimate, null_se)

        null_t_columns.append(t_star)
        observed_t.append(t_obs)
        observed_estimates.append(estimate)
        observed_ses.append(se)

    null_t_matrix = np.column_stack(null_t_columns)
    p_global, global_valid_fraction, global_valid_n = max_t_bootstrap_p(
        np.asarray(observed_t), null_t_matrix
    )
    p_max_t_adjusted = max_t_adjusted_p_values(
        np.asarray(observed_t), null_t_matrix
    )

    pair_rows = []
    for index, (ia, ib, comparison) in enumerate(pairs):
        raw_p = two_sided_bootstrap_p(observed_t[index], null_t_matrix[:, index])
        pair_rows.append({
            "family": "normalisasi",
            "comparison": comparison,
            "estimate_difference_accuracy": observed_estimates[index],
            "observed_standard_error_stratified_paired": observed_ses[index],
            "observed_t": observed_t[index],
            "p_bootstrap": raw_p,
            "p_maxT_adjusted": float(p_max_t_adjusted[index]),
            "p_global_maxT": p_global,
            "global_maxT_observed": float(np.max(np.abs(observed_t))),
            "global_valid_bootstrap": global_valid_n,
            "global_valid_fraction": global_valid_fraction,
            "n_bootstrap": n_bootstraps,
            "resampling_unit": "paired partition cluster",
            "stratification": "ratio",
            "null_model": "equal marginal scaler means; retain ratio-specific patterns",
        })

    # Unrestricted bootstrap estimates for simultaneous max-standardized-deviation CI.
    raw_samples, _ = resample_2d_by_group(group_arrays, n_bootstraps, rng)
    boot_estimates = []
    for ia, ib, _ in pairs:
        means_by_group = []
        for sample in raw_samples:
            diff = sample[:, :, ia] - sample[:, :, ib]
            means_by_group.append(diff.mean(axis=1))
        means_matrix = np.stack(means_by_group, axis=1)
        boot_estimates.append(means_matrix.mean(axis=1))

    boot_est_matrix = np.column_stack(boot_estimates)
    critical, ci_scales, ci_valid_fraction, ci_valid_n, ci_status = (
        max_standardized_deviation_critical(
            np.asarray(observed_estimates), boot_est_matrix
        )
    )

    result = apply_holm(pd.DataFrame(pair_rows))
    result["max_standardized_deviation_critical"] = critical
    result["bootstrap_sd_for_simultaneous_ci"] = ci_scales
    result["simultaneous_ci_95_lower"] = [
        est - critical * scale if np.isfinite(critical) else np.nan
        for est, scale in zip(observed_estimates, ci_scales)
    ]
    result["simultaneous_ci_95_upper"] = [
        est + critical * scale if np.isfinite(critical) else np.nan
        for est, scale in zip(observed_estimates, ci_scales)
    ]
    result["simultaneous_ci_method"] = (
        "stratified paired-cluster bootstrap max-standardized-deviation; fixed bootstrap SD"
    )
    result["simultaneous_ci_valid_replicates"] = ci_valid_n
    result["simultaneous_ci_valid_fraction"] = ci_valid_fraction
    result["simultaneous_ci_status"] = ci_status

    diagnostic = pd.DataFrame([{
        "family": "normalisasi",
        "null_centering": "shift marginal scaler means to common mean",
        "n_ratio_strata": len(group_arrays),
        "clusters_per_ratio": [len(x) for x in group_arrays],
        "n_bootstrap": n_bootstraps,
        "global_maxT_p": p_global,
        "global_valid_bootstrap": global_valid_n,
        "ci_valid_bootstrap": ci_valid_n,
        "ci_valid_fraction": ci_valid_fraction,
        "ci_status": ci_status,
    }])
    return result, diagnostic


# ============================================================
# 8. POST-HOC RASIO: WELCH NULL BOOTSTRAP CLUSTER LEVEL
# ============================================================

def ratio_pairwise_posthoc(
    wide: pd.DataFrame,
    n_bootstraps: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Welch-studentized null bootstrap and simultaneous max-T intervals."""
    groups = [
        wide.loc[wide["rasio"] == ratio, "cluster_mean_accuracy"].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]
    raw_samples, raw_means = resample_1d_by_group(groups, n_bootstraps, rng)
    raw_vars = [sample.var(axis=1, ddof=1) for sample in raw_samples]

    # Joint H0 bootstrap: each ratio group is centered at its own mean.
    null_groups = [values - values.mean() for values in groups]
    null_samples, _ = resample_1d_by_group(null_groups, n_bootstraps, rng)
    null_means = [sample.mean(axis=1) for sample in null_samples]
    null_vars = [sample.var(axis=1, ddof=1) for sample in null_samples]

    observed_t = []
    observed_estimates = []
    observed_ses = []
    null_t_columns = []
    pair_rows = []

    for ratio_a, ratio_b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        a, b = groups[ia], groups[ib]
        estimate = float(a.mean() - b.mean())
        se = float(np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b)))
        t_obs = estimate / se if se > 1e-14 else (0.0 if abs(estimate) <= 1e-14 else np.inf)

        delta_null = null_means[ia] - null_means[ib]
        se_null = np.sqrt(null_vars[ia] / len(a) + null_vars[ib] / len(b))
        t_star = studentized_values(delta_null, se_null)
        null_t_columns.append(t_star)
        observed_t.append(t_obs)
        observed_estimates.append(estimate)
        observed_ses.append(se)

    null_t_matrix = np.column_stack(null_t_columns)
    p_global, global_valid_fraction, global_valid_n = max_t_bootstrap_p(
        np.asarray(observed_t), null_t_matrix
    )
    p_max_t_adjusted = max_t_adjusted_p_values(
        np.asarray(observed_t), null_t_matrix
    )

    for index, (ratio_a, ratio_b) in enumerate(RATIO_PAIRS):
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        pair_rows.append({
            "family": "rasio",
            "comparison": f"{ratio_a} - {ratio_b}",
            "estimate_difference_accuracy": observed_estimates[index],
            "observed_standard_error_welch": observed_ses[index],
            "observed_t_welch": observed_t[index],
            "p_bootstrap": two_sided_bootstrap_p(
                observed_t[index], null_t_matrix[:, index]
            ),
            "p_maxT_adjusted": float(p_max_t_adjusted[index]),
            "p_global_maxT": p_global,
            "global_maxT_observed": float(np.max(np.abs(observed_t))),
            "global_valid_bootstrap": global_valid_n,
            "global_valid_fraction": global_valid_fraction,
            "n_bootstrap": n_bootstraps,
            "resampling_unit": "independent partition cluster",
            "null_model": "each ratio group centered at its own mean",
        })

    boot_estimates = []
    for ratio_a, ratio_b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        boot_estimates.append(raw_means[ia] - raw_means[ib])

    boot_est_matrix = np.column_stack(boot_estimates)
    critical, ci_scales, ci_valid_fraction, ci_valid_n, ci_status = (
        max_standardized_deviation_critical(
            np.asarray(observed_estimates), boot_est_matrix
        )
    )

    result = apply_holm(pd.DataFrame(pair_rows))
    result["max_standardized_deviation_critical"] = critical
    result["bootstrap_sd_for_simultaneous_ci"] = ci_scales
    result["simultaneous_ci_95_lower"] = [
        est - critical * scale if np.isfinite(critical) else np.nan
        for est, scale in zip(observed_estimates, ci_scales)
    ]
    result["simultaneous_ci_95_upper"] = [
        est + critical * scale if np.isfinite(critical) else np.nan
        for est, scale in zip(observed_estimates, ci_scales)
    ]
    result["simultaneous_ci_method"] = (
        "stratified cluster bootstrap max-standardized-deviation; fixed bootstrap SD"
    )
    result["simultaneous_ci_valid_replicates"] = ci_valid_n
    result["simultaneous_ci_valid_fraction"] = ci_valid_fraction
    result["simultaneous_ci_status"] = ci_status

    diagnostic = pd.DataFrame([{
        "family": "rasio",
        "null_centering": "center each ratio group at its own mean",
        "clusters_per_ratio": [len(x) for x in groups],
        "n_bootstrap": n_bootstraps,
        "global_maxT_p": p_global,
        "global_valid_bootstrap": global_valid_n,
        "ci_valid_bootstrap": ci_valid_n,
        "ci_valid_fraction": ci_valid_fraction,
        "ci_status": ci_status,
    }])
    return result, diagnostic


# ============================================================
# 9. POST-HOC INTERAKSI: ENAM KONTRAS DIFFERENCE-IN-DIFFERENCES
# ============================================================

def interaction_pairwise_posthoc(
    wide: pd.DataFrame,
    n_bootstraps: int,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Six null-centered ratio-pair contrasts and family-wise max-T CIs."""
    response_columns = [
        "contrast_standard_minmax",
        "contrast_robust_minmax",
    ]
    groups = [
        wide.loc[wide["rasio"] == ratio, response_columns].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]

    raw_samples, raw_means = resample_2d_by_group(groups, n_bootstraps, rng)
    raw_vars = [sample.var(axis=1, ddof=1) for sample in raw_samples]

    null_groups = [values - values.mean(axis=0) for values in groups]
    null_samples, _ = resample_2d_by_group(null_groups, n_bootstraps, rng)
    null_means = [sample.mean(axis=1) for sample in null_samples]
    null_vars = [sample.var(axis=1, ddof=1) for sample in null_samples]

    observed_t = []
    observed_estimates = []
    observed_ses = []
    null_t_columns = []
    pair_rows = []
    identities = []

    for ratio_a, ratio_b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        a, b = groups[ia], groups[ib]
        for contrast_name, _, dim in INTERACTION_CONTRASTS:
            estimate = float(a[:, dim].mean() - b[:, dim].mean())
            se = float(np.sqrt(
                np.var(a[:, dim], ddof=1) / len(a)
                + np.var(b[:, dim], ddof=1) / len(b)
            ))
            t_obs = estimate / se if se > 1e-14 else (0.0 if abs(estimate) <= 1e-14 else np.inf)

            delta_null = null_means[ia][:, dim] - null_means[ib][:, dim]
            se_null = np.sqrt(
                null_vars[ia][:, dim] / len(a)
                + null_vars[ib][:, dim] / len(b)
            )
            t_star = studentized_values(delta_null, se_null)

            observed_t.append(t_obs)
            observed_estimates.append(estimate)
            observed_ses.append(se)
            null_t_columns.append(t_star)
            identities.append((ratio_a, ratio_b, contrast_name, dim))

    null_t_matrix = np.column_stack(null_t_columns)
    p_global, global_valid_fraction, global_valid_n = max_t_bootstrap_p(
        np.asarray(observed_t), null_t_matrix
    )
    p_max_t_adjusted = max_t_adjusted_p_values(
        np.asarray(observed_t), null_t_matrix
    )

    for index, (ratio_a, ratio_b, contrast_name, dim) in enumerate(identities):
        pair_rows.append({
            "family": "interaksi",
            "comparison": f"{ratio_a} - {ratio_b}",
            "normalization_contrast": contrast_name,
            "estimate_difference_in_difference": observed_estimates[index],
            "observed_standard_error_welch": observed_ses[index],
            "observed_t_welch": observed_t[index],
            "p_bootstrap": two_sided_bootstrap_p(
                observed_t[index], null_t_matrix[:, index]
            ),
            "p_maxT_adjusted": float(p_max_t_adjusted[index]),
            "p_global_maxT": p_global,
            "global_maxT_observed": float(np.max(np.abs(observed_t))),
            "global_valid_bootstrap": global_valid_n,
            "global_valid_fraction": global_valid_fraction,
            "n_bootstrap": n_bootstraps,
            "resampling_unit": "paired two-dimensional cluster contrast",
            "null_model": "each ratio contrast vector centered at its own mean",
        })

    boot_estimates = []
    for ratio_a, ratio_b, contrast_name, dim in identities:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        boot_estimates.append(raw_means[ia][:, dim] - raw_means[ib][:, dim])

    boot_est_matrix = np.column_stack(boot_estimates)
    critical, ci_scales, ci_valid_fraction, ci_valid_n, ci_status = (
        max_standardized_deviation_critical(
            np.asarray(observed_estimates), boot_est_matrix
        )
    )

    result = apply_holm(pd.DataFrame(pair_rows))
    result["max_standardized_deviation_critical"] = critical
    result["bootstrap_sd_for_simultaneous_ci"] = ci_scales
    result["simultaneous_ci_95_lower"] = [
        est - critical * scale if np.isfinite(critical) else np.nan
        for est, scale in zip(observed_estimates, ci_scales)
    ]
    result["simultaneous_ci_95_upper"] = [
        est + critical * scale if np.isfinite(critical) else np.nan
        for est, scale in zip(observed_estimates, ci_scales)
    ]
    result["simultaneous_ci_method"] = (
        "stratified multivariate cluster bootstrap max-standardized-deviation; fixed bootstrap SD"
    )
    result["simultaneous_ci_valid_replicates"] = ci_valid_n
    result["simultaneous_ci_valid_fraction"] = ci_valid_fraction
    result["simultaneous_ci_status"] = ci_status

    diagnostic = pd.DataFrame([{
        "family": "interaksi",
        "null_centering": "center two-dimensional contrast vector within each ratio",
        "clusters_per_ratio": [len(x) for x in groups],
        "n_bootstrap": n_bootstraps,
        "number_of_contrasts": len(identities),
        "global_maxT_p": p_global,
        "global_valid_bootstrap": global_valid_n,
        "ci_valid_bootstrap": ci_valid_n,
        "ci_valid_fraction": ci_valid_fraction,
        "ci_status": ci_status,
    }])
    return result, diagnostic


# ============================================================
# 10. DIAGNOSTIK DISPERSI DAN RINGKASAN EFEK
# ============================================================

def dispersion_diagnostic(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    contrast = wide[
        ["contrast_standard_minmax", "contrast_robust_minmax"]
    ].to_numpy(dtype=float)

    for ratio in RATIO_ORDER:
        values = wide.loc[
            wide["rasio"] == ratio,
            ["contrast_standard_minmax", "contrast_robust_minmax"],
        ].to_numpy(dtype=float)
        centroid = values.mean(axis=0)
        distances = np.sqrt(np.sum((values - centroid) ** 2, axis=1))
        rows.append({
            "rasio": ratio,
            "n_clusters": len(values),
            "mean_distance_to_centroid": float(distances.mean()),
            "sd_distance_to_centroid": float(distances.std(ddof=1)),
            "max_distance_to_centroid": float(distances.max()),
            "all_contrasts_zero": bool(np.allclose(values, 0.0)),
        })

    return pd.DataFrame(rows)


def global_holm_table(
    normalization_posthoc: pd.DataFrame,
    ratio_posthoc: pd.DataFrame,
    interaction_posthoc: pd.DataFrame,
) -> pd.DataFrame:
    """Omnibus max-T tests aligned with the post-hoc contrast families."""
    frames = [
        ("normalisasi", "Paired cluster bootstrap max-T", normalization_posthoc),
        ("rasio", "Welch cluster bootstrap max-T", ratio_posthoc),
        ("interaksi", "Multivariate cluster bootstrap max-T", interaction_posthoc),
    ]
    rows = []
    for effect, test_name, frame in frames:
        if frame.empty:
            p_global = np.nan
            statistic = np.nan
            status = "no_posthoc_results"
        else:
            p_global = float(frame["p_global_maxT"].iloc[0])
            statistic = float(frame["global_maxT_observed"].iloc[0])
            status = "ok" if np.isfinite(p_global) else "invalid_bootstrap"
        rows.append({
            "effect": effect,
            "global_test": test_name,
            "max_abs_t_statistic": statistic,
            "p_raw": p_global,
            "status": status,
        })

    result = pd.DataFrame(rows)
    valid = result["p_raw"].notna()
    result["p_holm_three_global_tests"] = np.nan
    if valid.any():
        result.loc[valid, "p_holm_three_global_tests"] = multipletests(
            result.loc[valid, "p_raw"].to_numpy(),
            alpha=ALPHA,
            method="holm",
        )[1]

    result["significant_raw"] = result["p_raw"].notna() & (result["p_raw"] < ALPHA)
    result["significant_holm"] = (
        result["p_holm_three_global_tests"].notna()
        & (result["p_holm_three_global_tests"] < ALPHA)
    )
    result["alpha"] = ALPHA
    result["global_test_and_posthoc_aligned"] = True
    return result


# ============================================================
# 11. INTERPRETATION FLAGS DAN OUTPUT
# ============================================================

def add_omnibus_gate(
    posthoc: pd.DataFrame,
    family: str,
    global_tests: pd.DataFrame,
) -> pd.DataFrame:
    out = posthoc.copy()
    row = global_tests.loc[global_tests["effect"] == family]

    p_global = (
        float(row.iloc[0]["p_holm_three_global_tests"])
        if not row.empty and pd.notna(row.iloc[0]["p_holm_three_global_tests"])
        else np.nan
    )

    gate = bool(np.isfinite(p_global) and p_global < ALPHA)
    out["global_holm_p_value"] = p_global
    out["omnibus_gate_passed"] = gate

    if gate:
        out["interpretation_status"] = "posthoc_after_significant_global_test"
    else:
        out["interpretation_status"] = (
            "exploratory_only_global_test_not_significant"
        )

    return out


def save_notes(
    run_dir: Path,
    n_permutations: int,
    n_bootstraps: int,
    seed: int,
    global_tests: pd.DataFrame,
) -> None:
    rows = []
    for _, row in global_tests.iterrows():
        rows.append(
            f"- {row['effect']}: p raw={row['p_raw']:.6g}, "
            f"p Holm={row['p_holm_three_global_tests']:.6g}"
        )

    note = f"""
CATATAN METODOLOGI VERSI 4.1

Data:
{INPUT_FILE}

Struktur:
- 108 pengukuran eksperimen.
- 36 cluster partisi.
- 12 cluster dalam setiap rasio.
- Tiga scaler diukur pada partisi yang sama.
- Unit bootstrap adalah cluster. Tiga nilai scaler tidak dipisah.

Pengujian global primer dan post-hoc yang selaras:
- Normalisasi: joint max-|t| null bootstrap untuk tiga paired marginal contrasts.
  Null bootstrap menyamakan rerata marginal scaler dan mempertahankan
  pola kontras spesifik rasio.
- Rasio: joint max-|t| Welch null bootstrap untuk tiga perbandingan rerata
  cluster antarrasio. Null bootstrap men-center setiap kelompok pada
  rerata kelompoknya.
- Interaksi: joint max-|t| null bootstrap untuk enam difference-in-differences
  pada dua kontras normalisasi. Null bootstrap men-center vektor kontras
  di dalam setiap rasio.

Pengujian post-hoc:
- Normalisasi: paired cluster differences, stratified by ratio.
- Rasio: Welch studentized null-centered bootstrap pada cluster means.
- Interaksi: enam pairwise differences-in-differences pada dua kontras
  normalisasi.
- P-value setiap keluarga dikoreksi menggunakan Holm.
- P-value single-step max-T juga disediakan untuk setiap perbandingan.
- Interval kepercayaan simultan 95% menggunakan bootstrap
  max-standardized-deviation (max-|Z|) dengan satu skala tetap per kontras,
  yaitu simpangan baku dari seluruh estimasi bootstrap unrestricted.
- Metode CI ini bukan studentized max-|t|. Replikasi dengan standard error
  per-bootstrap bernilai nol tetap dapat dipakai selama estimasi kontrasnya
  finite. Jika SD seluruh distribusi suatu kontras nol, CI keluarga dinyatakan
  tidak estimable dan tidak dipaksakan.
- Keluarga normalisasi memiliki 3 perbandingan.
- Keluarga rasio memiliki 3 perbandingan.
- Keluarga interaksi memiliki 6 perbandingan.

Parameter:
- Permutasi global: {n_permutations}
- Bootstrap global dan post-hoc: {n_bootstraps}
- Seed: {seed}
- Alpha: {ALPHA}

Hasil uji global:
{chr(10).join(rows)}

Penting:
1. Post-hoc tidak menjadi bukti konfirmatori apabila uji global faktor
   yang bersangkutan tidak signifikan setelah koreksi Holm.
2. P-value bootstrap adalah inferensi berbasis resampling cluster,
   bukan p-value parametrik ANOVA.
3. CI simultan max-standardized-deviation mengendalikan cakupan bersama
   dalam satu keluarga perbandingan, bukan lintas semua keluarga sekaligus.
4. Friedman dan null-centered F/pseudo-F versi 3 hanya disimpan sebagai
   analisis sensitivitas pada file terpisah.
5. Bootstrap antarrasio mengandalkan cluster yang independen di dalam
   setiap kelompok dan sampel cluster yang representatif.
6. Dispersi yang berbeda serta accuracy sempurna pada rasio 80:20 tetap
   membatasi interpretasi, khususnya untuk rasio dan interaksi.
7. Jika satu kelompok memiliki seluruh nilai yang identik, bootstrap
   tidak dapat menciptakan variasi yang tidak ada pada sampel asal.

File ini tidak mengubah dataset maupun hasil versi sebelumnya.
"""
    (run_dir / "methodology_v4_1.txt").write_text(
        note.strip() + "\n",
        encoding="utf-8",
    )


# ============================================================
# 12. PROGRAM UTAMA
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Analisis accuracy dan post-hoc bootstrap versi 4.1."
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=DEFAULT_BOOTSTRAPS,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )
    return parser.parse_args()


def main():
    args = parse_arguments()

    if args.permutations < 999:
        raise ValueError("--permutations minimal 999.")
    if args.bootstraps < 1000:
        raise ValueError("--bootstraps minimal 1000.")

    run_dir = make_run_directory()
    rng_global = np.random.default_rng(args.seed)
    rng_norm = np.random.default_rng(args.seed + 101)
    rng_ratio = np.random.default_rng(args.seed + 202)
    rng_interaction = np.random.default_rng(args.seed + 303)
    rng_sensitivity = np.random.default_rng(args.seed + 404)

    section("ANALISIS ACCURACY DAN POST-HOC BOOTSTRAP: VERSI 4.1")
    print("Input :", INPUT_FILE)
    print("Output:", run_dir)
    print("Permutasi sensitivitas:", args.permutations)
    print("Bootstrap:", args.bootstraps)
    print("Seed:", args.seed)

    df, wide, validation = load_and_prepare()
    save_csv(validation, run_dir, "data_design_validation.csv")
    save_csv(wide, run_dir, "accuracy_cluster_level_data.csv")

    # Three post-hoc families create omnibus max-T tests and aligned pairwise tests.
    section("2. POST-HOC NORMALISASI: PAIRED NULL BOOTSTRAP")
    norm_posthoc, norm_diag = normalization_pairwise_posthoc(
        wide, args.bootstraps, rng_norm
    )
    print(norm_posthoc.to_string(index=False))

    section("3. POST-HOC RASIO: WELCH NULL BOOTSTRAP")
    ratio_posthoc, ratio_diag = ratio_pairwise_posthoc(
        wide, args.bootstraps, rng_ratio
    )
    print(ratio_posthoc.to_string(index=False))

    section("4. POST-HOC INTERAKSI: SIX DIFFERENCE-IN-DIFFERENCES")
    interaction_posthoc, interaction_diag = interaction_pairwise_posthoc(
        wide, args.bootstraps, rng_interaction
    )
    print(interaction_posthoc.to_string(index=False))

    # Omnibus max-T is computed from the same joint null distributions
    # and same families as the post-hoc contrasts.
    global_tests = global_holm_table(
        norm_posthoc, ratio_posthoc, interaction_posthoc
    )
    save_csv(global_tests, run_dir, "accuracy_global_tests.csv")

    norm_posthoc = add_omnibus_gate(norm_posthoc, "normalisasi", global_tests)
    ratio_posthoc = add_omnibus_gate(ratio_posthoc, "rasio", global_tests)
    interaction_posthoc = add_omnibus_gate(
        interaction_posthoc, "interaksi", global_tests
    )

    save_csv(norm_posthoc, run_dir, "posthoc_normalization_bootstrap.csv")
    save_csv(norm_diag, run_dir, "posthoc_normalization_diagnostics.csv")
    save_csv(ratio_posthoc, run_dir, "posthoc_ratio_bootstrap.csv")
    save_csv(ratio_diag, run_dir, "posthoc_ratio_diagnostics.csv")
    save_csv(interaction_posthoc, run_dir, "posthoc_interaction_bootstrap.csv")
    save_csv(interaction_diag, run_dir, "posthoc_interaction_diagnostics.csv")

    dispersion = dispersion_diagnostic(wide)
    save_csv(
        dispersion,
        run_dir,
        "accuracy_interaction_dispersion_diagnostic.csv",
    )

    all_posthoc = pd.concat(
        [norm_posthoc, ratio_posthoc, interaction_posthoc],
        ignore_index=True,
        sort=False,
    )
    save_csv(all_posthoc, run_dir, "all_posthoc_bootstrap_results.csv")

    all_diagnostics = pd.concat(
        [norm_diag, ratio_diag, interaction_diag],
        ignore_index=True,
        sort=False,
    )
    save_csv(
        all_diagnostics,
        run_dir,
        "all_posthoc_bootstrap_diagnostics.csv",
    )

    # Version 3-style omnibus tests are retained as sensitivity analyses.
    section("5. UJI SENSITIVITAS TERHADAP VERSI 3")
    scaler_matrix = wide[NORMALIZATION_ORDER].to_numpy(dtype=float)
    friedman_sens = friedman_permutation_test(
        scaler_matrix, args.permutations, rng_sensitivity
    )
    ratio_sens = null_centered_group_bootstrap_test(
        wide["cluster_mean_accuracy"].to_numpy(dtype=float),
        wide["rasio"].to_numpy(dtype=str),
        "ratio",
        args.bootstraps,
        rng_sensitivity,
    )
    interaction_matrix = wide[
        ["contrast_standard_minmax", "contrast_robust_minmax"]
    ].to_numpy(dtype=float)
    interaction_sens = null_centered_group_bootstrap_test(
        interaction_matrix,
        wide["rasio"].to_numpy(dtype=str),
        "interaction",
        args.bootstraps,
        rng_sensitivity,
    )

    sensitivity = pd.DataFrame([
        {
            "effect": "normalisasi",
            "test": "Friedman permutation (v3 sensitivity)",
            "statistic": friedman_sens["statistic"],
            "p_value": friedman_sens["p_value"],
            "status": friedman_sens["status"],
        },
        {
            "effect": "rasio",
            "test": "Null-centered F bootstrap (v3 sensitivity)",
            "statistic": ratio_sens["statistic"],
            "p_value": ratio_sens["p_value"],
            "status": ratio_sens["status"],
        },
        {
            "effect": "interaksi",
            "test": "Null-centered pseudo-F bootstrap (v3 sensitivity)",
            "statistic": interaction_sens["statistic"],
            "p_value": interaction_sens["p_value"],
            "status": interaction_sens["status"],
        },
    ])
    save_csv(sensitivity, run_dir, "accuracy_v3_method_sensitivity.csv")

    save_notes(
        run_dir,
        args.permutations,
        args.bootstraps,
        args.seed,
        global_tests,
    )

    metadata = {
        "script": "06_inferential_analysis_v4_1.py",
        "input_file": str(INPUT_FILE),
        "output_directory": str(run_dir),
        "n_permutations_sensitivity": args.permutations,
        "n_bootstraps": args.bootstraps,
        "seed": args.seed,
        "n_experiments": int(len(df)),
        "n_clusters": int(wide["partition_group"].nunique()),
        "n_cluster_per_ratio": 12,
        "normalization_posthoc_family_size": 3,
        "ratio_posthoc_family_size": 3,
        "interaction_posthoc_family_size": 6,
        "p_value_method": "null-centered cluster bootstrap max-T",
        "multiplicity_adjustment": "Holm within each post-hoc family",
        "simultaneous_ci": "stratified cluster bootstrap max-standardized-deviation with fixed bootstrap SD",
        "omnibus_posthoc_alignment": True,
        "dataset_modified": False,
        "previous_results_modified": False,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    section("ANALISIS VERSI 4.1 SELESAI")
    print("Folder hasil:", run_dir)
    print("\nHasil global max-T:")
    print(global_tests.to_string(index=False))
    print("\nFile utama:")
    for filename in [
        "accuracy_global_tests.csv",
        "posthoc_normalization_bootstrap.csv",
        "posthoc_ratio_bootstrap.csv",
        "posthoc_interaction_bootstrap.csv",
        "all_posthoc_bootstrap_results.csv",
        "accuracy_v3_method_sensitivity.csv",
        "accuracy_interaction_dispersion_diagnostic.csv",
        "methodology_v4_1.txt",
    ]:
        print(" -", filename)

    print(
        "\nInterpretasi: gunakan p_holm dan simultaneous_ci_95. "
        "Post-hoc hanya konfirmatori jika p_holm_three_global_tests "
        "untuk faktor terkait < 0,05. Jika tidak, hasil post-hoc "
        "berstatus eksploratif."
    )


if __name__ == "__main__":
    warnings.filterwarnings("default", category=RuntimeWarning)
    main()
