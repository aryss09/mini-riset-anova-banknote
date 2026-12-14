#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_inferential_analysis_v4_2.py

Analisis accuracy primer dan post-hoc berbasis cluster untuk desain 3 x 3.

DESAIN
- 108 eksperimen.
- 36 cluster partisi.
- 12 cluster pada setiap rasio.
- Tiga metode normalisasi diukur berpasangan pada partisi yang sama.
- Normalisasi: repeated measure / within-cluster.
- Rasio: between-cluster.

TUJUAN PERBAIKAN v4.2
Pada v4.1, p-value max-T dan simultaneous CI memakai skala standardisasi
yang berbeda. Hal tersebut dapat menghasilkan p-value tidak signifikan
ketika interval simultan justru tidak mencakup nol.

v4.2 menggunakan satu distribusi bootstrap max-|Z| untuk:
1. P-value bootstrap individual.
2. P-value single-step max-T yang disesuaikan.
3. P-value global setiap keluarga.
4. Critical value interval simultan.
5. Interval kepercayaan simultan.

Definisi:
- Untuk setiap kontras j, sd_boot[j] = SD(bootstrap_estimate[j]).
- Z*_bj = (bootstrap_estimate_bj - estimate_j) / sd_boot[j].
- M*_b = max_j |Z*_bj|.
- Z_obs_j = estimate_j / sd_boot[j].
- p_raw_j = P(|Z*_j| >= |Z_obs_j|).
- p_maxT_j = P(M* >= |Z_obs_j|).
- p_global = P(M* >= max_j |Z_obs_j|).
- CI simultan: estimate_j +/- q_(1-alpha)(M*) * sd_boot[j].

Dengan demikian, p_maxT dan CI simultan memakai distribusi M* yang sama.
Program juga memeriksa konsistensi keputusan CI dan p_maxT pada alpha.

FAMILI POST-HOC
A. Normalisasi: 3 perbandingan berpasangan, dihitung dalam cluster,
   dengan bobot sama pada tiga rasio.
B. Rasio: 3 perbandingan rerata accuracy pada tingkat cluster.
C. Interaksi: 6 difference-in-differences dari dua kontras normalisasi
   untuk tiga pasangan rasio.

RESAMPLING
- Selalu mengambil cluster secara utuh.
- Normalisasi: resampling cluster secara terstrata berdasarkan rasio.
- Rasio: resampling cluster independen di dalam setiap kelompok rasio.
- Interaksi: resampling vektor kontras dua dimensi secara utuh dalam
  setiap kelompok rasio.
- Tidak ada baris pengukuran scaler yang di-resample secara terpisah.

KOREKSI
- Holm untuk p-value individual pada setiap keluarga.
- Single-step max-T untuk p-value yang mengendalikan family-wise error.
- Holm juga diterapkan pada tiga p-value global keluarga.

BATASAN
- Bootstrap cluster memerlukan cluster independen dan representatif
  di dalam setiap rasio.
- Hanya ada 12 cluster per rasio.
- Dispersi sangat berbeda antar rasio dan accuracy 80:20 mengalami
  ceiling effect. Inferensi rasio dan interaksi harus ditafsirkan hati-hati.
- Post-hoc tetap eksploratif jika uji global keluarga tidak signifikan.
- Program hanya membaca experiment_results.csv dan menulis ke folder baru.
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
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "experiment" / "experiment_results.csv"
OUTPUT_ROOT = BASE_DIR / "results" / "inferential_analysis_v4_2"

NORMALIZATION_ORDER = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
]
RATIO_ORDER = ["60:40", "70:30", "80:20"]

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

ALPHA = 0.05
DEFAULT_PERMUTATIONS = 100_000
DEFAULT_BOOTSTRAPS = 20_000
DEFAULT_SEED = 20261211


# ============================================================
# 2. UTILITAS
# ============================================================

def section(title: str) -> None:
    print("\n" + "=" * 86)
    print(title)
    print("=" * 86)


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
        raise ValueError("Confusion matrix tidak boleh memuat angka negatif.")
    return matrix


def pvalue_plus_one(exceedances: int, n: int) -> float:
    """Monte Carlo/bootstrap p-value dengan koreksi plus-one."""
    return float((1 + int(exceedances)) / (n + 1))


def empirical_upper_critical(values: np.ndarray, alpha: float) -> float:
    """
    Order-statistic critical value. Dipakai bersama p-value plus-one.
    Tidak memakai interpolasi, agar keputusan sedekat mungkin konsisten
    dengan hitungan tail empiris.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    values = np.sort(values)
    # 1-based rank ceil((1-alpha)*(B+1)); clamp to [1, B].
    rank = int(np.ceil((1.0 - alpha) * (values.size + 1)))
    rank = min(max(rank, 1), values.size)
    return float(values[rank - 1])


def make_run_directory() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def apply_holm(frame: pd.DataFrame, p_col: str = "p_bootstrap") -> pd.DataFrame:
    out = frame.copy()
    out["p_holm"] = np.nan
    out["p_bonferroni"] = np.nan
    valid = out[p_col].notna() & np.isfinite(out[p_col])

    if valid.any():
        p = out.loc[valid, p_col].to_numpy(dtype=float)
        out.loc[valid, "p_holm"] = multipletests(
            p, alpha=ALPHA, method="holm"
        )[1]
        out.loc[valid, "p_bonferroni"] = multipletests(
            p, alpha=ALPHA, method="bonferroni"
        )[1]

    out["significant_raw"] = (
        out[p_col].notna() & (out[p_col] < ALPHA)
    )
    out["significant_holm"] = (
        out["p_holm"].notna() & (out["p_holm"] < ALPHA)
    )
    out["alpha"] = ALPHA
    return out


# ============================================================
# 3. VALIDASI DATA
# ============================================================

def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    section("1. MEMUAT DAN MEMVALIDASI DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan: {INPUT_FILE}\n"
            "Pastikan skrip disimpan di folder scripts/."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "partition_id", "normalisasi", "rasio",
        "n_test", "accuracy", "confusion_matrix",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    df["n_test"] = pd.to_numeric(df["n_test"], errors="coerce")
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")

    if df[required].isna().any().any():
        raise ValueError("Terdapat nilai kosong atau invalid pada kolom wajib.")
    if not df["accuracy"].between(0, 1).all():
        raise ValueError("Accuracy harus berada pada rentang [0,1].")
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
        raise ValueError("Ditemukan duplikasi cluster x normalisasi.")

    matrices = df["confusion_matrix"].apply(parse_confusion_matrix)
    df["correct_from_cm"] = matrices.apply(
        lambda m: int(m[0, 0] + m[1, 1])
    )
    df["cm_total"] = matrices.apply(lambda m: int(m.sum()))

    if not (df["cm_total"] == df["n_test"]).all():
        raise ValueError("Total confusion matrix tidak sama dengan n_test.")

    recalculated = df["correct_from_cm"] / df["n_test"]
    if not np.allclose(
        recalculated.to_numpy(dtype=float),
        df["accuracy"].to_numpy(dtype=float),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Accuracy tidak konsisten dengan confusion matrix.")

    cluster_sizes = df.groupby("partition_group").size()
    scaler_counts = df.groupby("partition_group")["normalisasi"].nunique()
    ratio_counts = df.groupby("partition_group")["rasio"].nunique()
    ntest_counts = df.groupby("partition_group")["n_test"].nunique()

    if not (cluster_sizes == 3).all():
        raise ValueError("Setiap cluster harus memiliki tiga observasi.")
    if not (scaler_counts == 3).all():
        raise ValueError("Setiap cluster harus memuat ketiga metode normalisasi.")
    if not (ratio_counts == 1).all():
        raise ValueError("Satu cluster tidak boleh memiliki beberapa rasio.")
    if not (ntest_counts == 1).all():
        raise ValueError("n_test harus sama untuk ketiga scaler dalam cluster.")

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
            raise ValueError(f"Kolom scaler tidak ditemukan: {scaler}")

    wide["cluster_mean_accuracy"] = wide[NORMALIZATION_ORDER].mean(axis=1)
    wide["contrast_standard_minmax"] = (
        wide["StandardScaler"] - wide["MinMaxScaler"]
    )
    wide["contrast_robust_minmax"] = (
        wide["RobustScaler"] - wide["MinMaxScaler"]
    )

    wide["ratio_order"] = wide["rasio"].map(
        {ratio: i for i, ratio in enumerate(RATIO_ORDER)}
    )
    wide = wide.sort_values(
        ["ratio_order", "partition_group"]
    ).drop(columns="ratio_order").reset_index(drop=True)

    cell_counts = df.groupby(["rasio", "normalisasi"]).size()
    if len(df) != 108:
        raise ValueError(f"Diharapkan 108 baris, ditemukan {len(df)}.")
    if wide["partition_group"].nunique() != 36:
        raise ValueError("Diharapkan 36 cluster.")
    if not (cell_counts == 12).all():
        raise ValueError("Setiap sel perlakuan harus memiliki 12 replikasi.")

    validation = pd.DataFrame([{
        "n_experiment_rows": len(df),
        "n_clusters": wide["partition_group"].nunique(),
        "clusters_per_ratio": 12,
        "rows_per_cluster": 3,
        "n_normalizations": df["normalisasi"].nunique(),
        "n_ratios": df["rasio"].nunique(),
        "confusion_matrix_valid": True,
        "accuracy_matches_confusion_matrix": True,
        "all_cells_have_12_repetitions": True,
        "dataset_modified": False,
        "previous_outputs_modified": False,
    }])

    print(f"Jumlah eksperimen: {len(df)}")
    print(f"Jumlah cluster    : {wide['partition_group'].nunique()}")
    print("\nJumlah pengamatan per kombinasi:")
    print(cell_counts.unstack("normalisasi"))

    return df, wide, validation


# ============================================================
# 4. DISTRIBUSI BOOTSTRAP BERSAMA PER KELUARGA KONTRAS
# ============================================================

def bootstrap_normalization_family(
    wide: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Return:
      estimates: (m,)
      bootstrap_estimates: (B,m)

    Resampling: cluster berpasangan dalam tiap rasio.
    Rerata marginal memberi bobot sama untuk masing-masing rasio.
    """
    pair_names = [
        f"{a} - {b}" for a, b in NORMALIZATION_PAIRS
    ]
    observed = []
    boot_ratio_means = []

    for ratio in RATIO_ORDER:
        subset = wide.loc[wide["rasio"] == ratio]
        matrix = subset[NORMALIZATION_ORDER].to_numpy(dtype=float)
        n = len(matrix)

        pair_diff = np.column_stack([
            matrix[:, NORMALIZATION_ORDER.index(a)]
            - matrix[:, NORMALIZATION_ORDER.index(b)]
            for a, b in NORMALIZATION_PAIRS
        ])
        observed.append(pair_diff.mean(axis=0))

        sampled_idx = rng.integers(0, n, size=(n_boot, n))
        # (B,n,3), paired rows remain intact.
        sampled = matrix[sampled_idx, :]
        sampled_diff = np.stack(
            [
                sampled[:, :, NORMALIZATION_ORDER.index(a)]
                - sampled[:, :, NORMALIZATION_ORDER.index(b)]
                for a, b in NORMALIZATION_PAIRS
            ],
            axis=2,
        )
        boot_ratio_means.append(sampled_diff.mean(axis=1))

    estimates = np.mean(np.stack(observed, axis=0), axis=0)
    bootstrap_estimates = np.mean(
        np.stack(boot_ratio_means, axis=0),
        axis=0,
    )

    return estimates, bootstrap_estimates, pair_names


def bootstrap_ratio_family(
    wide: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Resampling independen cluster di dalam setiap rasio.
    Kontras adalah perbedaan cluster mean accuracy.
    """
    group_arrays = [
        wide.loc[
            wide["rasio"] == ratio,
            "cluster_mean_accuracy",
        ].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]

    boot_means = []
    for values in group_arrays:
        n = len(values)
        indices = rng.integers(0, n, size=(n_boot, n))
        boot_means.append(values[indices].mean(axis=1))

    pair_names = [f"{a} - {b}" for a, b in RATIO_PAIRS]
    estimates = []
    boot_contrasts = []

    for a, b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(a), RATIO_ORDER.index(b)
        estimates.append(group_arrays[ia].mean() - group_arrays[ib].mean())
        boot_contrasts.append(boot_means[ia] - boot_means[ib])

    return (
        np.asarray(estimates, dtype=float),
        np.column_stack(boot_contrasts),
        pair_names,
    )


def bootstrap_interaction_family(
    wide: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Resampling vektor kontras 2D sebagai satu unit cluster dalam setiap rasio.
    Keluaran enam difference-in-differences:
      3 pasang rasio x 2 kontras normalisasi.
    """
    columns = [
        "contrast_standard_minmax",
        "contrast_robust_minmax",
    ]

    group_arrays = [
        wide.loc[wide["rasio"] == ratio, columns].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]

    boot_means = []
    for values in group_arrays:
        n = len(values)
        indices = rng.integers(0, n, size=(n_boot, n))
        sampled = values[indices, :]  # paired 2D contrast vectors remain intact
        boot_means.append(sampled.mean(axis=1))

    estimates = []
    boot_columns = []
    names = []

    for ratio_a, ratio_b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        observed_diff = group_arrays[ia].mean(axis=0) - group_arrays[ib].mean(axis=0)
        bootstrap_diff = boot_means[ia] - boot_means[ib]

        for contrast_index, (contrast_name, _, dimension) in enumerate(
            INTERACTION_CONTRASTS
        ):
            estimates.append(observed_diff[dimension])
            boot_columns.append(bootstrap_diff[:, dimension])
            names.append(
                f"{ratio_a} - {ratio_b}: {contrast_name}"
            )

    return (
        np.asarray(estimates, dtype=float),
        np.column_stack(boot_columns),
        names,
    )


# ============================================================
# 5. MAX-|Z|: P-VALUE DAN CI DARI DISTRIBUSI YANG SAMA
# ============================================================

def maxz_inference(
    family: str,
    estimates: np.ndarray,
    bootstrap_estimates: np.ndarray,
    comparison_names: list[str],
    alpha: float = ALPHA,
) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    """
    Seluruh inferensi memakai bootstrap standardized deviations yang sama.

    sd_j = SD(boot_estimates[:,j])
    Z*_bj = (boot_estimate_bj - estimate_j) / sd_j
    M*_b = max_j |Z*_bj|

    P-value raw, adjusted max-T, p global, dan CI simultan berasal
    dari distribusi Z* / M* yang sama.
    """
    estimates = np.asarray(estimates, dtype=float)
    bootstrap_estimates = np.asarray(bootstrap_estimates, dtype=float)

    if bootstrap_estimates.ndim != 2:
        raise ValueError("bootstrap_estimates harus berupa matriks 2D.")
    if bootstrap_estimates.shape[1] != len(estimates):
        raise ValueError("Dimensi bootstrap tidak cocok dengan jumlah kontras.")
    if len(comparison_names) != len(estimates):
        raise ValueError("Nama perbandingan tidak cocok dengan jumlah kontras.")

    finite_rows = np.isfinite(bootstrap_estimates).all(axis=1)
    boot = bootstrap_estimates[finite_rows]

    n_requested = len(bootstrap_estimates)
    n_valid = len(boot)
    valid_fraction = n_valid / n_requested if n_requested else 0.0

    if n_valid < max(1000, int(0.80 * n_requested)):
        raise RuntimeError(
            f"Keluarga {family}: hanya {n_valid}/{n_requested} bootstrap "
            "yang valid. Inferensi max-Z dihentikan."
        )

    boot_sd = np.std(boot, axis=0, ddof=1)
    degenerate = (~np.isfinite(boot_sd)) | (boot_sd <= 1e-15)

    if degenerate.any():
        degenerate_names = [
            comparison_names[i] for i in np.flatnonzero(degenerate)
        ]
        raise RuntimeError(
            f"Keluarga {family}: bootstrap SD nol/tidak valid untuk "
            f"{degenerate_names}. Tidak boleh memaksakan p-value atau CI."
        )

    # Single common standardization for observed and bootstrap statistics.
    z_observed = estimates / boot_sd
    z_star = (boot - estimates[None, :]) / boot_sd[None, :]
    max_z_star = np.max(np.abs(z_star), axis=1)

    critical = empirical_upper_critical(max_z_star, alpha)

    rows = []
    for j, name in enumerate(comparison_names):
        observed_abs = abs(z_observed[j])

        raw_exceed = int(np.sum(np.abs(z_star[:, j]) >= observed_abs - 1e-14))
        max_exceed = int(np.sum(max_z_star >= observed_abs - 1e-14))

        p_raw = (1 + raw_exceed) / (n_valid + 1)
        p_max = (1 + max_exceed) / (n_valid + 1)

        lower = estimates[j] - critical * boot_sd[j]
        upper = estimates[j] + critical * boot_sd[j]
        excludes_zero = bool(lower > 0 or upper < 0)
        maxT_significant = bool(p_max < alpha)
        decision_consistent = (excludes_zero == maxT_significant)

        rows.append({
            "family": family,
            "comparison": name,
            "estimate": float(estimates[j]),
            "bootstrap_sd_fixed": float(boot_sd[j]),
            "observed_standardized_statistic": float(z_observed[j]),
            "p_bootstrap": float(p_raw),
            "p_maxT_adjusted": float(p_max),
            "maxZ_critical_95": float(critical),
            "simultaneous_ci_95_lower": float(lower),
            "simultaneous_ci_95_upper": float(upper),
            "ci_excludes_zero": excludes_zero,
            "p_maxT_significant": maxT_significant,
            "ci_pvalue_decision_consistent": decision_consistent,
            "bootstrap_valid": n_valid,
            "bootstrap_requested": n_requested,
            "bootstrap_valid_fraction": valid_fraction,
            "simultaneous_ci_method": (
                "stratified cluster bootstrap max-standardized-deviation "
                "with fixed bootstrap SD"
            ),
        })

    result = pd.DataFrame(rows)
    result = apply_holm(result, "p_bootstrap")

    # Family/global test is the maximum observed standardized statistic.
    observed_global = float(np.max(np.abs(z_observed)))
    global_exceed = int(
        np.sum(max_z_star >= observed_global - 1e-14)
    )
    p_global = (1 + global_exceed) / (n_valid + 1)

    global_record = {
        "family": family,
        "global_test": "bootstrap max-standardized-deviation",
        "max_abs_observed_statistic": observed_global,
        "maxZ_critical_95": float(critical),
        "p_global_maxT": float(p_global),
        "n_bootstrap_requested": n_requested,
        "n_bootstrap_valid": n_valid,
        "bootstrap_valid_fraction": valid_fraction,
        "all_comparisons_ci_pvalue_consistent": bool(
            result["ci_pvalue_decision_consistent"].all()
        ),
        "all_comparisons_have_finite_ci": bool(
            np.isfinite(result["simultaneous_ci_95_lower"]).all()
            and np.isfinite(result["simultaneous_ci_95_upper"]).all()
        ),
        "status": "ok",
    }

    # Distribution diagnostic table.
    distribution = pd.DataFrame({
        "max_abs_standardized_deviation": max_z_star,
    })

    return result, global_record, distribution


# ============================================================
# 6. FRIEDMAN PERMUTATION SEBAGAI SENSITIVITAS
# ============================================================

def friedman_q(matrix: np.ndarray) -> tuple[float, float]:
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    ranks = rankdata(matrix, axis=1, method="average")
    rank_sums = ranks.sum(axis=0)

    q_raw = (
        12.0 / (n * k * (k + 1))
        * np.sum(rank_sums ** 2)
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


def friedman_permutation_sensitivity(
    matrix: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    q_observed, correction = friedman_q(matrix)
    if correction <= 1e-14:
        return {
            "friedman_q": q_observed,
            "p_permutation": 1.0,
            "n_permutations": n_permutations,
            "status": "all_within_cluster_values_tied",
        }

    ranks = rankdata(matrix, axis=1, method="average")
    n, k = ranks.shape
    exceed = 0
    chunk = 5000

    for start in range(0, n_permutations, chunk):
        batch = min(chunk, n_permutations - start)
        order = np.argsort(rng.random((batch, n, k)), axis=2)
        expanded = np.broadcast_to(ranks, (batch, n, k))
        permuted = np.take_along_axis(expanded, order, axis=2)
        sums = permuted.sum(axis=1)

        q_raw = (
            12.0 / (n * k * (k + 1))
            * np.sum(sums**2, axis=1)
            - 3.0 * n * (k + 1)
        )
        q_sim = np.maximum(q_raw / correction, 0.0)
        exceed += int(np.sum(q_sim >= q_observed - 1e-14))

    return {
        "friedman_q": q_observed,
        "p_permutation": (1 + exceed) / (n_permutations + 1),
        "n_permutations": n_permutations,
        "status": "sensitivity_only",
    }


# ============================================================
# 7. DISPERSI, DESKRIPTIF, DAN GATEKEEPING
# ============================================================

def dispersion_diagnostic(wide: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "contrast_standard_minmax",
        "contrast_robust_minmax",
    ]
    rows = []

    for ratio in RATIO_ORDER:
        values = wide.loc[wide["rasio"] == ratio, columns].to_numpy(dtype=float)
        centroid = values.mean(axis=0)
        distances = np.sqrt(np.sum((values - centroid) ** 2, axis=1))

        rows.append({
            "rasio": ratio,
            "n_clusters": len(values),
            "mean_distance_to_centroid": float(distances.mean()),
            "sd_distance_to_centroid": float(distances.std(ddof=1)),
            "max_distance_to_centroid": float(distances.max()),
            "all_contrasts_zero": bool(np.allclose(values, 0.0)),
            "contrast_variance_standard_minmax": float(
                values[:, 0].var(ddof=1)
            ),
            "contrast_variance_robust_minmax": float(
                values[:, 1].var(ddof=1)
            ),
        })

    return pd.DataFrame(rows)


def summarize_cells(wide: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ratio in RATIO_ORDER:
        for scaler in NORMALIZATION_ORDER:
            values = wide.loc[wide["rasio"] == ratio, scaler].to_numpy(float)
            rows.append({
                "rasio": ratio,
                "normalisasi": scaler,
                "n_clusters": len(values),
                "mean_accuracy": float(values.mean()),
                "sd_accuracy": float(values.std(ddof=1)),
                "median_accuracy": float(np.median(values)),
                "min_accuracy": float(values.min()),
                "max_accuracy": float(values.max()),
                "n_perfect_accuracy": int(np.sum(values == 1.0)),
            })
    return pd.DataFrame(rows)


def global_tests_table(
    global_records: list[dict],
) -> pd.DataFrame:
    frame = pd.DataFrame(global_records)
    frame["p_holm_three_global_families"] = multipletests(
        frame["p_global_maxT"].to_numpy(dtype=float),
        alpha=ALPHA,
        method="holm",
    )[1]
    frame["significant_raw"] = frame["p_global_maxT"] < ALPHA
    frame["significant_holm"] = (
        frame["p_holm_three_global_families"] < ALPHA
    )
    frame["alpha"] = ALPHA
    return frame


def add_omnibus_gate(
    posthoc: pd.DataFrame,
    global_table: pd.DataFrame,
    family: str,
) -> pd.DataFrame:
    out = posthoc.copy()
    row = global_table.loc[global_table["family"] == family]
    p_global_holm = float(
        row.iloc[0]["p_holm_three_global_families"]
    )
    gate = bool(p_global_holm < ALPHA)

    out["global_p_holm_three_families"] = p_global_holm
    out["omnibus_gate_passed"] = gate
    out["interpretation_status"] = (
        "posthoc_confirmatory_gate_passed"
        if gate
        else "exploratory_only_global_test_not_significant"
    )
    return out


# ============================================================
# 8. KONSISTENSI DAN METADATA
# ============================================================

def consistency_audit(all_posthoc: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for family, subset in all_posthoc.groupby("family"):
        consistency = subset["ci_pvalue_decision_consistent"].fillna(False)
        rows.append({
            "family": family,
            "n_comparisons": len(subset),
            "n_ci_pvalue_decision_consistent": int(consistency.sum()),
            "all_ci_pvalue_decisions_consistent": bool(consistency.all()),
            "n_finite_simultaneous_intervals": int(
                (
                    np.isfinite(subset["simultaneous_ci_95_lower"])
                    & np.isfinite(subset["simultaneous_ci_95_upper"])
                ).sum()
            ),
            "n_bootstrap_replicates_min": int(
                subset["bootstrap_valid"].min()
            ),
            "n_bootstrap_replicates_max": int(
                subset["bootstrap_valid"].max()
            ),
            "interpretation": (
                "OK: keputusan CI simultan dan p-value max-T konsisten."
                if consistency.all()
                else (
                    "PERLU PEMERIKSAAN: terdapat perbedaan keputusan CI "
                    "dan p-value max-T. Periksa ikatan statistik di sekitar "
                    "critical value dan aturan order-statistic."
                )
            ),
        })

    return pd.DataFrame(rows)


def write_methodology(
    run_dir: Path,
    n_boot: int,
    n_permutations: int,
    seed: int,
    global_table: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    global_lines = []
    for _, row in global_table.iterrows():
        global_lines.append(
            f"- {row['family']}: p_global={row['p_global_maxT']:.6g}; "
            f"p_Holm_global={row['p_holm_three_global_families']:.6g}"
        )

    audit_lines = []
    for _, row in audit.iterrows():
        audit_lines.append(
            f"- {row['family']}: {row['interpretation']}"
        )

    content = f"""
CATATAN METODOLOGI 06_INFERENTIAL_ANALYSIS_V4_2

Input:
{INPUT_FILE}

Struktur data:
- 108 pengukuran eksperimen.
- 36 cluster partisi.
- 12 cluster per rasio.
- Tiga metode normalisasi berpasangan dalam setiap cluster.

Metode bootstrap:
- Resampling dilakukan pada tingkat cluster.
- Normalisasi: resampling cluster berpasangan dalam setiap strata rasio.
- Rasio: resampling independen dalam kelompok rasio.
- Interaksi: resampling vektor dua kontras dalam setiap kelompok rasio.

Inferensi max-Z:
Untuk setiap kontras j:
  sd_boot[j] = SD(bootstrap_estimate[:,j])
  Z*_bj = (bootstrap_estimate[b,j] - estimate[j]) / sd_boot[j]
  M*_b = max_j |Z*_bj|

P-value individual:
  p_raw[j] = (1 + count(|Z*_j| >= |Z_obs[j]|)) / (B + 1)

P-value max-T:
  p_maxT[j] = (1 + count(M* >= |Z_obs[j]|)) / (B + 1)

P-value global keluarga:
  p_global = (1 + count(M* >= max_j |Z_obs[j]|)) / (B + 1)

Interval simultan:
  estimate[j] +/- q_(1-alpha)(M*) * sd_boot[j]

Dengan demikian, p-value max-T dan CI simultan memakai distribusi max-Z
yang sama dan skala standardisasi bootstrap yang sama. Keputusan CI
dibandingkan secara otomatis dengan keputusan p_maxT.

Koreksi:
- Holm pada p_bootstrap individual dalam setiap keluarga.
- Single-step max-T pada p_maxT individual.
- Holm lintas tiga p-value global keluarga.

Jumlah bootstrap: {n_boot}
Jumlah permutasi sensitivitas Friedman: {n_permutations}
Seed: {seed}
Alpha: {ALPHA}

Hasil global:
{chr(10).join(global_lines)}

Audit konsistensi:
{chr(10).join(audit_lines)}

Batasan:
- Bootstrap mengasumsikan cluster independen dan representatif di dalam
  strata rasio.
- Hanya terdapat 12 cluster per rasio.
- Perbedaan dispersi antar rasio dan ceiling effect pada rasio 80:20
  membatasi interpretasi efek rasio/interaksi.
- Hasil post-hoc tetap eksploratif jika uji global keluarga tidak
  signifikan setelah koreksi Holm lintas tiga keluarga.
- max-Z menggunakan SD bootstrap tetap, bukan studentization per
  replikasi. Nama metode ini dipertahankan secara eksplisit.
- Friedman disimpan sebagai sensitivitas, bukan pengganti uji global
  max-Z yang disejajarkan dengan keluarga post-hoc.

Tidak ada dataset atau hasil versi sebelumnya yang diubah.
"""
    (run_dir / "methodology_v4_2.txt").write_text(
        content.strip() + "\n",
        encoding="utf-8",
    )


# ============================================================
# 9. ARGUMEN DAN MAIN
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Analisis accuracy v4.2: bootstrap max-Z konsisten untuk "
            "p-value, max-T, Holm, dan simultaneous CI."
        )
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help="Jumlah permutasi sensitivitas Friedman.",
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=DEFAULT_BOOTSTRAPS,
        help="Jumlah replikasi bootstrap.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.permutations < 999:
        raise ValueError("--permutations minimal 999.")
    if args.bootstraps < 1000:
        raise ValueError("--bootstraps minimal 1000.")

    run_dir = make_run_directory()

    rng_norm = np.random.default_rng(args.seed + 11)
    rng_ratio = np.random.default_rng(args.seed + 22)
    rng_interaction = np.random.default_rng(args.seed + 33)
    rng_friedman = np.random.default_rng(args.seed + 44)

    section("ANALISIS ACCURACY DAN POST-HOC BOOTSTRAP: VERSI 4.2")
    print("Input :", INPUT_FILE)
    print("Output:", run_dir)
    print("Permutasi sensitivitas:", args.permutations)
    print("Bootstrap:", args.bootstraps)
    print("Seed:", args.seed)

    df, wide, validation = load_data()
    save_csv(validation, run_dir, "data_design_validation.csv")
    save_csv(wide, run_dir, "accuracy_cluster_level_data.csv")
    save_csv(summarize_cells(wide), run_dir, "accuracy_cell_summary.csv")

    # --------------------------------------------------------
    # A. Generate bootstrap distributions for each family.
    # --------------------------------------------------------
    section("2. BOOTSTRAP KELUARGA NORMALISASI")
    norm_est, norm_boot, norm_names = bootstrap_normalization_family(
        wide, args.bootstraps, rng_norm
    )
    norm_posthoc, norm_global, norm_dist = maxz_inference(
        "normalisasi", norm_est, norm_boot, norm_names
    )
    print(norm_posthoc.to_string(index=False))

    section("3. BOOTSTRAP KELUARGA RASIO")
    ratio_est, ratio_boot, ratio_names = bootstrap_ratio_family(
        wide, args.bootstraps, rng_ratio
    )
    ratio_posthoc, ratio_global, ratio_dist = maxz_inference(
        "rasio", ratio_est, ratio_boot, ratio_names
    )
    print(ratio_posthoc.to_string(index=False))

    section("4. BOOTSTRAP KELUARGA INTERAKSI")
    int_est, int_boot, int_names = bootstrap_interaction_family(
        wide, args.bootstraps, rng_interaction
    )
    int_posthoc, int_global, int_dist = maxz_inference(
        "interaksi", int_est, int_boot, int_names
    )
    print(int_posthoc.to_string(index=False))

    # --------------------------------------------------------
    # B. Global test table, Holm across three families.
    # --------------------------------------------------------
    global_table = global_tests_table([
        norm_global,
        ratio_global,
        int_global,
    ])

    norm_posthoc = add_omnibus_gate(
        norm_posthoc, global_table, "normalisasi"
    )
    ratio_posthoc = add_omnibus_gate(
        ratio_posthoc, global_table, "rasio"
    )
    int_posthoc = add_omnibus_gate(
        int_posthoc, global_table, "interaksi"
    )

    # --------------------------------------------------------
    # C. Friedman sensitivity only.
    # --------------------------------------------------------
    section("5. FRIEDMAN PERMUTATION SENSITIVITY")
    matrix = wide[NORMALIZATION_ORDER].to_numpy(dtype=float)
    friedman = friedman_permutation_sensitivity(
        matrix,
        args.permutations,
        rng_friedman,
    )
    print(friedman)

    # --------------------------------------------------------
    # D. Diagnostics and combined outputs.
    # --------------------------------------------------------
    section("6. AUDIT KONSISTENSI P-VALUE DAN CI")
    all_posthoc = pd.concat(
        [norm_posthoc, ratio_posthoc, int_posthoc],
        ignore_index=True,
        sort=False,
    )
    audit = consistency_audit(all_posthoc)
    print(audit.to_string(index=False))

    dispersion = dispersion_diagnostic(wide)

    save_csv(global_table, run_dir, "accuracy_global_tests.csv")
    save_csv(norm_posthoc, run_dir, "posthoc_normalization_bootstrap.csv")
    save_csv(ratio_posthoc, run_dir, "posthoc_ratio_bootstrap.csv")
    save_csv(int_posthoc, run_dir, "posthoc_interaction_bootstrap.csv")
    save_csv(all_posthoc, run_dir, "all_posthoc_bootstrap_results.csv")
    save_csv(audit, run_dir, "pvalue_ci_consistency_audit.csv")
    save_csv(dispersion, run_dir, "accuracy_interaction_dispersion_diagnostic.csv")

    save_csv(
        pd.DataFrame([friedman]),
        run_dir,
        "friedman_normalization_sensitivity.csv",
    )

    # Store the shared max-Z reference distributions for reproducibility.
    for family, distribution in [
        ("normalisasi", norm_dist),
        ("rasio", ratio_dist),
        ("interaksi", int_dist),
    ]:
        save_csv(
            distribution,
            run_dir,
            f"bootstrap_maxZ_distribution_{family}.csv",
        )

    write_methodology(
        run_dir,
        args.bootstraps,
        args.permutations,
        args.seed,
        global_table,
        audit,
    )

    metadata = {
        "script": "06_inferential_analysis_v4_2.py",
        "input_file": str(INPUT_FILE),
        "output_directory": str(run_dir),
        "n_experiment_rows": int(len(df)),
        "n_clusters": int(wide["partition_group"].nunique()),
        "clusters_per_ratio": 12,
        "n_bootstraps": args.bootstraps,
        "n_friedman_permutations": args.permutations,
        "seed": args.seed,
        "alpha": ALPHA,
        "posthoc_families": {
            "normalisasi": 3,
            "rasio": 3,
            "interaksi": 6,
        },
        "p_and_ci_share_same_maxZ_distribution": True,
        "dataset_modified": False,
        "previous_results_modified": False,
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    section("ANALISIS VERSI 4.2 SELESAI")
    print("Folder hasil:", run_dir)
    print("\nFile utama:")
    for filename in [
        "accuracy_global_tests.csv",
        "posthoc_normalization_bootstrap.csv",
        "posthoc_ratio_bootstrap.csv",
        "posthoc_interaction_bootstrap.csv",
        "all_posthoc_bootstrap_results.csv",
        "pvalue_ci_consistency_audit.csv",
        "accuracy_interaction_dispersion_diagnostic.csv",
        "methodology_v4_2.txt",
    ]:
        print(" -", filename)

    print(
        "\nPeriksa kolom p_maxT_adjusted dan simultaneous_ci_95. "
        "Kolom ci_pvalue_decision_consistent harus True untuk seluruh "
        "perbandingan. Post-hoc tetap eksploratif jika global_p_holm_"
        "three_families >= 0,05."
    )


if __name__ == "__main__":
    warnings.filterwarnings("default", category=RuntimeWarning)
    main()
