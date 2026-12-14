#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_inferential_analysis_v4_3.py

FINAL AUDIT VERSION: global max-Z / max-T and post-hoc consistency.

Design:
- 108 experiment rows.
- 36 partition clusters.
- 12 clusters per train:test ratio.
- Each cluster contains paired accuracy values for all 3 scalers.
- Normalization: within-cluster repeated measure.
- Ratio: between-cluster factor.

Primary inference:
- Construct one bootstrap matrix for each comparison family.
- Calculate standardized bootstrap deviations once.
- Derive individual raw p-values, single-step max-T adjusted p-values,
  family-global p-values, and simultaneous confidence intervals from
  the SAME max-|Z| distribution.
- Verify that family-global p equals the adjusted max-T p-value for
  the most extreme observed contrast.
- Verify that each simultaneous CI decision agrees with its max-T p-value.
- Apply Holm correction across the three validated global family p-values.
- Recompute Holm independently and stop if any audit fails.

Families:
1. Normalization: 3 paired scaler contrasts, equally weighted across ratios.
2. Ratio: 3 pairwise differences in cluster mean accuracy.
3. Interaction: 6 difference-in-differences from 2 scaler contrasts
   across 3 pairs of ratios.

Resampling:
- Normalization: stratified paired cluster bootstrap.
- Ratio: independent cluster resampling within each ratio.
- Interaction: stratified resampling of complete 2D cluster-contrast vectors.

Important:
- The method uses a fixed bootstrap SD to standardize all contrasts
  within a family. The interval is a simultaneous max-standardized-
  deviation bootstrap interval. It is not a per-replicate studentized
  bootstrap-t interval.
- The global test is a max-contrast family test and is aligned to the
  specified post-hoc contrasts. It is not a classical Type-II/III ANOVA.
- Bootstrap inference assumes clusters are representative and independent
  within ratio strata. Each stratum contains only 12 clusters.
- Accuracy 80:20 has a ceiling effect in the observed data; this limits
  what a nonparametric bootstrap can infer about unobserved failures.
- Post-hoc results are confirmatory only if the corresponding global
  family test remains significant after Holm correction across families.
- This script only reads experiment_results.csv. It writes all results
  to a new timestamped folder and does not modify prior outputs.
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
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "experiment" / "experiment_results.csv"
OUTPUT_ROOT = BASE_DIR / "results" / "inferential_analysis_v4_3"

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
DEFAULT_BOOTSTRAPS = 20_000
DEFAULT_PERMUTATIONS = 100_000
DEFAULT_SEED = 20261212
AUDIT_TOLERANCE = 1e-12


# ============================================================
# 2. UTILITIES
# ============================================================

def section(title: str) -> None:
    print("\n" + "=" * 88)
    print(title)
    print("=" * 88)


def save_csv(frame: pd.DataFrame, run_dir: Path, filename: str) -> None:
    path = run_dir / filename
    frame.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def make_run_directory() -> Path:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = OUTPUT_ROOT / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def parse_confusion_matrix(value) -> np.ndarray:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    matrix = np.asarray(value, dtype=int)

    if matrix.shape != (2, 2):
        raise ValueError(
            f"Confusion matrix must be 2x2; received {matrix.shape}."
        )
    if (matrix < 0).any():
        raise ValueError("Confusion matrix cannot contain negative values.")

    return matrix


def plus_one_pvalue(exceedances: int, n: int) -> float:
    """Monte Carlo / bootstrap tail probability with plus-one correction."""
    return float((1 + int(exceedances)) / (n + 1))


def family_critical_value(max_statistics: np.ndarray, alpha: float) -> float:
    """
    Choose an order-statistic critical value consistent with the strict
    decision p=(1+N_ge)/(B+1) < alpha.

    Let K = ceil(alpha*(B+1))-2. Reject when observed |Z| is greater
    than the (K+1)-th largest bootstrap maximum. The same threshold
    therefore gives the same binary decision as the max-T p-value.
    """
    values = np.asarray(max_statistics, dtype=float)
    values = values[np.isfinite(values)]

    if values.size == 0:
        raise RuntimeError("No finite max-statistic bootstrap values.")

    allowed_exceedances = int(np.ceil(alpha * (values.size + 1)) - 2)
    if allowed_exceedances < 0:
        raise RuntimeError(
            "Bootstrap size is too small for the requested alpha."
        )
    if allowed_exceedances >= values.size:
        allowed_exceedances = values.size - 1

    descending = np.sort(values)[::-1]
    return float(descending[allowed_exceedances])


def apply_holm(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    if not np.isfinite(p_values).all():
        raise RuntimeError("Holm correction received non-finite p-values.")
    return multipletests(
        p_values,
        alpha=ALPHA,
        method="holm",
    )[1]


# ============================================================
# 3. LOAD AND VALIDATE DATA
# ============================================================

def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    section("1. LOAD AND VALIDATE EXPERIMENT DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input not found: {INPUT_FILE}\n"
            "Save this script inside the project's scripts/ directory."
        )

    df = pd.read_csv(INPUT_FILE)
    required = [
        "partition_id",
        "normalisasi",
        "rasio",
        "n_test",
        "accuracy",
        "confusion_matrix",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    df["n_test"] = pd.to_numeric(df["n_test"], errors="coerce")
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")

    if df[required].isna().any().any():
        bad = df[required].columns[df[required].isna().any()].tolist()
        raise ValueError(f"Missing/invalid values in columns: {bad}")

    if (df["n_test"] <= 0).any():
        raise ValueError("n_test must be positive.")
    if not df["accuracy"].between(0, 1).all():
        raise ValueError("accuracy must be in [0,1].")

    df["normalisasi"] = df["normalisasi"].astype(str)
    df["rasio"] = df["rasio"].astype(str)

    if set(df["normalisasi"]) != set(NORMALIZATION_ORDER):
        raise ValueError("Unexpected normalization categories.")
    if set(df["rasio"]) != set(RATIO_ORDER):
        raise ValueError("Unexpected ratio categories.")

    # partition_id can repeat between ratios; ratio is part of cluster ID.
    df["partition_group"] = (
        df["rasio"] + "::" + df["partition_id"].astype(str)
    )

    if df.duplicated(["partition_group", "normalisasi"]).any():
        raise ValueError("Duplicate partition_group x normalization row.")

    matrices = df["confusion_matrix"].apply(parse_confusion_matrix)
    df["correct_from_cm"] = matrices.apply(
        lambda matrix: int(matrix[0, 0] + matrix[1, 1])
    )
    df["cm_total"] = matrices.apply(lambda matrix: int(matrix.sum()))

    if not (df["cm_total"] == df["n_test"]).all():
        raise ValueError("Confusion matrix total differs from n_test.")

    recalculated_accuracy = df["correct_from_cm"] / df["n_test"]
    if not np.allclose(
        recalculated_accuracy.to_numpy(dtype=float),
        df["accuracy"].to_numpy(dtype=float),
        atol=1e-6,
        rtol=0,
    ):
        raise ValueError("Accuracy does not match confusion matrix.")

    cluster_size = df.groupby("partition_group").size()
    scaler_count = df.groupby("partition_group")["normalisasi"].nunique()
    ratio_count = df.groupby("partition_group")["rasio"].nunique()
    ntest_count = df.groupby("partition_group")["n_test"].nunique()

    if not (cluster_size == 3).all():
        raise ValueError("Each cluster must contain exactly 3 rows.")
    if not (scaler_count == 3).all():
        raise ValueError("Each cluster must contain all 3 normalizations.")
    if not (ratio_count == 1).all():
        raise ValueError("A cluster cannot contain multiple ratios.")
    if not (ntest_count == 1).all():
        raise ValueError("n_test must be identical across scalers in a cluster.")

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
            raise ValueError(f"Missing scaler column: {scaler}")

    wide["cluster_mean_accuracy"] = wide[NORMALIZATION_ORDER].mean(axis=1)
    wide["contrast_standard_minmax"] = (
        wide["StandardScaler"] - wide["MinMaxScaler"]
    )
    wide["contrast_robust_minmax"] = (
        wide["RobustScaler"] - wide["MinMaxScaler"]
    )
    wide["ratio_order"] = wide["rasio"].map(
        {ratio: index for index, ratio in enumerate(RATIO_ORDER)}
    )
    wide = (
        wide.sort_values(["ratio_order", "partition_group"])
        .drop(columns="ratio_order")
        .reset_index(drop=True)
    )

    cell_counts = df.groupby(["rasio", "normalisasi"]).size()

    if len(df) != 108:
        raise ValueError(f"Expected 108 rows; found {len(df)}.")
    if wide["partition_group"].nunique() != 36:
        raise ValueError("Expected 36 partition clusters.")
    if not (cell_counts == 12).all():
        raise ValueError("Each treatment cell must have 12 repetitions.")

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

    print(f"Experiments : {len(df)}")
    print(f"Clusters    : {wide['partition_group'].nunique()}")
    print("\nCounts per treatment:")
    print(cell_counts.unstack("normalisasi"))

    return df, wide, validation


# ============================================================
# 4. BUILD BOOTSTRAP ESTIMATES FOR EACH FAMILY
# ============================================================

def bootstrap_normalization_family(
    wide: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Paired cluster bootstrap, stratified by ratio.
    Marginal differences weight each of the 3 ratios equally.
    """
    pair_names = [f"{a} - {b}" for a, b in NORMALIZATION_PAIRS]
    observed_by_ratio = []
    bootstrap_by_ratio = []

    for ratio in RATIO_ORDER:
        subset = wide.loc[wide["rasio"] == ratio]
        matrix = subset[NORMALIZATION_ORDER].to_numpy(dtype=float)
        n = len(matrix)

        if n != 12:
            raise ValueError(f"Expected 12 clusters for ratio {ratio}.")

        pair_diff = np.column_stack([
            matrix[:, NORMALIZATION_ORDER.index(a)]
            - matrix[:, NORMALIZATION_ORDER.index(b)]
            for a, b in NORMALIZATION_PAIRS
        ])
        observed_by_ratio.append(pair_diff.mean(axis=0))

        sampled_indices = rng.integers(0, n, size=(n_boot, n))
        sampled_clusters = matrix[sampled_indices, :]  # whole paired rows
        sampled_differences = np.stack(
            [
                sampled_clusters[:, :, NORMALIZATION_ORDER.index(a)]
                - sampled_clusters[:, :, NORMALIZATION_ORDER.index(b)]
                for a, b in NORMALIZATION_PAIRS
            ],
            axis=2,
        )
        bootstrap_by_ratio.append(sampled_differences.mean(axis=1))

    estimates = np.mean(np.stack(observed_by_ratio, axis=0), axis=0)
    bootstrap_estimates = np.mean(
        np.stack(bootstrap_by_ratio, axis=0),
        axis=0,
    )
    return estimates, bootstrap_estimates, pair_names


def bootstrap_ratio_family(
    wide: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Independent cluster bootstrap within each ratio group."""
    group_values = [
        wide.loc[
            wide["rasio"] == ratio,
            "cluster_mean_accuracy",
        ].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]

    bootstrap_means = []
    for ratio, values in zip(RATIO_ORDER, group_values):
        if len(values) != 12:
            raise ValueError(f"Expected 12 clusters for ratio {ratio}.")
        indices = rng.integers(0, len(values), size=(n_boot, len(values)))
        bootstrap_means.append(values[indices].mean(axis=1))

    estimates = []
    boot_columns = []
    names = []

    for ratio_a, ratio_b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        estimates.append(
            group_values[ia].mean() - group_values[ib].mean()
        )
        boot_columns.append(bootstrap_means[ia] - bootstrap_means[ib])
        names.append(f"{ratio_a} - {ratio_b}")

    return (
        np.asarray(estimates, dtype=float),
        np.column_stack(boot_columns),
        names,
    )


def bootstrap_interaction_family(
    wide: pd.DataFrame,
    n_boot: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Resample complete 2D contrast vectors within ratio groups.
    Each of 3 ratio pairs is compared on both normalization contrasts.
    """
    contrast_columns = [
        "contrast_standard_minmax",
        "contrast_robust_minmax",
    ]
    group_vectors = [
        wide.loc[wide["rasio"] == ratio, contrast_columns].to_numpy(dtype=float)
        for ratio in RATIO_ORDER
    ]

    bootstrap_means = []
    for ratio, vectors in zip(RATIO_ORDER, group_vectors):
        if len(vectors) != 12:
            raise ValueError(f"Expected 12 contrast vectors for ratio {ratio}.")
        indices = rng.integers(0, len(vectors), size=(n_boot, len(vectors)))
        bootstrap_means.append(vectors[indices, :].mean(axis=1))

    estimates = []
    boot_columns = []
    names = []

    for ratio_a, ratio_b in RATIO_PAIRS:
        ia, ib = RATIO_ORDER.index(ratio_a), RATIO_ORDER.index(ratio_b)
        observed_difference = (
            group_vectors[ia].mean(axis=0)
            - group_vectors[ib].mean(axis=0)
        )
        bootstrap_difference = bootstrap_means[ia] - bootstrap_means[ib]

        for contrast_name, _, dimension in INTERACTION_CONTRASTS:
            estimates.append(observed_difference[dimension])
            boot_columns.append(bootstrap_difference[:, dimension])
            names.append(f"{ratio_a} - {ratio_b}: {contrast_name}")

    return (
        np.asarray(estimates, dtype=float),
        np.column_stack(boot_columns),
        names,
    )


# ============================================================
# 5. SINGLE SOURCE OF TRUTH FOR MAX-Z INFERENCE
# ============================================================

def maxz_inference_with_audit(
    family: str,
    estimates: np.ndarray,
    bootstrap_estimates: np.ndarray,
    comparison_names: list[str],
    alpha: float = ALPHA,
) -> tuple[pd.DataFrame, dict, pd.DataFrame, dict]:
    """
    All p-values and simultaneous CIs derive from one max-|Z| bootstrap
    distribution.

    Critical audit identity:
      p_global == p_maxT for the comparison with max |Z_observed|
      p_global == min_j(p_maxT_j)

    Any failure raises RuntimeError and prevents final inferential outputs.
    """
    estimates = np.asarray(estimates, dtype=float)
    boot = np.asarray(bootstrap_estimates, dtype=float)

    if boot.ndim != 2:
        raise ValueError(f"{family}: bootstrap estimates must be 2D.")
    if boot.shape[1] != len(estimates):
        raise ValueError(f"{family}: bootstrap contrast count mismatch.")
    if len(comparison_names) != len(estimates):
        raise ValueError(f"{family}: comparison name count mismatch.")
    if not np.isfinite(estimates).all():
        raise RuntimeError(f"{family}: observed estimates contain non-finite values.")

    finite_rows = np.isfinite(boot).all(axis=1)
    boot = boot[finite_rows]
    n_requested = len(bootstrap_estimates)
    n_valid = len(boot)

    if n_valid < max(1000, int(np.ceil(0.80 * n_requested))):
        raise RuntimeError(
            f"{family}: only {n_valid}/{n_requested} finite bootstrap rows."
        )

    # One fixed SD vector standardizes observed and bootstrap estimates.
    bootstrap_sd = np.std(boot, axis=0, ddof=1)
    invalid_sd = (~np.isfinite(bootstrap_sd)) | (bootstrap_sd <= 1e-15)
    if invalid_sd.any():
        bad = [comparison_names[i] for i in np.flatnonzero(invalid_sd)]
        raise RuntimeError(f"{family}: zero/invalid bootstrap SD: {bad}")

    observed_z = estimates / bootstrap_sd
    bootstrap_z = (boot - estimates[None, :]) / bootstrap_sd[None, :]
    max_abs_bootstrap_z = np.max(np.abs(bootstrap_z), axis=1)
    observed_max_abs_z = float(np.max(np.abs(observed_z)))

    if not np.isfinite(max_abs_bootstrap_z).all():
        raise RuntimeError(f"{family}: non-finite bootstrap max-Z distribution.")

    # Use the same max-Z distribution for all adjusted p-values.
    p_raw = np.empty(len(estimates), dtype=float)
    p_max_t = np.empty(len(estimates), dtype=float)
    max_t_exceedances = np.empty(len(estimates), dtype=int)

    for j in range(len(estimates)):
        threshold = abs(observed_z[j])
        raw_exceedances = int(
            np.sum(np.abs(bootstrap_z[:, j]) >= threshold - 1e-14)
        )
        max_exceedances = int(
            np.sum(max_abs_bootstrap_z >= threshold - 1e-14)
        )

        p_raw[j] = (raw_exceedances + 1) / (n_valid + 1)
        p_max_t[j] = (max_exceedances + 1) / (n_valid + 1)
        max_t_exceedances[j] = max_exceedances

    # Global observed statistic: max absolute standardized contrast.
    global_exceedances = int(
        np.sum(max_abs_bootstrap_z >= observed_max_abs_z - 1e-14)
    )
    p_global = (global_exceedances + 1) / (n_valid + 1)

    # Audit 1: observed global statistic must equal max of all contrast stats.
    audit_statistic_ok = bool(
        np.isclose(
            observed_max_abs_z,
            np.max(np.abs(observed_z)),
            atol=AUDIT_TOLERANCE,
            rtol=0,
        )
    )

    # Audit 2/3: global tail probability must equal most extreme contrast's
    # single-step max-T p-value, and therefore min(p_maxT).
    extreme_indices = np.flatnonzero(
        np.abs(observed_z)
        >= observed_max_abs_z - AUDIT_TOLERANCE
    )
    extreme_p_values = p_max_t[extreme_indices]
    audit_global_equals_extreme = bool(
        np.allclose(
            extreme_p_values,
            p_global,
            atol=AUDIT_TOLERANCE,
            rtol=0,
        )
    )
    audit_global_equals_min = bool(
        np.isclose(
            p_global,
            np.min(p_max_t),
            atol=AUDIT_TOLERANCE,
            rtol=0,
        )
    )

    if not (
        audit_statistic_ok
        and audit_global_equals_extreme
        and audit_global_equals_min
    ):
        raise RuntimeError(
            f"MAX-T GLOBAL AUDIT FAILED for {family}: "
            f"p_global={p_global}, min_p_maxT={np.min(p_max_t)}, "
            f"extreme_p_maxT={extreme_p_values.tolist()}. "
            "Inferential reporting stopped."
        )

    # One max-Z critical value with plus-one p-value decision convention.
    critical = family_critical_value(max_abs_bootstrap_z, alpha)

    # Raw/adjusted p-values and simultaneous CIs.
    rows = []
    for j, name in enumerate(comparison_names):
        lower = float(estimates[j] - critical * bootstrap_sd[j])
        upper = float(estimates[j] + critical * bootstrap_sd[j])
        excludes_zero = bool(lower > 0 or upper < 0)
        pmax_rejects = bool(p_max_t[j] < alpha)

        if excludes_zero != pmax_rejects:
            raise RuntimeError(
                f"{family}: CI/max-T decision mismatch for {name}: "
                f"CI=[{lower}, {upper}], p_maxT={p_max_t[j]}. "
                "Inferential reporting stopped."
            )

        rows.append({
            "family": family,
            "comparison": name,
            "estimate": float(estimates[j]),
            "bootstrap_sd_fixed": float(bootstrap_sd[j]),
            "observed_standardized_statistic": float(observed_z[j]),
            "p_bootstrap_raw": float(p_raw[j]),
            "p_maxT_adjusted": float(p_max_t[j]),
            "maxT_exceedances": int(max_t_exceedances[j]),
            "maxZ_critical_95": float(critical),
            "simultaneous_ci_95_lower": lower,
            "simultaneous_ci_95_upper": upper,
            "ci_excludes_zero": excludes_zero,
            "p_maxT_significant": pmax_rejects,
            "ci_pvalue_decision_consistent": True,
            "bootstrap_valid": int(n_valid),
            "bootstrap_requested": int(n_requested),
            "bootstrap_valid_fraction": float(n_valid / n_requested),
            "simultaneous_ci_method": (
                "cluster bootstrap max-standardized-deviation; "
                "same max-Z reference distribution as p_maxT"
            ),
        })

    result = pd.DataFrame(rows)
    result["p_holm_within_family"] = apply_holm(p_raw)
    result["p_bonferroni_within_family"] = np.minimum(
        p_raw * len(p_raw), 1.0
    )
    result["significant_raw"] = result["p_bootstrap_raw"] < alpha
    result["significant_holm_within_family"] = (
        result["p_holm_within_family"] < alpha
    )
    result["significant_maxT"] = result["p_maxT_adjusted"] < alpha
    result["alpha"] = alpha

    global_record = {
        "family": family,
        "global_test": "bootstrap max-standardized-deviation max-Z",
        "global_max_abs_observed_z": observed_max_abs_z,
        "global_exceedances": global_exceedances,
        "p_global_maxT": float(p_global),
        "min_pairwise_p_maxT": float(np.min(p_max_t)),
        "most_extreme_comparisons": "; ".join(
            comparison_names[i] for i in extreme_indices
        ),
        "extreme_statistic_audit_passed": audit_statistic_ok,
        "global_equals_extreme_pair_pmaxT": audit_global_equals_extreme,
        "global_equals_min_pair_pmaxT": audit_global_equals_min,
        "n_bootstrap_requested": int(n_requested),
        "n_bootstrap_valid": int(n_valid),
        "bootstrap_valid_fraction": float(n_valid / n_requested),
        "simultaneous_ci_critical_95": float(critical),
        "all_ci_pvalue_decisions_consistent": bool(
            result["ci_pvalue_decision_consistent"].all()
        ),
        "status": "AUDIT_PASSED",
    }

    distribution = pd.DataFrame({
        "max_abs_standardized_deviation": max_abs_bootstrap_z,
    })

    audit_record = {
        "family": family,
        "observed_global_statistic_equals_max_contrast": audit_statistic_ok,
        "p_global_equals_extreme_pair_p_maxT": audit_global_equals_extreme,
        "p_global_equals_min_pair_p_maxT": audit_global_equals_min,
        "all_CI_decisions_match_p_maxT": bool(
            result["ci_pvalue_decision_consistent"].all()
        ),
        "n_comparisons": len(result),
        "n_bootstrap_valid": int(n_valid),
        "n_bootstrap_requested": int(n_requested),
        "status": "PASS",
    }

    return result, global_record, distribution, audit_record


# ============================================================
# 6. GLOBAL HOLM ACROSS THREE FAMILIES: AUDIT
# ============================================================

def validate_global_holm(global_records: list[dict]) -> pd.DataFrame:
    expected_families = {"normalisasi", "rasio", "interaksi"}
    found_families = {record["family"] for record in global_records}

    if found_families != expected_families or len(global_records) != 3:
        raise RuntimeError(
            "Global Holm audit failed: exactly 3 families "
            "(normalisasi, rasio, interaksi) are required."
        )

    if not all(record["status"] == "AUDIT_PASSED" for record in global_records):
        raise RuntimeError("At least one family max-T audit did not pass.")

    frame = pd.DataFrame(global_records)
    raw_p = frame["p_global_maxT"].to_numpy(dtype=float)

    if not np.isfinite(raw_p).all() or np.any((raw_p < 0) | (raw_p > 1)):
        raise RuntimeError("Invalid global p-value; Holm reporting stopped.")

    # Calculate Holm twice independently and require exact numerical agreement.
    holm_primary = multipletests(raw_p, alpha=ALPHA, method="holm")[1]
    holm_check = apply_holm(raw_p)

    if not np.allclose(
        holm_primary, holm_check, atol=AUDIT_TOLERANCE, rtol=0
    ):
        raise RuntimeError(
            "Holm correction audit failed. Inferential reporting stopped."
        )

    frame["p_holm_three_global_families"] = holm_primary
    frame["significant_global_raw"] = raw_p < ALPHA
    frame["significant_global_holm"] = holm_primary < ALPHA
    frame["alpha"] = ALPHA
    frame["holm_audit_passed"] = True

    # Confirm maxT global identities remain true after assembling families.
    for _, row in frame.iterrows():
        if not np.isclose(
            row["p_global_maxT"],
            row["min_pairwise_p_maxT"],
            atol=AUDIT_TOLERANCE,
            rtol=0,
        ):
            raise RuntimeError(
                f"Family {row['family']} global p-value mismatch. "
                "Inferential reporting stopped."
            )

    return frame


def attach_gate(
    posthoc: pd.DataFrame,
    global_table: pd.DataFrame,
    family: str,
) -> pd.DataFrame:
    out = posthoc.copy()
    record = global_table.loc[global_table["family"] == family]
    if len(record) != 1:
        raise RuntimeError(f"Global family {family} not uniquely found.")

    p_holm = float(record.iloc[0]["p_holm_three_global_families"])
    gate = bool(p_holm < ALPHA)

    out["global_p_holm_three_families"] = p_holm
    out["global_gate_passed"] = gate
    out["interpretation_status"] = (
        "confirmatory_posthoc_gate_passed"
        if gate
        else "exploratory_only_global_family_not_significant"
    )
    return out


# ============================================================
# 7. SENSITIVITY: FRIEDMAN PERMUTATION
# ============================================================

def friedman_statistic(matrix: np.ndarray) -> tuple[float, float]:
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    ranks = rankdata(matrix, axis=1, method="average")
    rank_sums = ranks.sum(axis=0)

    raw = (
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

    return float(max(raw / correction, 0.0)), float(correction)


def friedman_permutation_sensitivity(
    matrix: np.ndarray,
    n_permutations: int,
    rng: np.random.Generator,
) -> dict:
    observed, tie_factor = friedman_statistic(matrix)
    if tie_factor <= 1e-14:
        return {
            "friedman_q": observed,
            "p_permutation": 1.0,
            "n_permutations": n_permutations,
            "status": "all_within_cluster_values_tied",
        }

    ranks = rankdata(matrix, axis=1, method="average")
    n, k = ranks.shape
    exceedances = 0
    chunk_size = 5000

    for start in range(0, n_permutations, chunk_size):
        batch = min(chunk_size, n_permutations - start)
        random_order = np.argsort(
            rng.random((batch, n, k)),
            axis=2,
        )
        expanded = np.broadcast_to(ranks, (batch, n, k))
        permuted = np.take_along_axis(expanded, random_order, axis=2)
        sums = permuted.sum(axis=1)

        raw = (
            12.0 / (n * k * (k + 1))
            * np.sum(sums**2, axis=1)
            - 3.0 * n * (k + 1)
        )
        q_sim = np.maximum(raw / tie_factor, 0.0)
        exceedances += int(np.sum(q_sim >= observed - 1e-14))

    return {
        "friedman_q": observed,
        "p_permutation": plus_one_pvalue(exceedances, n_permutations),
        "n_permutations": n_permutations,
        "status": "sensitivity_only",
    }


# ============================================================
# 8. DESCRIPTIVE AND DISPERSION OUTPUTS
# ============================================================

def accuracy_cell_summary(wide: pd.DataFrame) -> pd.DataFrame:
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


def dispersion_diagnostic(wide: pd.DataFrame) -> pd.DataFrame:
    contrast_columns = [
        "contrast_standard_minmax",
        "contrast_robust_minmax",
    ]
    rows = []

    for ratio in RATIO_ORDER:
        vectors = wide.loc[
            wide["rasio"] == ratio, contrast_columns
        ].to_numpy(dtype=float)
        centroid = vectors.mean(axis=0)
        distances = np.sqrt(np.sum((vectors - centroid) ** 2, axis=1))

        rows.append({
            "rasio": ratio,
            "n_clusters": len(vectors),
            "mean_distance_to_centroid": float(distances.mean()),
            "sd_distance_to_centroid": float(distances.std(ddof=1)),
            "max_distance_to_centroid": float(distances.max()),
            "all_contrasts_zero": bool(np.allclose(vectors, 0.0)),
            "variance_standard_minmax": float(vectors[:, 0].var(ddof=1)),
            "variance_robust_minmax": float(vectors[:, 1].var(ddof=1)),
        })

    return pd.DataFrame(rows)


# ============================================================
# 9. AUDIT OUTPUT
# ============================================================

def build_audit_table(
    family_audits: list[dict],
    global_table: pd.DataFrame,
) -> pd.DataFrame:
    audit = pd.DataFrame(family_audits)

    global_holm_valid = bool(
        global_table["holm_audit_passed"].all()
        and global_table["p_holm_three_global_families"].notna().all()
    )

    audit["global_holm_three_family_audit_passed"] = global_holm_valid
    audit["overall_audit_status"] = np.where(
        audit[
            [
                "observed_global_statistic_equals_max_contrast",
                "p_global_equals_extreme_pair_p_maxT",
                "p_global_equals_min_pair_p_maxT",
                "all_CI_decisions_match_p_maxT",
                "global_holm_three_family_audit_passed",
            ]
        ].all(axis=1),
        "PASS",
        "FAIL",
    )

    if not (audit["overall_audit_status"] == "PASS").all():
        raise RuntimeError(
            "Final inferential audit failed. No final report should be used."
        )

    return audit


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
            f"p_Holm={row['p_holm_three_global_families']:.6g}"
        )

    audit_lines = []
    for _, row in audit.iterrows():
        audit_lines.append(
            f"- {row['family']}: {row['overall_audit_status']}"
        )

    text = f"""
METODOLOGI DAN AUDIT VERSI 4.3

Input:
{INPUT_FILE}

Struktur:
- 108 baris eksperimen.
- 36 cluster.
- 12 cluster per rasio.
- Tiga scaler berpasangan di dalam setiap cluster.

Bootstrap:
- Normalisasi: paired cluster bootstrap, terstrata rasio, bobot sama untuk rasio.
- Rasio: cluster bootstrap terpisah di dalam masing-masing rasio.
- Interaksi: bootstrap vektor kontras 2 dimensi per cluster di dalam rasio.

Satu distribusi max-Z per keluarga:
  sd_boot[j] = SD(bootstrap_estimate[:, j])
  Z_star[b,j] = (bootstrap_estimate[b,j] - estimate[j]) / sd_boot[j]
  M_star[b] = max_j |Z_star[b,j]|
  Z_observed[j] = estimate[j] / sd_boot[j]

P-value:
  p_raw[j] = (1 + count(|Z_star[:,j]| >= |Z_observed[j]|)) / (B+1)
  p_maxT[j] = (1 + count(M_star >= |Z_observed[j]|)) / (B+1)
  p_global = (1 + count(M_star >= max_j |Z_observed[j]|)) / (B+1)

Konsistensi yang diaudit:
  p_global == p_maxT bagi kontras dengan |Z_observed| terbesar
  p_global == min_j(p_maxT[j])

Interval simultan:
  estimate[j] +/- critical_maxZ * sd_boot[j]
Critical value menggunakan order statistic max-Z yang kompatibel dengan
aturan plus-one p-value dan keputusan p < alpha.

Koreksi:
- Holm dalam setiap keluarga post-hoc.
- Single-step max-T dalam setiap keluarga.
- Holm lintas tiga p-value global keluarga.

Parameter:
- Bootstrap: {n_boot}
- Permutasi Friedman sensitivitas: {n_permutations}
- Seed: {seed}
- Alpha: {ALPHA}

Hasil global:
{chr(10).join(global_lines)}

Audit:
{chr(10).join(audit_lines)}

Batasan interpretasi:
- Ini adalah uji keluarga kontras berbasis bootstrap, bukan ANOVA klasik.
- Bootstrap mengasumsikan cluster independen dan representatif dalam strata.
- Setiap strata rasio hanya memiliki 12 cluster.
- Dispersi antarrasio berbeda dan accuracy rasio 80:20 mengalami ceiling effect.
- Post-hoc bersifat eksploratif apabila p-value global setelah Holm lintas
  tiga keluarga tidak signifikan.
- Friedman hanya analisis sensitivitas untuk repeated measure normalisasi.
"""
    (run_dir / "methodology_v4_3.txt").write_text(
        text.strip() + "\n",
        encoding="utf-8",
    )


# ============================================================
# 10. ARGUMENT PARSING
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Version 4.3: validated max-Z global and post-hoc bootstrap "
            "with strict inference audit."
        )
    )
    parser.add_argument(
        "--bootstraps",
        type=int,
        default=DEFAULT_BOOTSTRAPS,
        help="Number of cluster bootstrap replicates.",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help="Friedman sensitivity permutations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Random seed.",
    )
    return parser.parse_args()


# ============================================================
# 11. MAIN
# ============================================================

def main():
    args = parse_args()

    if args.bootstraps < 1000:
        raise ValueError("--bootstraps must be at least 1000.")
    if args.permutations < 999:
        raise ValueError("--permutations must be at least 999.")

    run_dir = make_run_directory()

    rng_norm = np.random.default_rng(args.seed + 101)
    rng_ratio = np.random.default_rng(args.seed + 202)
    rng_interaction = np.random.default_rng(args.seed + 303)
    rng_friedman = np.random.default_rng(args.seed + 404)

    section("ANALISIS ACCURACY DAN AUDIT GLOBAL MAX-T: VERSI 4.3")
    print("Input       :", INPUT_FILE)
    print("Output      :", run_dir)
    print("Bootstrap   :", args.bootstraps)
    print("Permutations:", args.permutations)
    print("Seed        :", args.seed)

    try:
        df, wide, validation = load_data()
        save_csv(validation, run_dir, "data_design_validation.csv")
        save_csv(wide, run_dir, "accuracy_cluster_level_data.csv")
        save_csv(
            accuracy_cell_summary(wide),
            run_dir,
            "accuracy_cell_summary.csv",
        )

        # FAMILY 1: NORMALIZATION
        section("2. NORMALIZATION FAMILY")
        norm_est, norm_boot, norm_names = bootstrap_normalization_family(
            wide, args.bootstraps, rng_norm
        )
        norm_result, norm_global, norm_distribution, norm_audit = (
            maxz_inference_with_audit(
                "normalisasi",
                norm_est,
                norm_boot,
                norm_names,
            )
        )
        print(norm_result.to_string(index=False))
        print("GLOBAL AUDIT:", norm_global)

        # FAMILY 2: RATIO
        section("3. RATIO FAMILY")
        ratio_est, ratio_boot, ratio_names = bootstrap_ratio_family(
            wide, args.bootstraps, rng_ratio
        )
        ratio_result, ratio_global, ratio_distribution, ratio_audit = (
            maxz_inference_with_audit(
                "rasio",
                ratio_est,
                ratio_boot,
                ratio_names,
            )
        )
        print(ratio_result.to_string(index=False))
        print("GLOBAL AUDIT:", ratio_global)

        # FAMILY 3: INTERACTION
        section("4. INTERACTION FAMILY")
        interaction_est, interaction_boot, interaction_names = (
            bootstrap_interaction_family(
                wide, args.bootstraps, rng_interaction
            )
        )
        interaction_result, interaction_global, interaction_distribution, (
            interaction_audit
        ) = maxz_inference_with_audit(
            "interaksi",
            interaction_est,
            interaction_boot,
            interaction_names,
        )
        print(interaction_result.to_string(index=False))
        print("GLOBAL AUDIT:", interaction_global)

        family_audits = [
            norm_audit,
            ratio_audit,
            interaction_audit,
        ]

        # GLOBAL HOLM: only after all family audits pass.
        section("5. GLOBAL HOLM ACROSS THREE FAMILIES")
        global_table = validate_global_holm([
            norm_global,
            ratio_global,
            interaction_global,
        ])
        print(global_table.to_string(index=False))

        # Add global gate to pairwise tables.
        for table, family in [
            (norm_result, "normalisasi"),
            (ratio_result, "rasio"),
            (interaction_result, "interaksi"),
        ]:
            family_row = global_table.loc[
                global_table["family"] == family
            ]
            p_holm_global = float(
                family_row.iloc[0]["p_holm_three_global_families"]
            )
            table["global_p_holm_three_families"] = p_holm_global
            table["global_gate_passed"] = p_holm_global < ALPHA
            table["interpretation_status"] = (
                "confirmatory_gate_passed"
                if p_holm_global < ALPHA
                else "exploratory_only_global_not_significant"
            )

        # Friedman sensitivity.
        section("6. FRIEDMAN SENSITIVITY")
        friedman = friedman_permutation_sensitivity(
            wide[NORMALIZATION_ORDER].to_numpy(dtype=float),
            args.permutations,
            rng_friedman,
        )
        print(friedman)

        # Final audit table. If this fails, no inferential result is saved.
        section("7. FINAL INFERENTIAL AUDIT")
        audit_table = build_audit_table(family_audits, global_table)
        print(audit_table.to_string(index=False))

        # All audits passed: write inferential reports.
        section("8. SAVE VALIDATED INFERENTIAL OUTPUTS")
        save_csv(global_table, run_dir, "accuracy_global_tests.csv")
        save_csv(norm_result, run_dir, "posthoc_normalization_bootstrap.csv")
        save_csv(ratio_result, run_dir, "posthoc_ratio_bootstrap.csv")
        save_csv(
            interaction_result,
            run_dir,
            "posthoc_interaction_bootstrap.csv",
        )

        combined = pd.concat(
            [norm_result, ratio_result, interaction_result],
            ignore_index=True,
            sort=False,
        )
        save_csv(
            combined,
            run_dir,
            "all_posthoc_bootstrap_results.csv",
        )
        save_csv(
            audit_table,
            run_dir,
            "inferential_audit_report.csv",
        )
        save_csv(
            dispersion_diagnostic(wide),
            run_dir,
            "accuracy_interaction_dispersion_diagnostic.csv",
        )
        save_csv(
            pd.DataFrame([friedman]),
            run_dir,
            "friedman_normalization_sensitivity.csv",
        )

        for family, distribution in [
            ("normalisasi", norm_distribution),
            ("rasio", ratio_distribution),
            ("interaksi", interaction_distribution),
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
            audit_table,
        )

        metadata = {
            "script": "06_inferential_analysis_v4_3.py",
            "input_file": str(INPUT_FILE),
            "output_directory": str(run_dir),
            "n_experiment_rows": int(len(df)),
            "n_clusters": int(wide["partition_group"].nunique()),
            "clusters_per_ratio": 12,
            "n_bootstraps": args.bootstraps,
            "n_friedman_permutations": args.permutations,
            "seed": args.seed,
            "alpha": ALPHA,
            "global_p_equals_most_extreme_pair_maxT": True,
            "global_p_equals_min_pair_maxT": True,
            "holm_across_three_global_families_validated": True,
            "ci_decisions_match_maxT_pvalues": True,
            "dataset_modified": False,
            "previous_results_modified": False,
        }
        (run_dir / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )

        section("VERSI 4.3 SELESAI: SELURUH AUDIT LULUS")
        print("Output:", run_dir)
        print("Global family p-values:")
        print(
            global_table[
                [
                    "family",
                    "p_global_maxT",
                    "p_holm_three_global_families",
                    "significant_global_holm",
                ]
            ].to_string(index=False)
        )
        print(
            "\nStatus: inferential outputs saved because all four audit "
            "requirements passed."
        )

    except Exception as exc:
        failure_path = run_dir / "INFERENTIAL_AUDIT_FAILED.txt"
        failure_path.write_text(
            "INFERENTIAL REPORTING STOPPED.\n\n"
            f"Reason: {type(exc).__name__}: {exc}\n\n"
            "No validated final inferential report was produced. "
            "Review the error and audit the relevant computation.\n",
            encoding="utf-8",
        )
        print("\n[STOP] INFERENTIAL AUDIT FAILED")
        print(f"Reason: {exc}")
        print(f"Failure note: {failure_path}")
        raise


if __name__ == "__main__":
    warnings.filterwarnings("default", category=RuntimeWarning)
    main()
