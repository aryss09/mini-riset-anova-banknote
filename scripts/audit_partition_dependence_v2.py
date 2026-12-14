#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit overlap partisi dengan mereplikasi algoritma scripts/02_experiment.py.

Skrip hanya membaca dataset dan experiment_results.csv. Output ditulis ke folder
run baru di results/partition_dependence_audit_v2/.

Rekonstruksi mengikuti implementasi eksperimen:
- X menggunakan empat fitur numerik dalam urutan asli.
- Group ID dibuat dari empat fitur DAN label melalui pd.factorize(MultiIndex,
  sort=False).
- Untuk setiap pengulangan, GroupShuffleSplit membangkitkan 1.000 kandidat
  dengan random_state yang tercatat.
- Kandidat tanpa kedua kelas, kandidat dengan signature test yang pernah dipilih
  dalam rasio yang sama, dan kandidat dengan skor bukan minimum tidak dipilih.
- Skor = size_error + 2*train_class_error + 2*test_class_error.
- Pemilihan memakai perbandingan strict '<', sama seperti skrip asli.

Dataset dan hasil eksperimen tidak diubah.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

RATIO_CONFIG = {
    "60:40": {"test_size": 0.40, "ratio_index": 1},
    "70:30": {"test_size": 0.30, "ratio_index": 2},
    "80:20": {"test_size": 0.20, "ratio_index": 3},
}
DEFAULT_FEATURES = ["variance", "skewness", "curtosis", "entropy"]
DEFAULT_TARGET = "class"
DEFAULT_N_SPLIT_CANDIDATES = 1000
DEFAULT_N_REPETITIONS = 12
DEFAULT_RANDOM_STATE_BASE = 1000
EXPECTED_NORMALIZATIONS = {"StandardScaler", "MinMaxScaler", "RobustScaler"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_columns(df: pd.DataFrame, requested: list[str]) -> list[str]:
    by_lower = {str(c).strip().lower(): c for c in df.columns}
    resolved: list[str] = []
    for col in requested:
        key = col.strip().lower()
        if key not in by_lower:
            raise ValueError(
                f"Kolom '{col}' tidak ditemukan. Kolom dataset: {list(df.columns)}"
            )
        resolved.append(by_lower[key])
    return resolved


def normalize_ratio(value: Any) -> str:
    ratio = str(value).strip().replace(" ", "")
    if ratio not in RATIO_CONFIG:
        raise ValueError(f"Rasio tidak dikenal: {value!r}")
    return ratio


def repetition_number(partition_id: Any) -> int:
    match = re.search(r"_rep_(\d+)$", str(partition_id))
    if not match:
        raise ValueError(f"Format partition_id tidak dikenali: {partition_id!r}")
    return int(match.group(1))


def validate_experiment_metadata(experiment: pd.DataFrame) -> pd.DataFrame:
    required = {
        "partition_id", "rasio", "random_state", "n_train", "n_test", "normalisasi"
    }
    missing = required - set(experiment.columns)
    if missing:
        raise ValueError(f"Kolom wajib experiment CSV tidak ada: {sorted(missing)}")

    meta = experiment[
        ["partition_id", "rasio", "random_state", "n_train", "n_test", "normalisasi"]
    ].copy()
    meta["rasio"] = meta["rasio"].map(normalize_ratio)
    for col in ["random_state", "n_train", "n_test"]:
        meta[col] = pd.to_numeric(meta[col], errors="raise").astype(int)

    # Satu partisi harus memiliki tiga scaler dan metadata split yang sama.
    keys = ["rasio", "partition_id"]
    consistency = meta.groupby(keys, sort=False).agg(
        random_states=("random_state", "nunique"),
        n_train_values=("n_train", "nunique"),
        n_test_values=("n_test", "nunique"),
        normalization_count=("normalisasi", "nunique"),
        row_count=("normalisasi", "size"),
    )
    bad = consistency[
        (consistency["random_states"] != 1)
        | (consistency["n_train_values"] != 1)
        | (consistency["n_test_values"] != 1)
        | (consistency["normalization_count"] != 3)
        | (consistency["row_count"] != 3)
    ]
    if not bad.empty:
        raise ValueError(
            "Metadata per partisi tidak konsisten atau bukan tepat tiga scaler:\n"
            + bad.to_string()
        )
    for key, group in meta.groupby(keys, sort=False):
        actual_scalers = set(group["normalisasi"].astype(str))
        if actual_scalers != EXPECTED_NORMALIZATIONS:
            raise ValueError(
                f"Daftar scaler tidak sesuai pada partisi {key}: {sorted(actual_scalers)}"
            )

    unique_meta = meta.drop_duplicates(keys).copy()
    if len(unique_meta) != 36:
        raise ValueError(f"Diharapkan 36 partisi unik, ditemukan {len(unique_meta)}.")

    # Pastikan seed sesuai formula dalam scripts/02_experiment.py dan src/config.py.
    expected_ids = set()
    for ratio, cfg in RATIO_CONFIG.items():
        rows = unique_meta[unique_meta["rasio"] == ratio]
        if len(rows) != DEFAULT_N_REPETITIONS:
            raise ValueError(
                f"Rasio {ratio}: ditemukan {len(rows)} partisi, "
                f"seharusnya {DEFAULT_N_REPETITIONS}."
            )
        expected_seeds = {
            DEFAULT_RANDOM_STATE_BASE + cfg["ratio_index"] * 100 + rep
            for rep in range(1, DEFAULT_N_REPETITIONS + 1)
        }
        actual_seeds = set(rows["random_state"].astype(int))
        if actual_seeds != expected_seeds:
            raise ValueError(
                f"Seed untuk rasio {ratio} tidak sesuai formula asli. "
                f"Aktual={sorted(actual_seeds)}, ekspektasi={sorted(expected_seeds)}."
            )
        # Cocokkan seed dengan nomor pengulangan, bukan hanya kumpulan seed.
        for _, row in rows.iterrows():
            rep = repetition_number(row["partition_id"])
            expected_seed = (
                DEFAULT_RANDOM_STATE_BASE + cfg["ratio_index"] * 100 + rep
            )
            if int(row["random_state"]) != expected_seed:
                raise ValueError(
                    f"Seed tidak sesuai pasangan partition_id pada {row['partition_id']}: "
                    f"aktual={row['random_state']}, ekspektasi={expected_seed}."
                )

    for ratio in RATIO_CONFIG:
        if not (unique_meta["rasio"] == ratio).any():
            raise ValueError(f"Rasio {ratio} tidak ditemukan dalam experiment CSV.")

    unique_meta["_rep"] = unique_meta["partition_id"].map(repetition_number)
    unique_meta = unique_meta.sort_values(["rasio", "_rep"]).drop(columns="_rep")
    return unique_meta.reset_index(drop=True)


def generate_group_split_exact(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    test_size: float,
    random_state: int,
    used_partitions: set[tuple[int, ...]],
    n_split_candidates: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Replikasi logika generate_group_split() dari skrip eksperimen asli."""
    splitter = GroupShuffleSplit(
        n_splits=n_split_candidates,
        test_size=test_size,
        random_state=random_state,
    )

    classes = np.sort(y.unique())
    overall_distribution = (
        y.value_counts(normalize=True)
        .reindex(classes, fill_value=0)
        .to_numpy()
    )

    best_score = float("inf")
    best_split: tuple[np.ndarray, np.ndarray] | None = None
    best_signature: tuple[int, ...] | None = None
    best_diagnostics: dict[str, Any] | None = None
    n_class_filtered = 0
    n_duplicate_filtered = 0
    n_candidates_seen = 0

    for candidate_number, (train_idx, test_idx) in enumerate(
        splitter.split(X, y, groups), start=1
    ):
        n_candidates_seen += 1
        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        if y_train.nunique() != len(classes) or y_test.nunique() != len(classes):
            n_class_filtered += 1
            continue

        signature = tuple(sorted(set(groups[test_idx].tolist())))
        if signature in used_partitions:
            n_duplicate_filtered += 1
            continue

        actual_test_ratio = len(test_idx) / len(X)
        train_distribution = (
            y_train.value_counts(normalize=True)
            .reindex(classes, fill_value=0)
            .to_numpy()
        )
        test_distribution = (
            y_test.value_counts(normalize=True)
            .reindex(classes, fill_value=0)
            .to_numpy()
        )
        size_error = abs(actual_test_ratio - test_size)
        train_class_error = np.abs(train_distribution - overall_distribution).mean()
        test_class_error = np.abs(test_distribution - overall_distribution).mean()
        score = size_error + 2 * train_class_error + 2 * test_class_error

        # Sengaja strict '<', sama persis dengan skrip sumber.
        if score < best_score:
            best_score = float(score)
            best_split = (train_idx, test_idx)
            best_signature = signature
            best_diagnostics = {
                "selected_candidate_number": candidate_number,
                "selected_score": float(score),
                "selected_size_error": float(size_error),
                "selected_train_class_error": float(train_class_error),
                "selected_test_class_error": float(test_class_error),
                "selected_actual_test_ratio": float(actual_test_ratio),
                "selected_train_class_distribution": train_distribution.tolist(),
                "selected_test_class_distribution": test_distribution.tolist(),
                "overall_class_distribution": overall_distribution.tolist(),
            }

    if best_split is None or best_signature is None or best_diagnostics is None:
        raise RuntimeError(
            f"Tidak ditemukan partisi valid untuk random_state={random_state}. "
            f"Kandidat={n_candidates_seen}, filter_kelas={n_class_filtered}, "
            f"filter_duplikasi={n_duplicate_filtered}."
        )

    used_partitions.add(best_signature)
    diagnostics = {
        **best_diagnostics,
        "n_candidates_seen": n_candidates_seen,
        "n_candidates_filtered_class": n_class_filtered,
        "n_candidates_filtered_duplicate_signature": n_duplicate_filtered,
        "n_candidates_scored": n_candidates_seen - n_class_filtered - n_duplicate_filtered,
    }
    return best_split[0], best_split[1], diagnostics


def reconstruct_partitions(
    X: pd.DataFrame,
    y: pd.Series,
    groups: np.ndarray,
    meta: pd.DataFrame,
    n_split_candidates: int,
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    partitions: list[dict[str, Any]] = []
    diagnostics_rows: list[dict[str, Any]] = []

    for ratio in RATIO_CONFIG:
        ratio_rows = meta[meta["rasio"] == ratio].copy()
        ratio_rows["_rep"] = ratio_rows["partition_id"].map(repetition_number)
        ratio_rows = ratio_rows.sort_values("_rep")
        used_partitions: set[tuple[int, ...]] = set()
        test_size = float(RATIO_CONFIG[ratio]["test_size"])

        for _, row in ratio_rows.iterrows():
            train_idx, test_idx, diagnostics = generate_group_split_exact(
                X=X,
                y=y,
                groups=groups,
                test_size=test_size,
                random_state=int(row["random_state"]),
                used_partitions=used_partitions,
                n_split_candidates=n_split_candidates,
            )

            expected_train, expected_test = int(row["n_train"]), int(row["n_test"])
            if len(train_idx) != expected_train or len(test_idx) != expected_test:
                raise RuntimeError(
                    "Ukuran split hasil rekonstruksi tidak cocok. "
                    f"Rasio={ratio}, partition_id={row['partition_id']}, "
                    f"rekonstruksi={len(train_idx)}/{len(test_idx)}, "
                    f"CSV={expected_train}/{expected_test}. "
                    "Replikasi algoritma sudah mengikuti 02_experiment.py. "
                    "Periksa versi scikit-learn, urutan baris dataset, dan kesamaan file dataset."
                )

            train_groups = set(groups[train_idx].tolist())
            test_groups = set(groups[test_idx].tolist())
            if train_groups.intersection(test_groups):
                raise RuntimeError(f"Group leakage terdeteksi pada {row['partition_id']}.")

            partition = {
                "ratio": ratio,
                "partition_id": str(row["partition_id"]),
                "random_state": int(row["random_state"]),
                "train_idx": np.asarray(train_idx, dtype=int),
                "test_idx": np.asarray(test_idx, dtype=int),
                "train_group_ids": train_groups,
                "test_group_ids": test_groups,
                **diagnostics,
            }
            partitions.append(partition)
            diagnostics_rows.append({
                "rasio": ratio,
                "partition_id": str(row["partition_id"]),
                "random_state": int(row["random_state"]),
                "n_train": len(train_idx),
                "n_test": len(test_idx),
                **diagnostics,
            })

    if len(partitions) != 36:
        raise RuntimeError(f"Diharapkan 36 partisi, diperoleh {len(partitions)}.")
    return partitions, pd.DataFrame(diagnostics_rows)


def calculate_pairwise(partitions: list[dict[str, Any]], n_rows: int) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for a, b in itertools.combinations(partitions, 2):
        test_a = set(a["test_idx"].tolist())
        test_b = set(b["test_idx"].tolist())
        train_a = set(a["train_idx"].tolist())
        train_b = set(b["train_idx"].tolist())
        shared_test = test_a & test_b
        union_test = test_a | test_b
        test_a_train_b = test_a & train_b
        test_b_train_a = test_b & train_a
        shared_test_groups = a["test_group_ids"] & b["test_group_ids"]
        expected_overlap = len(test_a) * len(test_b) / n_rows

        records.append({
            "ratio_a": a["ratio"],
            "partition_a": a["partition_id"],
            "seed_a": a["random_state"],
            "ratio_b": b["ratio"],
            "partition_b": b["partition_id"],
            "seed_b": b["random_state"],
            "n_test_a": len(test_a),
            "n_test_b": len(test_b),
            "test_test_overlap_observations": len(shared_test),
            "test_test_jaccard": len(shared_test) / len(union_test) if union_test else np.nan,
            "fraction_test_a_also_test_b": len(shared_test) / len(test_a),
            "fraction_test_b_also_test_a": len(shared_test) / len(test_b),
            "test_a_vs_train_b_overlap": len(test_a_train_b),
            "test_b_vs_train_a_overlap": len(test_b_train_a),
            "test_test_overlap_duplicate_groups": len(shared_test_groups),
            "expected_test_overlap_simple_random_reference": expected_overlap,
            "observed_minus_simple_random_reference": len(shared_test) - expected_overlap,
        })
    return pd.DataFrame(records)


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    return (
        pairs.groupby(["ratio_a", "ratio_b"], dropna=False)
        .agg(
            n_partition_pairs=("test_test_overlap_observations", "size"),
            mean_test_overlap=("test_test_overlap_observations", "mean"),
            median_test_overlap=("test_test_overlap_observations", "median"),
            min_test_overlap=("test_test_overlap_observations", "min"),
            max_test_overlap=("test_test_overlap_observations", "max"),
            mean_test_jaccard=("test_test_jaccard", "mean"),
            mean_fraction_test_a_also_test_b=("fraction_test_a_also_test_b", "mean"),
            mean_fraction_test_b_also_test_a=("fraction_test_b_also_test_a", "mean"),
            mean_test_a_train_b_overlap=("test_a_vs_train_b_overlap", "mean"),
            mean_test_b_train_a_overlap=("test_b_vs_train_a_overlap", "mean"),
            mean_simple_random_reference=("expected_test_overlap_simple_random_reference", "mean"),
        )
        .reset_index()
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("dataset/raw/banknote_authentication.csv"))
    parser.add_argument("--experiments", type=Path, default=Path("results/experiment/experiment_results.csv"))
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--label", default=DEFAULT_TARGET)
    parser.add_argument("--n-split-candidates", type=int, default=DEFAULT_N_SPLIT_CANDIDATES)
    parser.add_argument("--output-root", type=Path, default=Path("results/partition_dependence_audit_v2"))
    args = parser.parse_args()

    if args.n_split_candidates != DEFAULT_N_SPLIT_CANDIDATES:
        raise ValueError(
            f"N_SPLIT_CANDIDATES harus {DEFAULT_N_SPLIT_CANDIDATES} agar sama dengan skrip eksperimen."
        )

    dataset_path = args.dataset.resolve()
    experiment_path = args.experiments.resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")
    if not experiment_path.is_file():
        raise FileNotFoundError(f"Experiment CSV tidak ditemukan: {experiment_path}")

    raw = pd.read_csv(dataset_path)
    experiment = pd.read_csv(experiment_path)
    feature_cols = resolve_columns(raw, args.features)
    target_col = resolve_columns(raw, [args.label])[0]
    required_cols = feature_cols + [target_col]
    if raw[required_cols].isna().any().any():
        raise ValueError("Dataset memiliki missing value pada fitur/label.")
    if not np.isfinite(raw[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError("Dataset memiliki nilai fitur non-finite.")

    # Menyamakan load_dataset() dan create_duplicate_groups() dengan skrip sumber.
    X = raw[feature_cols].astype(float)
    y = raw[target_col]
    group_data = X.copy()
    group_data[target_col] = y.to_numpy()
    groups, unique_groups = pd.factorize(
        pd.MultiIndex.from_frame(group_data), sort=False
    )
    groups = np.asarray(groups, dtype=int)

    meta = validate_experiment_metadata(experiment)
    partitions, selection_diagnostics = reconstruct_partitions(
        X=X,
        y=y,
        groups=groups,
        meta=meta,
        n_split_candidates=args.n_split_candidates,
    )
    pairs = calculate_pairwise(partitions, len(raw))
    summary = summarize_pairs(pairs)

    run_dir = args.output_root / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    membership_rows = []
    for p in partitions:
        membership_rows.append({
            "rasio": p["ratio"],
            "partition_id": p["partition_id"],
            "random_state": p["random_state"],
            "n_train": len(p["train_idx"]),
            "n_test": len(p["test_idx"]),
            "selected_candidate_number": p["selected_candidate_number"],
            "selected_score": p["selected_score"],
            "train_row_indices": json.dumps(p["train_idx"].tolist()),
            "test_row_indices": json.dumps(p["test_idx"].tolist()),
            "train_duplicate_group_ids": json.dumps(sorted(p["train_group_ids"])),
            "test_duplicate_group_ids": json.dumps(sorted(p["test_group_ids"])),
        })
    pd.DataFrame(membership_rows).to_csv(run_dir / "partition_membership.csv", index=False)
    selection_diagnostics.to_csv(run_dir / "partition_selection_diagnostics.csv", index=False)
    pairs.to_csv(run_dir / "pairwise_partition_overlap.csv", index=False)
    summary.to_csv(run_dir / "overlap_summary_by_ratio_pair.csv", index=False)

    validation = pd.DataFrame([{
        "n_dataset_rows": len(raw),
        "n_unique_duplicate_groups_features_and_label": int(len(unique_groups)),
        "n_partitions_reconstructed": len(partitions),
        "n_pairwise_partition_comparisons": len(pairs),
        "all_reconstructed_sizes_match_experiment_csv": True,
        "all_partitions_have_no_duplicate_group_leakage": True,
        "feature_columns": ",".join(map(str, feature_cols)),
        "target_column": str(target_col),
        "n_split_candidates": args.n_split_candidates,
        "random_state_base": DEFAULT_RANDOM_STATE_BASE,
        "n_repetitions_per_ratio": DEFAULT_N_REPETITIONS,
        "scikit_learn_version": sklearn.__version__,
        "reconstruction_method": "exact_replay_of_scripts_02_experiment_generate_group_split",
    }])
    validation.to_csv(run_dir / "reconstruction_validation.csv", index=False)

    manifest = {
        "status": "RECONSTRUCTION_AND_OVERLAP_AUDIT_COMPLETED",
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "experiment_results_path": str(experiment_path),
        "experiment_results_sha256": sha256_file(experiment_path),
        "n_dataset_rows": int(len(raw)),
        "n_unique_duplicate_groups_features_and_label": int(len(unique_groups)),
        "n_partitions": len(partitions),
        "n_pairwise_comparisons": len(pairs),
        "features": list(map(str, feature_cols)),
        "target": str(target_col),
        "n_split_candidates": args.n_split_candidates,
        "random_state_base": DEFAULT_RANDOM_STATE_BASE,
        "n_repetitions_per_ratio": DEFAULT_N_REPETITIONS,
        "scikit_learn_version": sklearn.__version__,
        "selection_algorithm": {
            "splitter": "GroupShuffleSplit",
            "candidate_count": args.n_split_candidates,
            "valid_class_rule": "both train and test must contain all unique target classes",
            "duplicate_signature_rule": "reject test duplicate-group signature already selected within the same ratio",
            "score": "size_error + 2*train_class_error + 2*test_class_error",
            "tie_break": "first candidate attaining minimum score (strict less-than update)",
        },
        "outputs": [
            "partition_membership.csv",
            "partition_selection_diagnostics.csv",
            "pairwise_partition_overlap.csv",
            "overlap_summary_by_ratio_pair.csv",
            "reconstruction_validation.csv",
        ],
        "interpretation_warning": (
            "Observed overlap is descriptive. It does not alone prove or disprove independence. "
            "Partitions reuse the same fixed dataset; selected splits are best-of-candidates and "
            "are conditioned on avoiding duplicate test-group signatures within each ratio. "
            "Do not interpret 36 partitions as 36 independently sampled datasets."
        ),
    }
    (run_dir / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nAUDIT PARTISI V2 SELESAI")
    print(f"Dataset rows              : {len(raw)}")
    print(f"Unique duplicate groups   : {len(unique_groups)}")
    print(f"Partitions reconstructed  : {len(partitions)}")
    print(f"Pairwise comparisons      : {len(pairs)}")
    print(f"Candidates per partition  : {args.n_split_candidates}")
    print(f"scikit-learn              : {sklearn.__version__}")
    print(f"Output                    : {run_dir.resolve()}")
    print("\nValidasi ukuran split:")
    print(
        selection_diagnostics.groupby("rasio")[["n_train", "n_test"]]
        .agg(["min", "max", "nunique"]).to_string()
    )
    print("\nRingkasan overlap:")
    print(summary.to_string(index=False))
    print(
        "\nPENTING: overlap sudah dihitung dari partisi yang direkonstruksi. "
        "Interpretasi independensi perlu mempertimbangkan pemilihan best-of-1000, "
        "aturan larangan signature identik, dan penggunaan dataset yang sama."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[AUDIT ERROR] {exc}", file=sys.stderr)
        raise
