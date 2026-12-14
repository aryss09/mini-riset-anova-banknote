#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Audit overlap antar-partisi GroupShuffleSplit untuk eksperimen ANOVA Banknote.

Skrip ini hanya membaca dataset dan experiment_results.csv. Semua output audit
masuk ke folder baru results/partition_dependence_audit/run_<timestamp>.

Rekonstruksi didukung untuk dua pola:
1) Setiap partition menyimpan random_state unik, lalu dibuat dengan
   GroupShuffleSplit(n_splits=1, random_state=<nilai tersebut>).
2) Seluruh 12 partition dalam satu rasio menyimpan random_state yang sama,
   lalu dibuat sekaligus dengan GroupShuffleSplit(n_splits=12, random_state=...).

Jika implementasi asli berbeda, skrip berhenti agar tidak menghasilkan audit
berdasarkan rekonstruksi yang keliru. Pastikan kolom fitur, aturan grouping,
versi scikit-learn, urutan dataset, dan cara pembentukan split sama dengan
scripts/02_experiment.py.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupShuffleSplit

RATIO_TO_TEST_SIZE = {"60:40": 0.40, "70:30": 0.30, "80:20": 0.20}
DEFAULT_FEATURES = ["variance", "skewness", "curtosis", "entropy"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_columns(df: pd.DataFrame, requested: list[str]) -> list[str]:
    by_lower = {str(c).strip().lower(): c for c in df.columns}
    resolved = []
    for col in requested:
        key = col.strip().lower()
        if key not in by_lower:
            raise ValueError(
                f"Kolom fitur '{col}' tidak ditemukan. Kolom dataset: {list(df.columns)}"
            )
        resolved.append(by_lower[key])
    return resolved


def normalize_ratio(value: object) -> str:
    text = str(value).strip().replace(" ", "")
    if text not in RATIO_TO_TEST_SIZE:
        raise ValueError(f"Rasio tidak dikenali: {value!r}")
    return text


def sort_partition_table(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["_partition_num"] = pd.to_numeric(out["partition_id"], errors="coerce")
    if out["_partition_num"].notna().all():
        out = out.sort_values("_partition_num")
    else:
        out = out.sort_values("partition_id", key=lambda s: s.astype(str))
    return out.drop(columns="_partition_num").reset_index(drop=True)


def reconstruct_partitions(
    data: pd.DataFrame,
    experiment: pd.DataFrame,
    group_ids: np.ndarray,
) -> tuple[list[dict], str]:
    required = {"partition_id", "rasio", "random_state", "n_train", "n_test"}
    missing = required - set(experiment.columns)
    if missing:
        raise ValueError(f"Kolom wajib experiment_results.csv tidak ada: {sorted(missing)}")

    meta = experiment[["rasio", "partition_id", "random_state", "n_train", "n_test"]].copy()
    meta["rasio"] = meta["rasio"].map(normalize_ratio)
    for col in ["n_train", "n_test", "random_state"]:
        meta[col] = pd.to_numeric(meta[col], errors="coerce")
    if meta[["random_state", "n_train", "n_test"]].isna().any().any():
        raise ValueError("random_state, n_train, dan n_test harus terisi numerik.")

    # Tiap partition hanya memiliki satu random_state dan satu ukuran split.
    keys = ["rasio", "partition_id"]
    consistency = meta.groupby(keys).agg(
        n_random_state=("random_state", "nunique"),
        n_train_values=("n_train", "nunique"),
        n_test_values=("n_test", "nunique"),
    )
    if (consistency != 1).any().any():
        raise ValueError("Metadata split tidak konsisten di antara tiga scaler.")
    unique_meta = meta.drop_duplicates(keys)

    expected_partitions = 12
    for ratio in RATIO_TO_TEST_SIZE:
        count = int((unique_meta["rasio"] == ratio).sum())
        if count != expected_partitions:
            raise ValueError(f"Rasio {ratio} memiliki {count} partisi, bukan 12.")

    reconstructed: list[dict] = []
    reconstruction_modes = []
    n_rows = len(data)

    for ratio, rows in unique_meta.groupby("rasio", sort=False):
        rows = sort_partition_table(rows)
        seeds = rows["random_state"].astype(int).to_numpy()
        test_size = RATIO_TO_TEST_SIZE[ratio]

        if len(np.unique(seeds)) == expected_partitions:
            mode = "one_split_per_partition_random_state"
            splits = []
            for seed in seeds:
                splitter = GroupShuffleSplit(
                    n_splits=1, test_size=test_size, random_state=int(seed)
                )
                train_idx, test_idx = next(
                    splitter.split(np.zeros((n_rows, 1)), groups=group_ids)
                )
                splits.append((train_idx, test_idx))
        elif len(np.unique(seeds)) == 1:
            mode = "twelve_splits_from_one_random_state"
            splitter = GroupShuffleSplit(
                n_splits=expected_partitions,
                test_size=test_size,
                random_state=int(seeds[0]),
            )
            splits = list(
                splitter.split(np.zeros((n_rows, 1)), groups=group_ids)
            )
        else:
            raise ValueError(
                f"Pola random_state untuk rasio {ratio} tidak dikenali: {sorted(set(seeds))}. "
                "Audit dihentikan. Cocokkan rekonstruksi dengan scripts/02_experiment.py."
            )

        if len(splits) != len(rows):
            raise RuntimeError(f"Jumlah split hasil rekonstruksi tidak cocok pada {ratio}.")

        reconstruction_modes.append(f"{ratio}: {mode}")
        for (_, row), (train_idx, test_idx) in zip(rows.iterrows(), splits):
            expected_train = int(row["n_train"])
            expected_test = int(row["n_test"])
            if len(train_idx) != expected_train or len(test_idx) != expected_test:
                raise RuntimeError(
                    "Ukuran split hasil rekonstruksi tidak cocok. "
                    f"Rasio={ratio}, partition_id={row['partition_id']}, "
                    f"rekonstruksi train/test={len(train_idx)}/{len(test_idx)}, "
                    f"CSV={expected_train}/{expected_test}. "
                    "Periksa test_size, metode grouping, urutan dataset, dan algoritme split."
                )
            reconstructed.append({
                "ratio": ratio,
                "partition_id": str(row["partition_id"]),
                "random_state": int(row["random_state"]),
                "train_idx": np.asarray(train_idx, dtype=int),
                "test_idx": np.asarray(test_idx, dtype=int),
                "train_group_ids": set(group_ids[train_idx].tolist()),
                "test_group_ids": set(group_ids[test_idx].tolist()),
            })

    if len(reconstructed) != 36:
        raise RuntimeError(f"Diharapkan 36 partisi, ditemukan {len(reconstructed)}.")
    return reconstructed, "; ".join(reconstruction_modes)


def calculate_pairwise(partitions: list[dict], n_rows: int) -> pd.DataFrame:
    records = []
    for a, b in itertools.combinations(partitions, 2):
        test_a, test_b = set(a["test_idx"].tolist()), set(b["test_idx"].tolist())
        train_a, train_b = set(a["train_idx"].tolist()), set(b["train_idx"].tolist())
        shared_test = test_a & test_b
        union_test = test_a | test_b
        test_a_train_b = test_a & train_b
        test_b_train_a = test_b & train_a
        shared_test_groups = a["test_group_ids"] & b["test_group_ids"]

        f_a = len(test_a) / n_rows
        f_b = len(test_b) / n_rows
        expected_overlap_simple_random = len(test_a) * len(test_b) / n_rows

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
            "expected_test_overlap_simple_random": expected_overlap_simple_random,
            "observed_minus_expected_overlap": len(shared_test) - expected_overlap_simple_random,
            "test_fraction_a": f_a,
            "test_fraction_b": f_b,
        })
    return pd.DataFrame(records)


def summarize_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    grouped = pairs.groupby(["ratio_a", "ratio_b"], dropna=False)
    summary = grouped.agg(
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
        mean_expected_simple_random_overlap=("expected_test_overlap_simple_random", "mean"),
    ).reset_index()
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path,
        default=Path("dataset/raw/banknote_authentication.csv"),
        help="CSV dataset dengan urutan baris asli yang dipakai eksperimen.",
    )
    parser.add_argument(
        "--experiments", type=Path,
        default=Path("results/experiment/experiment_results.csv"),
        help="CSV hasil 108 eksperimen.",
    )
    parser.add_argument(
        "--features", nargs="+", default=DEFAULT_FEATURES,
        help="Empat kolom fitur yang dipakai membentuk duplicate groups.",
    )
    parser.add_argument(
        "--label", default="class",
        help="Kolom label untuk pemeriksaan konflik label pada grup identik.",
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("results/partition_dependence_audit"),
    )
    args = parser.parse_args()

    dataset_path = args.dataset.resolve()
    experiment_path = args.experiments.resolve()
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dataset_path}")
    if not experiment_path.is_file():
        raise FileNotFoundError(f"CSV eksperimen tidak ditemukan: {experiment_path}")

    data = pd.read_csv(dataset_path)
    experiment = pd.read_csv(experiment_path)
    feature_cols = resolve_columns(data, args.features)

    if data[feature_cols].isna().any().any():
        raise ValueError("Fitur dataset mengandung missing value; grouping dibatalkan.")

    # Group ID merepresentasikan observasi dengan empat fitur identik.
    group_index = pd.MultiIndex.from_frame(data[feature_cols])
    group_ids, unique_groups = pd.factorize(group_index, sort=False)

    label_col = None
    label_key = args.label.strip().lower()
    for col in data.columns:
        if str(col).strip().lower() == label_key:
            label_col = col
            break
    if label_col is not None:
        group_label_counts = data.assign(_group_id=group_ids).groupby("_group_id")[label_col].nunique()
        if (group_label_counts > 1).any():
            raise ValueError("Ada grup fitur identik dengan label berbeda. Aturan grouping perlu ditinjau.")

    partitions, reconstruction_mode = reconstruct_partitions(data, experiment, group_ids)
    pairs = calculate_pairwise(partitions, len(data))
    summary = summarize_pairs(pairs)

    run_dir = args.output_root / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True, exist_ok=False)

    membership = []
    for p in partitions:
        membership.append({
            "rasio": p["ratio"],
            "partition_id": p["partition_id"],
            "random_state": p["random_state"],
            "n_train": len(p["train_idx"]),
            "n_test": len(p["test_idx"]),
            "train_row_indices": json.dumps(p["train_idx"].tolist()),
            "test_row_indices": json.dumps(p["test_idx"].tolist()),
            "train_duplicate_group_ids": json.dumps(sorted(p["train_group_ids"])),
            "test_duplicate_group_ids": json.dumps(sorted(p["test_group_ids"])),
        })
    pd.DataFrame(membership).to_csv(run_dir / "partition_membership.csv", index=False)
    pairs.to_csv(run_dir / "pairwise_partition_overlap.csv", index=False)
    summary.to_csv(run_dir / "overlap_summary_by_ratio_pair.csv", index=False)

    validation = pd.DataFrame([{
        "n_dataset_rows": len(data),
        "n_unique_duplicate_groups": len(unique_groups),
        "n_partition_clusters": len(partitions),
        "n_pairwise_partition_comparisons": len(pairs),
        "all_reconstructed_sizes_match_experiment_csv": True,
        "grouping_columns": ",".join(map(str, feature_cols)),
        "label_conflict_check": "passed" if label_col else "not_run_label_column_not_found",
        "reconstruction_mode": reconstruction_mode,
        "scikit_learn_version": sklearn.__version__,
    }])
    validation.to_csv(run_dir / "reconstruction_validation.csv", index=False)

    manifest = {
        "status": "RECONSTRUCTION_AND_OVERLAP_AUDIT_COMPLETED",
        "dataset_path": str(dataset_path),
        "dataset_sha256": sha256_file(dataset_path),
        "experiment_results_path": str(experiment_path),
        "experiment_results_sha256": sha256_file(experiment_path),
        "n_dataset_rows": int(len(data)),
        "n_unique_duplicate_groups": int(len(unique_groups)),
        "n_partitions": int(len(partitions)),
        "pairwise_comparisons": int(len(pairs)),
        "grouping_columns": list(map(str, feature_cols)),
        "reconstruction_mode": reconstruction_mode,
        "scikit_learn_version": sklearn.__version__,
        "outputs": [
            "partition_membership.csv",
            "pairwise_partition_overlap.csv",
            "overlap_summary_by_ratio_pair.csv",
            "reconstruction_validation.csv",
        ],
        "warning": (
            "Valid only if dataset row order, feature-based duplicate grouping, "
            "GroupShuffleSplit version and random-state generation match the original experiment script."
        ),
    }
    (run_dir / "audit_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\nAUDIT REKONSTRUKSI PARTISI SELESAI")
    print(f"Dataset rows          : {len(data)}")
    print(f"Unique duplicate groups: {len(unique_groups)}")
    print(f"Partitions            : {len(partitions)}")
    print(f"Pairwise comparisons  : {len(pairs)}")
    print(f"Reconstruction mode   : {reconstruction_mode}")
    print(f"Output                : {run_dir.resolve()}")
    print("\nRingkasan overlap antarrasio:")
    print(summary.to_string(index=False))
    print(
        "\nCATATAN: bila algoritme rekonstruksi tidak identik dengan scripts/02_experiment.py, "
        "jangan gunakan hasil audit ini sebagai bukti final."
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[AUDIT ERROR] {exc}", file=sys.stderr)
        raise
