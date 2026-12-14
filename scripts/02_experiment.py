"""
02_experiment.py

Eksperimen faktorial:
Pengaruh Metode Normalisasi dan Rasio Data Pelatihan
terhadap Kinerja Klasifikasi Banknote menggunakan SVM.

Faktor A:
- StandardScaler
- MinMaxScaler
- RobustScaler

Faktor B:
- 60:40
- 70:30
- 80:20

Replikasi:
- 12 kali setiap kombinasi perlakuan

Total:
3 x 3 x 12 = 108 eksperimen

Strategi pembagian:
- Group-aware splitting untuk mencegah kebocoran
  observasi identik antara training dan testing.
- Pemilihan kandidat split berdasarkan kedekatan
  ukuran partisi dan proporsi kelas.
- Partisi yang sama digunakan oleh ketiga scaler.
"""

import sys
import time
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler
)
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ============================================================
# 1. KONFIGURASI DIREKTORI
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    NORMALIZATION_METHODS,
    TRAIN_TEST_RATIOS,
    N_REPETITIONS,
    RANDOM_STATE_BASE,
    SVM_CONFIG
)

DATASET_PATH = (
    ROOT_DIR /
    "dataset" /
    "raw" /
    "banknote_authentication.csv"
)

OUTPUT_DIR = (
    ROOT_DIR /
    "results" /
    "experiment"
)

OUTPUT_PATH = OUTPUT_DIR / "experiment_results.csv"


# ============================================================
# 2. KONFIGURASI FITUR DAN TARGET
# ============================================================

FEATURES = [
    "variance",
    "skewness",
    "curtosis",
    "entropy"
]

TARGET = "class"

SCALER_MAP = {
    "StandardScaler": StandardScaler,
    "MinMaxScaler": MinMaxScaler,
    "RobustScaler": RobustScaler
}

N_SPLIT_CANDIDATES = 1000


# ============================================================
# 3. MEMUAT DATASET
# ============================================================

def load_dataset():

    print("\n" + "=" * 65)
    print("MEMUAT DATASET BANKNOTE AUTHENTICATION")
    print("=" * 65)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    required_columns = FEATURES + [TARGET]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom dataset tidak lengkap: {missing_columns}"
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Dataset mengandung missing values."
        )

    if not np.isfinite(
        df[FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Dataset mengandung nilai tak hingga."
        )

    X = df[FEATURES].astype(float)
    y = df[TARGET]

    if y.nunique() != 2:
        raise ValueError(
            "Penelitian ini mengharapkan dua kelas target."
        )

    print(f"Jumlah observasi : {len(df)}")
    print(f"Jumlah fitur     : {len(FEATURES)}")
    print(f"Jumlah kelas     : {y.nunique()}")

    print("\nDistribusi kelas:")
    print(y.value_counts().sort_index())

    return X, y


# ============================================================
# 4. MEMBUAT KELOMPOK DUPLIKASI
# ============================================================

def create_duplicate_groups(X, y):

    """
    Baris dengan empat fitur dan label identik
    ditempatkan dalam kelompok yang sama.

    Semua anggota kelompok harus masuk ke partisi
    training atau testing yang sama.
    """

    data = X.copy()
    data[TARGET] = y.to_numpy()

    groups, unique_groups = pd.factorize(
        pd.MultiIndex.from_frame(data),
        sort=False
    )

    print("\n" + "=" * 65)
    print("PEMERIKSAAN KELOMPOK DUPLIKASI")
    print("=" * 65)

    print(f"Jumlah observasi       : {len(groups)}")
    print(f"Jumlah kelompok unik   : {len(unique_groups)}")
    print(f"Kelompok duplikasi     : {len(groups) - len(unique_groups)}")

    return groups


# ============================================================
# 5. MEMBUAT PARTISI GROUP-AWARE
# ============================================================

def generate_group_split(
    X,
    y,
    groups,
    test_size,
    random_state,
    used_partitions=None
):

    """
    Menghasilkan satu partisi training-testing.

    GroupShuffleSplit menghasilkan kandidat berdasarkan
    kelompok. Kandidat terbaik dipilih berdasarkan:

    1. Kedekatan proporsi ukuran test dengan target.
    2. Kedekatan distribusi kelas train dengan distribusi asli.
    3. Kedekatan distribusi kelas test dengan distribusi asli.

    Kandidat yang menghasilkan kelas tidak lengkap
    pada train atau test akan dilewati.
    """

    if used_partitions is None:
        used_partitions = set()

    splitter = GroupShuffleSplit(
        n_splits=N_SPLIT_CANDIDATES,
        test_size=test_size,
        random_state=random_state
    )

    classes = np.sort(y.unique())

    overall_distribution = (
        y.value_counts(normalize=True)
        .reindex(classes, fill_value=0)
        .to_numpy()
    )

    best_score = float("inf")
    best_split = None
    best_signature = None

    for train_idx, test_idx in splitter.split(
        X,
        y,
        groups
    ):

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        # Pastikan seluruh kelas terdapat pada train dan test.
        if y_train.nunique() != len(classes):
            continue

        if y_test.nunique() != len(classes):
            continue

        # Hindari partisi test yang identik antarulangan.
        signature = tuple(sorted(set(groups[test_idx])))

        if signature in used_partitions:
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

        size_error = abs(
            actual_test_ratio - test_size
        )

        train_class_error = np.abs(
            train_distribution - overall_distribution
        ).mean()

        test_class_error = np.abs(
            test_distribution - overall_distribution
        ).mean()

        score = (
            size_error
            + 2 * train_class_error
            + 2 * test_class_error
        )

        if score < best_score:

            best_score = score

            best_split = (
                train_idx,
                test_idx
            )

            best_signature = signature

    if best_split is None:
        raise RuntimeError(
            "Tidak ditemukan partisi yang memenuhi kriteria. "
            "Pertimbangkan menambah jumlah kandidat split "
            "atau memeriksa distribusi kelompok."
        )

    used_partitions.add(best_signature)

    return best_split


# ============================================================
# 6. MEMBUAT MODEL SVM
# ============================================================

def create_svm_model():

    return SVC(
        kernel=SVM_CONFIG["kernel"],
        C=SVM_CONFIG["C"],
        gamma=SVM_CONFIG["gamma"],
        class_weight=SVM_CONFIG["class_weight"]
    )


# ============================================================
# 7. MENJALANKAN SATU EKSPERIMEN
# ============================================================

def run_single_experiment(
    X,
    y,
    train_idx,
    test_idx,
    normalization,
    ratio_label,
    split_id,
    random_state,
    partition_id
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # --------------------------------------------------------
    # Normalisasi
    # Fit hanya menggunakan data training.
    # --------------------------------------------------------

    scaler = SCALER_MAP[normalization]()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)

    # --------------------------------------------------------
    # Pelatihan SVM
    # --------------------------------------------------------

    model = create_svm_model()

    start_time = time.perf_counter()

    model.fit(
        X_train_scaled,
        y_train
    )

    training_time = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Prediksi
    # --------------------------------------------------------

    y_pred = model.predict(X_test_scaled)

    # --------------------------------------------------------
    # Evaluasi
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    precision = precision_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        average="macro",
        zero_division=0
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.sort(y.unique())
    )

    # --------------------------------------------------------
    # Hasil eksperimen
    # --------------------------------------------------------

    result = {

        "split_id": split_id,

        "partition_id": partition_id,

        "normalisasi": normalization,

        "rasio": ratio_label,

        "random_state": random_state,

        "n_train": len(train_idx),

        "n_test": len(test_idx),

        "actual_train_ratio": (
            len(train_idx) / len(X)
        ),

        "actual_test_ratio": (
            len(test_idx) / len(X)
        ),

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1_score": f1,

        "training_time": training_time,

        "confusion_matrix": json.dumps(
            cm.tolist()
        )
    }

    return result


# ============================================================
# 8. EKSEKUSI EKSPERIMEN FAKTORIAL
# ============================================================

def run_experiments():

    X, y = load_dataset()

    groups = create_duplicate_groups(X, y)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    total_experiments = (
        len(NORMALIZATION_METHODS)
        * len(TRAIN_TEST_RATIOS)
        * N_REPETITIONS
    )

    experiment_counter = 0

    print("\n" + "=" * 65)
    print("MEMULAI EKSPERIMEN FAKTORIAL SVM")
    print("=" * 65)

    print(
        f"Total eksperimen yang direncanakan: "
        f"{total_experiments}"
    )

    ratio_index = 0

    for ratio_label, test_size in TRAIN_TEST_RATIOS.items():

        ratio_index += 1

        print("\n" + "-" * 65)
        print(f"RASIO DATA: {ratio_label}")
        print("-" * 65)

        used_partitions = set()

        for split_id in range(
            1,
            N_REPETITIONS + 1
        ):

            random_state = (
                RANDOM_STATE_BASE
                + ratio_index * 100
                + split_id
            )

            partition_id = (
                f"{ratio_label}_rep_{split_id:02d}"
            )

            # ------------------------------------------------
            # Membuat satu partisi untuk semua scaler.
            # ------------------------------------------------

            train_idx, test_idx = generate_group_split(
                X=X,
                y=y,
                groups=groups,
                test_size=test_size,
                random_state=random_state,
                used_partitions=used_partitions
            )

            # ------------------------------------------------
            # Pemeriksaan kebocoran kelompok.
            # ------------------------------------------------

            train_groups = set(groups[train_idx])
            test_groups = set(groups[test_idx])

            if train_groups.intersection(test_groups):
                raise RuntimeError(
                    "Ditemukan kebocoran kelompok duplikasi!"
                )

            print(
                f"\nPartisi {partition_id}: "
                f"Train={len(train_idx)}, "
                f"Test={len(test_idx)}, "
                f"Rasio aktual={len(test_idx)/len(X):.4f}"
            )

            # ------------------------------------------------
            # Tiga metode normalisasi.
            # ------------------------------------------------

            for normalization in NORMALIZATION_METHODS:

                experiment_counter += 1

                result = run_single_experiment(
                    X=X,
                    y=y,
                    train_idx=train_idx,
                    test_idx=test_idx,
                    normalization=normalization,
                    ratio_label=ratio_label,
                    split_id=split_id,
                    random_state=random_state,
                    partition_id=partition_id
                )

                results.append(result)

                print(
                    f"[{experiment_counter}/{total_experiments}] "
                    f"{normalization:<16} "
                    f"Accuracy={result['accuracy']:.4f} "
                    f"F1={result['f1_score']:.4f} "
                    f"Time={result['training_time']:.4f}s"
                )

    # ========================================================
    # 9. MENYIMPAN HASIL
    # ========================================================

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n" + "=" * 65)
    print("EKSPERIMEN SELESAI")
    print("=" * 65)

    print(
        f"Jumlah hasil eksperimen: {len(results_df)}"
    )

    print(
        f"File hasil: {OUTPUT_PATH}"
    )

    print("\nRingkasan Accuracy:")

    summary = (
        results_df
        .groupby(
            ["normalisasi", "rasio"]
        )["accuracy"]
        .agg(["count", "mean", "std"])
        .round(4)
    )

    print(summary)

    print("\nPemeriksaan jumlah kombinasi:")

    print(
        results_df.groupby(
            ["normalisasi", "rasio"]
        ).size()
    )

    print("\n" + "=" * 65)


# ============================================================
# 10. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    run_experiments()
