#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_inferential_analysis_v2.py

Analisis faktorial 3 x 3 untuk eksperimen SVM Banknote Authentication.

Desain:
- Faktor A: normalisasi (StandardScaler, MinMaxScaler, RobustScaler).
- Faktor B: rasio train:test (60:40, 70:30, 80:20).
- 12 partisi per rasio.
- Tiga metode normalisasi menggunakan partisi yang sama.
- Total: 108 baris eksperimen dan 36 cluster partisi.

Pendekatan inferensial:
- OLS faktorial dengan kovarians cluster-robust (CR1) untuk seluruh metrik.
- Unit cluster adalah rasio::partition_id.
- Uji efek utama/interaksi: Wald F dengan df1 = jumlah pembatasan
  dan df2 = jumlah cluster - 1. Ini pendekatan small-sample cluster
  yang transparan, bukan koreksi CR2/Satterthwaite.
- Kontras EMM: standard error cluster-robust, distribusi t dengan
  df = jumlah cluster dalam kelompok kontras - 1.
- Koreksi Bonferroni untuk perbandingan berpasangan dalam setiap keluarga.
- Training time dianalisis pada skala log.
- GEE binomial hanya diagnostik. Hasil tidak dipakai bila standard error,
  p-value, atau matriks kovarians tidak valid.

Catatan:
- Model linear untuk accuracy, precision, recall, dan F1 merupakan
  pendekatan pada respons terbatas [0,1]. Interpretasikan dengan hati-hati.
- Accuracy binomial dapat mengalami separasi/ceiling effect.
- Precision, recall, dan F1 tidak diperlakukan sebagai respons binomial
  langsung karena definisi penyebutnya berbeda.
- Uji simple effects tetap bersifat eksploratif apabila interaksi global
  tidak signifikan.
"""

from pathlib import Path
import ast
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.api as sm
import statsmodels.formula.api as smf

from patsy import dmatrix, build_design_matrices
from scipy.stats import chi2, f as f_dist, t as t_dist
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "results" / "experiment" / "experiment_results.csv"

OUTPUT_DIR = BASE_DIR / "results" / "inferential_analysis_v2"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESIDUAL_DIR = OUTPUT_DIR / "residuals"

for folder in (OUTPUT_DIR, FIGURE_DIR, RESIDUAL_DIR):
    folder.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05

NORMALIZATION_ORDER = [
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
]
RATIO_ORDER = ["60:40", "70:30", "80:20"]

METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "training_time",
]

MODEL_FORMULA = "response ~ C(normalisasi, Sum) * C(rasio, Sum)"
DESIGN_FORMULA = "1 + C(normalisasi, Sum) * C(rasio, Sum)"


# ============================================================
# 2. UTILITAS
# ============================================================

def section(title):
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def save_csv(frame, filename):
    path = OUTPUT_DIR / filename
    frame.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def parse_confusion_matrix(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    matrix = np.asarray(value, dtype=int)
    if matrix.shape != (2, 2):
        raise ValueError(f"Confusion matrix harus 2x2, ditemukan {matrix.shape}.")
    if (matrix < 0).any():
        raise ValueError("Confusion matrix tidak boleh berisi angka negatif.")
    return matrix


def finite_positive_semidefinite(matrix, tolerance=1e-10):
    """Validasi kovarians: finite, simetris, diagonal nonnegatif, PSD."""
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False
    if not np.isfinite(matrix).all():
        return False
    if not np.allclose(matrix, matrix.T, atol=1e-8, rtol=1e-6):
        return False
    if np.any(np.diag(matrix) < -tolerance):
        return False
    eigenvalues = np.linalg.eigvalsh((matrix + matrix.T) / 2)
    return bool(np.min(eigenvalues) >= -tolerance)


# ============================================================
# 3. MEMUAT DAN MEMVALIDASI DATA
# ============================================================

def prepare_data():
    section("1. MEMUAT DAN MEMVALIDASI DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"File input tidak ditemukan:\n{INPUT_FILE}\n"
            "Pastikan skrip berada di folder scripts/ dan hasil eksperimen "
            "tersimpan di results/experiment/experiment_results.csv."
        )

    df = pd.read_csv(INPUT_FILE)

    required = [
        "partition_id", "normalisasi", "rasio",
        "n_train", "n_test", "accuracy", "precision",
        "recall", "f1_score", "training_time", "confusion_matrix",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    numeric = [
        "n_train", "n_test", "accuracy", "precision",
        "recall", "f1_score", "training_time",
    ]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if df[required].isna().any().any():
        bad = df[required].columns[df[required].isna().any()].tolist()
        raise ValueError(f"Nilai kosong/invalid ditemukan pada kolom: {bad}")

    if (df["n_test"] <= 0).any() or (df["training_time"] <= 0).any():
        raise ValueError("n_test dan training_time harus lebih besar dari nol.")

    unknown_norm = set(df["normalisasi"].astype(str)) - set(NORMALIZATION_ORDER)
    unknown_ratio = set(df["rasio"].astype(str)) - set(RATIO_ORDER)
    if unknown_norm or unknown_ratio:
        raise ValueError(
            f"Kategori tidak dikenal. normalisasi={unknown_norm}; rasio={unknown_ratio}"
        )

    for col in ("accuracy", "precision", "recall", "f1_score"):
        if not df[col].between(0, 1).all():
            raise ValueError(f"{col} harus berada pada rentang 0 sampai 1.")

    df["normalisasi"] = pd.Categorical(
        df["normalisasi"], categories=NORMALIZATION_ORDER, ordered=True
    )
    df["rasio"] = pd.Categorical(
        df["rasio"], categories=RATIO_ORDER, ordered=True
    )

    # partition_id dapat berulang antar-rasio. Rasio menjadi bagian ID cluster.
    df["partition_group"] = (
        df["rasio"].astype(str) + "::" + df["partition_id"].astype(str)
    )

    matrices = df["confusion_matrix"].apply(parse_confusion_matrix)
    df["correct"] = matrices.apply(lambda m: int(m[0, 0] + m[1, 1]))
    df["cm_total"] = matrices.apply(lambda m: int(m.sum()))
    df["incorrect"] = df["n_test"] - df["correct"]

    if (df["cm_total"] != df["n_test"]).any():
        raise ValueError("Jumlah confusion matrix tidak sama dengan n_test.")
    if (df["incorrect"] < 0).any():
        raise ValueError("Jumlah prediksi benar melebihi jumlah data uji.")

    acc_recomputed = df["correct"] / df["n_test"]
    if not np.allclose(acc_recomputed, df["accuracy"], atol=1e-6, rtol=0):
        raise ValueError("Accuracy tidak konsisten dengan confusion matrix.")

    # Setiap cluster harus memiliki tepat tiga scaler, satu untuk tiap metode.
    cluster_sizes = df.groupby("partition_group", observed=True).size()
    scaler_per_cluster = df.groupby(
        "partition_group", observed=True
    )["normalisasi"].nunique()

    if not (cluster_sizes == 3).all():
        raise ValueError(
            "Setiap cluster harus memiliki tepat tiga baris, satu per normalisasi."
        )
    if not (scaler_per_cluster == 3).all():
        raise ValueError("Ada cluster yang tidak memiliki ketiga metode normalisasi.")

    cell_counts = df.groupby(
        ["normalisasi", "rasio"], observed=False
    ).size()

    print(f"Jumlah baris eksperimen : {len(df)}")
    print(f"Jumlah kombinasi        : {len(cell_counts)}")
    print(f"Jumlah cluster          : {df['partition_group'].nunique()}")
    print("\nJumlah observasi per kombinasi:")
    print(cell_counts)

    if len(df) != 108:
        warnings.warn(f"Ditemukan {len(df)} baris, bukan 108.")
    if df["partition_group"].nunique() != 36:
        warnings.warn(
            f"Ditemukan {df['partition_group'].nunique()} cluster, bukan 36."
        )
    if not (cell_counts == 12).all():
        warnings.warn("Tidak semua kombinasi memiliki 12 replikasi.")

    validation = pd.DataFrame([{
        "n_rows": len(df),
        "n_treatments": len(cell_counts),
        "n_clusters": df["partition_group"].nunique(),
        "all_clusters_have_3_scalers": bool((cluster_sizes == 3).all()),
        "all_cells_have_12_repetitions": bool((cell_counts == 12).all()),
        "confusion_matrices_valid": True,
        "accuracy_matches_confusion_matrix": True,
    }])
    save_csv(validation, "data_design_validation.csv")
    print("\nValidasi confusion matrix dan struktur cluster: BERHASIL")
    return df


# ============================================================
# 4. DESKRIPTIF DAN VISUALISASI
# ============================================================

def descriptive_analysis(df):
    section("2. ANALISIS DESKRIPTIF")

    for metric in METRICS:
        summary = (
            df.groupby(["normalisasi", "rasio"], observed=False)[metric]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
        save_csv(summary, f"descriptive_{metric}.csv")

        plt.figure(figsize=(9, 5.5))
        sns.lineplot(
            data=summary,
            x="rasio",
            y="mean",
            hue="normalisasi",
            marker="o",
            linewidth=2,
        )
        plt.title(f"Interaction Plot: {metric.replace('_', ' ').title()}")
        plt.xlabel("Rasio train:test")
        plt.ylabel("Rata-rata " + metric.replace("_", " "))
        plt.grid(True, linestyle=":", alpha=0.4)
        plt.tight_layout()
        path = FIGURE_DIR / f"interaction_{metric}.png"
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[SAVED] {path}")

    main_norm = df.groupby("normalisasi", observed=False)[METRICS].mean().reset_index()
    main_ratio = df.groupby("rasio", observed=False)[METRICS].mean().reset_index()
    save_csv(main_norm, "descriptive_main_effect_normalisasi.csv")
    save_csv(main_ratio, "descriptive_main_effect_rasio.csv")


# ============================================================
# 5. GEE BINOMIAL, DIAGNOSTIK SAJA
# ============================================================

def gee_accuracy_diagnostic(df):
    section("3. GEE BINOMIAL DIAGNOSTIK ACCURACY")

    exog = dmatrix(DESIGN_FORMULA, data=df, return_type="dataframe")
    endog = np.column_stack([
        df["correct"].to_numpy(dtype=int),
        df["incorrect"].to_numpy(dtype=int),
    ])

    record = {
        "model": "GEE grouped-binomial",
        "status": "not_run",
        "numerically_valid": False,
        "valid_for_inference": False,
        "params_finite": False,
        "covariance_valid": False,
        "standard_errors_valid": False,
        "pvalues_finite": False,
        "message": "",
    }

    try:
        model = sm.GEE(
            endog=endog,
            exog=exog,
            groups=df["partition_group"],
            family=sm.families.Binomial(),
            cov_struct=Exchangeable(),
        )
        result = model.fit(maxiter=200)

        params = np.asarray(result.params, dtype=float)
        covariance = np.asarray(result.cov_params(), dtype=float)
        standard_errors = np.asarray(result.bse, dtype=float)
        pvalues = np.asarray(result.pvalues, dtype=float)

        record["params_finite"] = bool(np.isfinite(params).all())
        record["covariance_valid"] = finite_positive_semidefinite(covariance)
        record["standard_errors_valid"] = bool(
            np.isfinite(standard_errors).all()
            and np.all(standard_errors > 0)
        )
        record["pvalues_finite"] = bool(
            np.isfinite(pvalues).all()
            and np.all((pvalues >= 0) & (pvalues <= 1))
        )

        valid = all([
            record["params_finite"],
            record["covariance_valid"],
            record["standard_errors_valid"],
            record["pvalues_finite"],
        ])

        with open(OUTPUT_DIR / "gee_accuracy_summary.txt", "w", encoding="utf-8") as f:
            f.write(str(result.summary()))

        if valid:
            record["status"] = "diagnostically_valid"
            record["numerically_valid"] = True
            record["valid_for_inference"] = False
            record["message"] = (
                "Pemeriksaan numerik lolos. GEE tetap disimpan sebagai "
                "diagnostik dan tidak digunakan sebagai dasar inferensi utama."
            )
            print(result.summary())
        else:
            record["status"] = "unstable"
            record["numerically_valid"] = False
            record["valid_for_inference"] = False
            record["message"] = (
                "GEE tidak lolos pemeriksaan: satu atau lebih koefisien, "
                "kovarians, standard error, atau p-value tidak valid. "
                "Hasil GEE tidak digunakan untuk inferensi."
            )
            print("[WARNING]", record["message"])

    except Exception as exc:
        record["status"] = "failed"
        record["message"] = str(exc)
        print("[WARNING] GEE gagal:", exc)

    save_csv(pd.DataFrame([record]), "gee_accuracy_diagnostic.csv")
    return record


# ============================================================
# 6. MODEL FAKTORIAL OLS CLUSTER-ROBUST
# ============================================================

def fit_cluster_model(df, metric):
    data = df.copy()

    if metric == "training_time":
        data["response"] = np.log(data[metric].astype(float))
        response_scale = "log"
    else:
        data["response"] = data[metric].astype(float)
        response_scale = "original_0_to_1"

    model = smf.ols(MODEL_FORMULA, data=data)

    # CR1 dengan koreksi sampel terbatas bawaan statsmodels.
    result = model.fit(
        cov_type="cluster",
        cov_kwds={
            "groups": data["partition_group"],
            "use_correction": True,
        },
        use_t=True,
    )

    parameter_names = list(result.params.index)
    covariance = result.cov_params().loc[
        parameter_names, parameter_names
    ].to_numpy(dtype=float)

    if not finite_positive_semidefinite(covariance, tolerance=1e-8):
        raise RuntimeError(
            f"Kovarians cluster-robust tidak valid untuk metrik {metric}."
        )

    metadata = {
        "metric": metric,
        "model": "OLS_cluster_robust_CR1",
        "response_scale": response_scale,
        "n_observations": len(data),
        "n_clusters": data["partition_group"].nunique(),
        "cluster_df_used": data["partition_group"].nunique() - 1,
        "covariance_type": "cluster",
        "use_correction": True,
        "covariance_valid": True,
        "r_squared": float(result.rsquared),
        "adjusted_r_squared": float(result.rsquared_adj),
        "warning": (
            "Inferensi menggunakan pendekatan F/t dengan df cluster-1. "
            "Bukan CR2/Satterthwaite atau wild cluster bootstrap."
        ),
    }

    return data, result, metadata


# ============================================================
# 7. UJI WALD F UNTUK EFEK UTAMA DAN INTERAKSI
# ============================================================

def factorial_wald_f(result, data, metric):
    """
    Wald F per term:
      W = beta' [R V R']^-1 beta
      F = W / q
      df1 = q
      df2 = jumlah cluster - 1

    df2 cluster-1 merupakan pendekatan konservatif sederhana.
    """
    design = dmatrix(DESIGN_FORMULA, data, return_type="dataframe")
    design_info = design.design_info
    names = list(result.params.index)
    params = result.params.to_numpy(dtype=float)
    covariance = result.cov_params().loc[names, names].to_numpy(dtype=float)
    name_index = {name: i for i, name in enumerate(names)}
    df2 = int(data["partition_group"].nunique() - 1)

    rows = []
    for term, term_slice in design_info.term_name_slices.items():
        if term == "Intercept":
            continue

        term_names = list(design_info.column_names[term_slice])
        indices = [name_index[name] for name in term_names]
        beta = params[indices]
        cov_term = covariance[np.ix_(indices, indices)]
        q = len(indices)

        valid_cov = finite_positive_semidefinite(cov_term, tolerance=1e-8)
        if not valid_cov or df2 <= 0:
            wald = f_stat = p_value = np.nan
            status = "invalid_covariance_or_df"
        else:
            eigenvalues = np.linalg.eigvalsh((cov_term + cov_term.T) / 2)
            rank = int(np.sum(eigenvalues > 1e-10))
            if rank < q:
                wald = f_stat = p_value = np.nan
                status = "singular_term_covariance"
            else:
                wald = float(beta.T @ np.linalg.solve(cov_term, beta))
                f_stat = wald / q
                p_value = float(f_dist.sf(f_stat, q, df2))
                status = "ok"

        rows.append({
            "metric": metric,
            "effect": term,
            "wald_statistic": wald,
            "f_statistic": f_stat,
            "df1": q,
            "df2_cluster_minus_1": df2,
            "p_value": p_value,
            "alpha": ALPHA,
            "significant": bool(p_value < ALPHA) if np.isfinite(p_value) else False,
            "status": status,
            "covariance_type": "CR1_cluster",
        })

    return pd.DataFrame(rows)


# ============================================================
# 8. EMM DAN KONTRAS BERPASANGAN
# ============================================================

def emm_design_vectors(design_info, factor, fixed_value=None):
    rows = []
    if factor == "normalisasi":
        for norm in NORMALIZATION_ORDER:
            ratios = [fixed_value] if fixed_value else RATIO_ORDER
            for ratio in ratios:
                rows.append({"normalisasi": norm, "rasio": ratio})
        levels = NORMALIZATION_ORDER
    elif factor == "rasio":
        for ratio in RATIO_ORDER:
            norms = [fixed_value] if fixed_value else NORMALIZATION_ORDER
            for norm in norms:
                rows.append({"normalisasi": norm, "rasio": ratio})
        levels = RATIO_ORDER
    else:
        raise ValueError("factor harus normalisasi atau rasio.")

    grid = pd.DataFrame(rows)
    grid["normalisasi"] = pd.Categorical(
        grid["normalisasi"], categories=NORMALIZATION_ORDER, ordered=True
    )
    grid["rasio"] = pd.Categorical(
        grid["rasio"], categories=RATIO_ORDER, ordered=True
    )

    matrix = np.asarray(
        build_design_matrices([design_info], grid)[0], dtype=float
    )
    vectors = {}
    factor_values = grid[factor].astype(str).to_numpy()

    for level in levels:
        vectors[level] = matrix[factor_values == level].mean(axis=0)

    return vectors


def pairwise_contrasts(
    result, data, design_info, metric, factor, fixed_value=None
):
    names = list(result.params.index)
    beta = result.params.to_numpy(dtype=float)
    covariance = result.cov_params().loc[names, names].to_numpy(dtype=float)

    vectors = emm_design_vectors(design_info, factor, fixed_value)
    design_names = list(design_info.column_names)
    if names != design_names:
        order = [design_names.index(name) for name in names]
        vectors = {key: value[order] for key, value in vectors.items()}

    # Untuk simple effect dalam satu rasio, hanya 12 cluster yang relevan.
    if factor == "normalisasi" and fixed_value is not None:
        relevant = data.loc[data["rasio"].astype(str) == fixed_value]
    else:
        relevant = data

    n_clusters = relevant["partition_group"].nunique()
    df_t = n_clusters - 1
    levels = list(vectors)
    rows = []

    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            a, b = levels[i], levels[j]
            contrast = vectors[a] - vectors[b]
            estimate = float(contrast @ beta)
            variance = float(contrast @ covariance @ contrast.T)

            if not np.isfinite(variance) or variance <= 0 or df_t <= 0:
                se = statistic = p_raw = np.nan
            else:
                se = float(np.sqrt(variance))
                statistic = estimate / se
                p_raw = float(2 * t_dist.sf(abs(statistic), df_t))

            row = {
                "metric": metric,
                "factor": factor,
                "scope": "marginal" if fixed_value is None else "simple_effect",
                "fixed_value": "all_levels" if fixed_value is None else fixed_value,
                "comparison": f"{a} vs {b}",
                "level_1": a,
                "level_2": b,
                "estimate_difference_model_scale": estimate,
                "standard_error_cluster_robust": se,
                "t_statistic": statistic,
                "df_clusters_minus_1": df_t,
                "n_clusters_for_contrast": n_clusters,
                "p_raw": p_raw,
            }

            if metric == "training_time" and np.isfinite(estimate):
                row["geometric_mean_time_ratio_level1_level2"] = float(np.exp(estimate))
            else:
                row["geometric_mean_time_ratio_level1_level2"] = np.nan

            rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    # Koreksi Bonferroni dilakukan dalam satu keluarga kontras:
    # tiga perbandingan pada satu efek/fixed_value.
    valid = out["p_raw"].notna()
    out["p_bonferroni_within_family"] = np.nan
    out["significant_bonferroni"] = False

    if valid.any():
        adjusted = multipletests(
            out.loc[valid, "p_raw"].to_numpy(),
            alpha=ALPHA,
            method="bonferroni",
        )[1]
        out.loc[valid, "p_bonferroni_within_family"] = adjusted
        out.loc[valid, "significant_bonferroni"] = adjusted < ALPHA

    return out


# ============================================================
# 9. DIAGNOSTIK RESIDUAL DAN ANALISIS PER METRIK
# ============================================================

def residual_diagnostics(data, result, metric):
    fitted = np.asarray(result.fittedvalues, dtype=float)
    residual = np.asarray(result.resid, dtype=float)

    residual_df = pd.DataFrame({
        "fitted": fitted,
        "residual": residual,
        "partition_group": data["partition_group"].astype(str).to_numpy(),
        "normalisasi": data["normalisasi"].astype(str).to_numpy(),
        "rasio": data["rasio"].astype(str).to_numpy(),
    })
    residual_df.to_csv(RESIDUAL_DIR / f"residuals_{metric}.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=residual_df, x="fitted", y="residual")
    plt.axhline(0, linestyle="--")
    plt.title(f"Residual vs Fitted: {metric}")
    plt.xlabel("Fitted value")
    plt.ylabel("Residual")
    plt.grid(True, linestyle=":", alpha=0.35)
    plt.tight_layout()
    path = FIGURE_DIR / f"residual_plot_{metric}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def analyze_metric(df, metric):
    section(f"4. MODEL FAKTORIAL: {metric.upper()}")

    data, result, metadata = fit_cluster_model(df, metric)
    print(result.summary())

    with open(
        OUTPUT_DIR / f"{metric}_model_summary.txt",
        "w",
        encoding="utf-8",
    ) as f:
        f.write(str(result.summary()))

    design = dmatrix(DESIGN_FORMULA, data, return_type="dataframe")
    design_info = design.design_info

    effects = factorial_wald_f(result, data, metric)
    save_csv(effects, f"{metric}_factorial_wald_effects.csv")

    save_csv(pd.DataFrame([metadata]), f"{metric}_model_diagnostics.csv")

    main_frames = []
    for factor in ("normalisasi", "rasio"):
        contrast = pairwise_contrasts(
            result, data, design_info, metric, factor
        )
        if not contrast.empty:
            main_frames.append(contrast)

    if main_frames:
        save_csv(
            pd.concat(main_frames, ignore_index=True),
            f"{metric}_posthoc_main.csv",
        )

    simple_frames = []
    # Normalisasi dibandingkan pada setiap rasio.
    for ratio in RATIO_ORDER:
        frame = pairwise_contrasts(
            result, data, design_info, metric,
            factor="normalisasi", fixed_value=ratio,
        )
        if not frame.empty:
            simple_frames.append(frame)

    # Rasio dibandingkan pada setiap metode normalisasi.
    for norm in NORMALIZATION_ORDER:
        frame = pairwise_contrasts(
            result, data, design_info, metric,
            factor="rasio", fixed_value=norm,
        )
        if not frame.empty:
            simple_frames.append(frame)

    if simple_frames:
        save_csv(
            pd.concat(simple_frames, ignore_index=True),
            f"{metric}_simple_effects.csv",
        )

    residual_diagnostics(data, result, metric)
    return effects, metadata


# ============================================================
# 10. KONSOLIDASI DAN KOREKSI LINTAS METRIK
# ============================================================

def consolidate_results(effect_frames, diagnostic_frames):
    if effect_frames:
        all_effects = pd.concat(effect_frames, ignore_index=True)

        # Koreksi Holm tambahan per jenis efek di lima metrik.
        all_effects["p_holm_across_metrics_same_effect"] = np.nan
        for effect, idx in all_effects.groupby("effect").groups.items():
            valid_idx = [
                i for i in idx
                if pd.notna(all_effects.loc[i, "p_value"])
            ]
            if valid_idx:
                adjusted = multipletests(
                    all_effects.loc[valid_idx, "p_value"].to_numpy(),
                    alpha=ALPHA,
                    method="holm",
                )[1]
                all_effects.loc[
                    valid_idx, "p_holm_across_metrics_same_effect"
                ] = adjusted

        save_csv(all_effects, "all_metrics_factorial_wald_effects.csv")

    if diagnostic_frames:
        save_csv(
            pd.DataFrame(diagnostic_frames),
            "all_metrics_model_diagnostics.csv",
        )


# ============================================================
# 11. PROGRAM UTAMA
# ============================================================

def main():
    section("ANALISIS INFERENSIAL FAKTORIAL 3 x 3: VERSI 2")
    print("Input :", INPUT_FILE)
    print("Output:", OUTPUT_DIR)

    df = prepare_data()
    descriptive_analysis(df)

    gee_record = gee_accuracy_diagnostic(df)

    all_effects = []
    all_diagnostics = []

    for metric in METRICS:
        try:
            effects, diagnostics = analyze_metric(df, metric)
            all_effects.append(effects)
            all_diagnostics.append(diagnostics)
        except Exception as exc:
            print(f"[ERROR] Analisis {metric} gagal: {exc}")
            with open(
                OUTPUT_DIR / f"{metric}_analysis_error.txt",
                "w",
                encoding="utf-8",
            ) as f:
                f.write(repr(exc))

    consolidate_results(all_effects, all_diagnostics)

    section("ANALISIS SELESAI")
    print("Folder hasil :", OUTPUT_DIR)
    print("Folder grafik:", FIGURE_DIR)
    print("Status GEE   :", gee_record["status"])
    print("GEE numerically valid:", gee_record["numerically_valid"])
    print("GEE digunakan untuk inferensi:", gee_record["valid_for_inference"])
    print("\nFile utama:")
    for filename in [
        "data_design_validation.csv",
        "gee_accuracy_diagnostic.csv",
        "all_metrics_factorial_wald_effects.csv",
        "all_metrics_model_diagnostics.csv",
        "accuracy_posthoc_main.csv",
        "accuracy_simple_effects.csv",
    ]:
        path = OUTPUT_DIR / filename
        if path.exists():
            print(" -", path.name)

    print(
        "\nCATATAN: Periksa diagnostik model dan interpretasikan p-value "
        "dengan mempertimbangkan 36 cluster, ceiling effect, dan respons "
        "metrik klasifikasi yang terbatas."
    )


if __name__ == "__main__":
    warnings.filterwarnings("default", category=RuntimeWarning)
    main()
