#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
06_inferential_analysis.py

Analisis faktorial 3 x 3 untuk eksperimen SVM Banknote Authentication.

Faktor A : normalisasi (StandardScaler, MinMaxScaler, RobustScaler)
Faktor B : rasio data (60:40, 70:30, 80:20)
Replikasi: 12 partisi per rasio
Total    : 108 baris eksperimen

Analisis:
1. Validasi data dan confusion matrix.
2. GEE Binomial sebagai analisis diagnostik accuracy.
3. Model faktorial untuk semua metrik:
   - MixedLM dengan random intercept partisi jika dapat diestimasi stabil.
   - OLS dengan cluster-robust covariance sebagai fallback.
4. Wald chi-square test untuk efek utama dan interaksi.
5. Estimated marginal means dan kontras berpasangan.
6. Koreksi Bonferroni dan pendekatan Tukey studentized-range.
7. Simple effects.
8. Interaction plot dan residual plot.

Penting:
- Hasil GEE dengan NaN atau kovarians tidak valid ditandai tidak layak
  untuk inferensi.
- Accuracy, precision, recall, dan F1 berada pada rentang 0-1 dan
  menunjukkan ceiling effect. Model linear untuk metrik tersebut
  merupakan pendekatan analisis, bukan model binomial ideal untuk
  semua metrik.
- Tukey pada skrip ini adalah pendekatan studentized-range atas
  kontras EMM, bukan prosedur Tukey-Kramer eksak untuk MixedLM.
- OLS cluster-robust menggunakan partisi sebagai cluster. Inferensi
  dengan 36 cluster tetap perlu ditafsirkan hati-hati.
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

from statsmodels.genmod.cov_struct import Exchangeable
from patsy import dmatrix, build_design_matrices
from scipy.stats import chi2, t, studentized_range
from statsmodels.stats.multitest import multipletests


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "results" / "experiment" / "experiment_results.csv"
)

OUTPUT_DIR = BASE_DIR / "results" / "inferential_analysis"
FIGURE_DIR = OUTPUT_DIR / "figures"
RESIDUAL_DIR = OUTPUT_DIR / "residuals"

for directory in (OUTPUT_DIR, FIGURE_DIR, RESIDUAL_DIR):
    directory.mkdir(parents=True, exist_ok=True)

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

# Sum coding memberi parameterisasi yang sesuai untuk pengujian
# term faktorial, termasuk ketika interaksi ada dalam model.
MODEL_FORMULA = (
    "response ~ C(normalisasi, Sum) * C(rasio, Sum)"
)

DESIGN_FORMULA = (
    "1 + C(normalisasi, Sum) * C(rasio, Sum)"
)

# Ambang untuk mendeteksi random-effect variance yang praktis nol.
RANDOM_VARIANCE_RELATIVE_TOL = 1e-6
RANDOM_VARIANCE_ABSOLUTE_TOL = 1e-12


# ============================================================
# 2. UTILITAS
# ============================================================

def print_section(title):
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def save_csv(data, filename):
    path = OUTPUT_DIR / filename
    data.to_csv(path, index=False)
    print(f"[SAVED] {path}")


def parse_confusion_matrix(value):
    """Format matriks: [[TN, FP], [FN, TP]]."""
    if isinstance(value, str):
        value = ast.literal_eval(value)

    matrix = np.asarray(value, dtype=int)

    if matrix.shape != (2, 2):
        raise ValueError(
            f"Confusion matrix harus 2x2, ditemukan {matrix.shape}"
        )

    if (matrix < 0).any():
        raise ValueError("Confusion matrix tidak boleh berisi angka negatif.")

    return matrix


def get_fixed_parameters_and_covariance(result, model_type):
    """Mengambil koefisien dan kovarians fixed effects secara konsisten."""
    if model_type == "MixedLM":
        params = result.fe_params
        names = list(params.index)
        covariance = result.cov_params().loc[names, names]
        return params.to_numpy(dtype=float), covariance.to_numpy(dtype=float), names

    params = result.params
    names = list(params.index)
    covariance = result.cov_params().loc[names, names]
    return params.to_numpy(dtype=float), covariance.to_numpy(dtype=float), names


# ============================================================
# 3. MEMUAT DAN MEMVALIDASI DATA
# ============================================================

def prepare_data():
    print_section("1. MEMUAT DAN MEMVALIDASI DATA")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required = [
        "partition_id",
        "normalisasi",
        "rasio",
        "n_train",
        "n_test",
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "training_time",
        "confusion_matrix",
    ]

    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}")

    numeric_columns = [
        "n_train", "n_test", "accuracy", "precision",
        "recall", "f1_score", "training_time",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[required].isna().any().any():
        raise ValueError("Ditemukan nilai kosong pada kolom wajib.")

    if (df["n_test"] <= 0).any():
        raise ValueError("n_test harus lebih besar dari nol.")

    if (df["training_time"] <= 0).any():
        raise ValueError("training_time harus bernilai positif.")

    unknown_norm = set(df["normalisasi"].astype(str)) - set(NORMALIZATION_ORDER)
    unknown_ratio = set(df["rasio"].astype(str)) - set(RATIO_ORDER)

    if unknown_norm or unknown_ratio:
        raise ValueError(
            f"Kategori tidak dikenal. Normalisasi={unknown_norm}, rasio={unknown_ratio}"
        )

    df["normalisasi"] = pd.Categorical(
        df["normalisasi"],
        categories=NORMALIZATION_ORDER,
        ordered=True,
    )
    df["rasio"] = pd.Categorical(
        df["rasio"],
        categories=RATIO_ORDER,
        ordered=True,
    )

    # partition_id dapat berulang pada rasio berbeda, maka rasio
    # dimasukkan ke dalam identitas cluster.
    df["partition_group"] = (
        df["rasio"].astype(str) + "::" + df["partition_id"].astype(str)
    )

    matrices = df["confusion_matrix"].apply(parse_confusion_matrix)

    df["correct"] = matrices.apply(lambda m: int(m[0, 0] + m[1, 1]))
    df["incorrect"] = df["n_test"] - df["correct"]
    df["cm_total"] = matrices.apply(lambda m: int(m.sum()))

    if (df["cm_total"] != df["n_test"]).any():
        raise ValueError("Jumlah elemen confusion matrix tidak sama dengan n_test.")

    if (df["correct"] < 0).any() or (df["incorrect"] < 0).any():
        raise ValueError("Jumlah prediksi benar/salah tidak valid.")

    accuracy_recomputed = df["correct"] / df["n_test"]
    if (np.abs(accuracy_recomputed - df["accuracy"]) > 1e-6).any():
        raise ValueError("Accuracy tidak konsisten dengan confusion matrix.")

    if ((df[["accuracy", "precision", "recall", "f1_score"]] < 0) |
        (df[["accuracy", "precision", "recall", "f1_score"]] > 1)).any().any():
        raise ValueError("Metrik klasifikasi harus berada pada rentang 0 sampai 1.")

    counts = df.groupby(
        ["normalisasi", "rasio"], observed=False
    ).size()

    print(f"Jumlah eksperimen : {len(df)}")
    print(f"Jumlah kombinasi  : {len(counts)}")
    print(f"Jumlah cluster    : {df['partition_group'].nunique()}")
    print("\nJumlah observasi per perlakuan:")
    print(counts)
    print("\nValidasi confusion matrix: BERHASIL")

    if len(df) != 108:
        warnings.warn(f"Jumlah baris adalah {len(df)}, bukan 108.")

    if not (counts == 12).all():
        warnings.warn("Tidak semua kombinasi memiliki 12 pengulangan.")

    return df


# ============================================================
# 4. RINGKASAN DESKRIPTIF DAN INTERACTION PLOT
# ============================================================

def save_factorial_summary(df):
    print_section("2. RINGKASAN DESKRIPTIF FAKTORIAL")

    for metric in METRICS:
        summary = (
            df.groupby(["normalisasi", "rasio"], observed=False)[metric]
            .agg(["count", "mean", "std", "median", "min", "max"])
            .reset_index()
        )
        save_csv(summary, f"factorial_summary_{metric}.csv")

    norm_summary = (
        df.groupby("normalisasi", observed=False)[METRICS]
        .mean()
        .reset_index()
    )
    ratio_summary = (
        df.groupby("rasio", observed=False)[METRICS]
        .mean()
        .reset_index()
    )

    save_csv(norm_summary, "descriptive_main_effect_normalisasi.csv")
    save_csv(ratio_summary, "descriptive_main_effect_rasio.csv")


def create_interaction_plot(df, metric):
    summary = (
        df.groupby(["normalisasi", "rasio"], observed=False)[metric]
        .agg(["count", "mean", "std"])
        .reset_index()
    )

    plt.figure(figsize=(9, 6))
    sns.lineplot(
        data=summary,
        x="rasio",
        y="mean",
        hue="normalisasi",
        style="normalisasi",
        markers=True,
        dashes=False,
        linewidth=2,
        markersize=8,
    )
    plt.title(f"Interaction Plot: {metric.replace('_', ' ').title()}")
    plt.xlabel("Rasio Data Pelatihan : Data Pengujian")
    plt.ylabel(f"Rata-rata {metric.replace('_', ' ').title()}")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend(title="Metode Normalisasi")
    plt.tight_layout()

    output = FIGURE_DIR / f"interaction_{metric}.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()

    summary.to_csv(
        FIGURE_DIR / f"interaction_{metric}_data.csv",
        index=False,
    )
    print(f"[SAVED] {output}")


# ============================================================
# 5. GEE BINOMIAL SEBAGAI DIAGNOSTIK ACCURACY
# ============================================================

def analyze_accuracy_gee(df):
    """
    GEE grouped-binomial dicoba sebagai analisis diagnostik.
    Hasil tidak dianggap valid jika koefisien atau kovarians mengandung
    NaN/inf. Ceiling effect/separasi dapat membuat GEE tidak stabil.
    """

    print_section("3. GEE BINOMIAL DIAGNOSTIK UNTUK ACCURACY")

    exog = dmatrix(
        DESIGN_FORMULA,
        data=df,
        return_type="dataframe",
    )

    endog = np.column_stack([
        df["correct"].to_numpy(dtype=int),
        df["incorrect"].to_numpy(dtype=int),
    ])

    record = {
        "model": "GEE Binomial",
        "status": "not_run",
        "valid_for_inference": False,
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

        params_ok = np.isfinite(np.asarray(result.params)).all()
        covariance_ok = np.isfinite(np.asarray(result.cov_params())).all()

        summary_path = OUTPUT_DIR / "gee_accuracy_summary.txt"
        with open(summary_path, "w", encoding="utf-8") as file:
            file.write(str(result.summary()))

        if params_ok and covariance_ok:
            record["status"] = "completed"
            record["valid_for_inference"] = True
            record["message"] = "Koefisien dan kovarians finite."
            print(result.summary())

            effects = wald_effects(
                params=np.asarray(result.params),
                covariance=np.asarray(result.cov_params()),
                design_info=exog.design_info,
                parameter_names=list(exog.columns),
                metric="accuracy_GEE",
            )
            save_csv(effects, "gee_accuracy_effects.csv")
        else:
            record["status"] = "unstable"
            record["message"] = (
                "Koefisien atau kovarians mengandung NaN/inf. "
                "GEE tidak digunakan untuk kesimpulan inferensial."
            )
            print("[WARNING]", record["message"])

    except Exception as exc:
        record["status"] = "failed"
        record["message"] = str(exc)
        print("[WARNING] GEE gagal:", exc)

    save_csv(pd.DataFrame([record]), "gee_accuracy_diagnostic.csv")
    return record


# ============================================================
# 6. WALD CHI-SQUARE UNTUK EFEK UTAMA DAN INTERAKSI
# ============================================================

def wald_effects(params, covariance, design_info, parameter_names, metric):
    """
    Wald chi-square untuk setiap term model.

    W = beta' V^-1 beta
    p = chi2.sf(W, df)

    Parameter dipetakan berdasarkan nama kolom, bukan asumsi urutan.
    """

    params = np.asarray(params, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    name_to_index = {name: i for i, name in enumerate(parameter_names)}

    rows = []

    for term, term_slice in design_info.term_name_slices.items():
        if term == "Intercept":
            continue

        term_columns = list(design_info.column_names[term_slice])
        indices = [name_to_index[name] for name in term_columns]

        beta = params[indices]
        cov_term = covariance[np.ix_(indices, indices)]
        df_effect = len(indices)

        try:
            statistic = float(beta.T @ np.linalg.pinv(cov_term) @ beta)
            p_value = float(chi2.sf(statistic, df_effect))
        except Exception:
            statistic = np.nan
            p_value = np.nan

        rows.append({
            "metric": metric,
            "effect": term,
            "wald_chi2": statistic,
            "df": df_effect,
            "p_value": p_value,
            "alpha": ALPHA,
            "significant": bool(p_value < ALPHA) if np.isfinite(p_value) else False,
        })

    return pd.DataFrame(rows)


# ============================================================
# 7. MEMILIH MIXEDLM ATAU OLS CLUSTER-ROBUST
# ============================================================

def fit_factorial_model(df, metric):
    """
    Mencoba MixedLM random-intercept per partition.
    Jika tidak konvergen, random variance singular/nyaris nol,
    atau terjadi singular matrix, gunakan OLS cluster-robust.

    Training time dianalisis pada skala log.
    Metrik klasifikasi dianalisis pada skala aslinya.
    """

    data = df.copy()

    if metric == "training_time":
        data["response"] = np.log(data[metric].astype(float))
    else:
        data["response"] = data[metric].astype(float)

    # Simpan design_info terpisah. Ini menghindari error:
    # 'PandasData' object has no attribute 'design_info'.
    design_matrix = dmatrix(
        DESIGN_FORMULA,
        data,
        return_type="dataframe",
    )
    design_info = design_matrix.design_info

    # Periksa nama kolom agar selaras dengan fixed effects.
    design_columns = list(design_matrix.columns)

    result = None
    model_type = None
    fallback_reason = ""

    try:
        mixed_model = smf.mixedlm(
            MODEL_FORMULA,
            data=data,
            groups=data["partition_group"],
            re_formula="1",
        )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            mixed_result = mixed_model.fit(
                reml=False,
                method="lbfgs",
                maxiter=2000,
                disp=False,
            )

        random_variance = float(
            np.asarray(mixed_result.cov_re).reshape(-1)[0]
        )
        residual_variance = float(mixed_result.scale)

        threshold = max(
            RANDOM_VARIANCE_ABSOLUTE_TOL,
            abs(residual_variance) * RANDOM_VARIANCE_RELATIVE_TOL,
        )

        mixed_valid = (
            bool(mixed_result.converged)
            and np.isfinite(random_variance)
            and np.isfinite(residual_variance)
            and random_variance > threshold
        )

        if mixed_valid:
            result = mixed_result
            model_type = "MixedLM"
        else:
            fallback_reason = (
                "MixedLM tidak konvergen atau random-effect variance "
                "mendekati nol."
            )

    except Exception as exc:
        fallback_reason = f"MixedLM gagal: {exc}"

    if result is None:
        # OLS dengan cluster-robust covariance untuk struktur
        # pengulangan dalam partisi.
        ols_model = smf.ols(MODEL_FORMULA, data=data)

        result = ols_model.fit(
            cov_type="cluster",
            cov_kwds={
                "groups": data["partition_group"],
                "use_correction": True,
            },
            use_t=True,
        )
        model_type = "OLS_cluster_robust"

    # Validasi bahwa kolom desain dan koefisien fixed effect cocok.
    if model_type == "MixedLM":
        parameter_names = list(result.fe_params.index)
    else:
        parameter_names = list(result.params.index)

    if parameter_names != design_columns:
        # Cocokkan berdasarkan nama. Jika ada nama hilang, hentikan
        # agar tidak menghasilkan kontras yang salah.
        if set(parameter_names) != set(design_columns):
            raise RuntimeError(
                "Kolom design matrix tidak cocok dengan parameter model. "
                f"Design={design_columns}; parameters={parameter_names}"
            )

    metadata = {
        "metric": metric,
        "model_used": model_type,
        "fallback_reason": fallback_reason,
        "n_observations": len(data),
        "n_clusters": data["partition_group"].nunique(),
    }

    if model_type == "MixedLM":
        metadata["random_variance"] = float(
            np.asarray(result.cov_re).reshape(-1)[0]
        )
        metadata["residual_variance"] = float(result.scale)
    else:
        metadata["random_variance"] = np.nan
        metadata["residual_variance"] = np.nan

    return data, result, model_type, design_info, metadata


# ============================================================
# 8. ESTIMATED MARGINAL MEANS DAN KONTRAS
# ============================================================

def make_emm_vectors(design_info, factor, fixed_value=None):
    """
    Menghitung design-vector rata-rata dengan bobot sama pada faktor lain.
    Jika fixed_value diberikan, menghitung simple effects pada level itu.
    """

    rows = []

    if factor == "normalisasi":
        for norm in NORMALIZATION_ORDER:
            for ratio in RATIO_ORDER:
                rows.append({
                    "normalisasi": norm,
                    "rasio": fixed_value if fixed_value is not None else ratio,
                })
    elif factor == "rasio":
        for ratio in RATIO_ORDER:
            for norm in NORMALIZATION_ORDER:
                rows.append({
                    "normalisasi": fixed_value if fixed_value is not None else norm,
                    "rasio": ratio,
                })
    else:
        raise ValueError("Faktor harus 'normalisasi' atau 'rasio'.")

    grid = pd.DataFrame(rows)
    grid["normalisasi"] = pd.Categorical(
        grid["normalisasi"],
        categories=NORMALIZATION_ORDER,
        ordered=True,
    )
    grid["rasio"] = pd.Categorical(
        grid["rasio"],
        categories=RATIO_ORDER,
        ordered=True,
    )

    matrix = np.asarray(
        build_design_matrices([design_info], grid)[0],
        dtype=float,
    )

    levels = NORMALIZATION_ORDER if factor == "normalisasi" else RATIO_ORDER
    vectors = {}

    for level in levels:
        mask = grid[factor].astype(str).to_numpy() == level
        vectors[level] = matrix[mask].mean(axis=0)

    return vectors


def pairwise_emm(
    result,
    model_type,
    design_info,
    factor,
    effect_name,
    fixed_value=None,
):
    if model_type == "MixedLM":
        beta = result.fe_params.to_numpy(dtype=float)
        parameter_names = list(result.fe_params.index)
        cov_all = result.cov_params()
        covariance = cov_all.loc[parameter_names, parameter_names].to_numpy(dtype=float)
        df_for_tests = max(float(result.df_resid), 1.0)
    else:
        beta = result.params.to_numpy(dtype=float)
        parameter_names = list(result.params.index)
        covariance = result.cov_params().loc[parameter_names, parameter_names].to_numpy(dtype=float)
        # Untuk cluster-robust, gunakan jumlah cluster - 1 sebagai
        # pendekatan derajat bebas konservatif.
        df_for_tests = max(float(result.model.data.frame["partition_group"].nunique() - 1), 1.0)

    vectors = make_emm_vectors(
        design_info=design_info,
        factor=factor,
        fixed_value=fixed_value,
    )

    # Pastikan urutan kolom design matrix sama dengan urutan koefisien.
    design_names = list(design_info.column_names)
    if parameter_names != design_names:
        index_order = [design_names.index(name) for name in parameter_names]
        vectors = {
            key: value[index_order]
            for key, value in vectors.items()
        }

    levels = list(vectors.keys())
    rows = []

    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            level_a, level_b = levels[i], levels[j]
            contrast = vectors[level_a] - vectors[level_b]

            estimate = float(contrast @ beta)
            variance = float(contrast @ covariance @ contrast.T)

            if not np.isfinite(variance) or variance <= 0:
                continue

            se = float(np.sqrt(variance))
            statistic = estimate / se
            p_raw = float(2 * t.sf(abs(statistic), df_for_tests))

            # Pendekatan Tukey studentized-range.
            q_value = abs(statistic) * np.sqrt(2.0)
            p_tukey = float(
                studentized_range.sf(q_value, len(levels), df_for_tests)
            )

            rows.append({
                "effect": effect_name,
                "factor": factor,
                "fixed_value": fixed_value if fixed_value is not None else "Marginal",
                "comparison": f"{level_a} vs {level_b}",
                "level_1": level_a,
                "level_2": level_b,
                "estimate_difference": estimate,
                "standard_error": se,
                "test_statistic": statistic,
                "df_approx": df_for_tests,
                "p_raw": p_raw,
                "p_tukey_approx": p_tukey,
            })

    output = pd.DataFrame(rows)

    if output.empty:
        return output

    output["p_bonferroni"] = multipletests(
        output["p_raw"].to_numpy(),
        alpha=ALPHA,
        method="bonferroni",
    )[1]

    output["significant_bonferroni"] = output["p_bonferroni"] < ALPHA
    output["significant_tukey_approx"] = output["p_tukey_approx"] < ALPHA

    return output


# ============================================================
# 9. ANALISIS SATU METRIK
# ============================================================

def analyze_metric(df, metric):
    print_section(f"4. ANALISIS FAKTORIAL: {metric.upper()}")

    data, result, model_type, design_info, metadata = fit_factorial_model(
        df, metric
    )

    print("Model yang digunakan:", model_type)
    if metadata["fallback_reason"]:
        print("Alasan fallback:", metadata["fallback_reason"])

    print(result.summary())

    # Simpan ringkasan model.
    with open(
        OUTPUT_DIR / f"{metric}_model_summary.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(str(result.summary()))

    # Ambil koefisien dan covariance fixed effects.
    if model_type == "MixedLM":
        params = result.fe_params.to_numpy(dtype=float)
        parameter_names = list(result.fe_params.index)
        covariance = result.cov_params().loc[
            parameter_names, parameter_names
        ].to_numpy(dtype=float)
    else:
        params = result.params.to_numpy(dtype=float)
        parameter_names = list(result.params.index)
        covariance = result.cov_params().loc[
            parameter_names, parameter_names
        ].to_numpy(dtype=float)

    effects = wald_effects(
        params=params,
        covariance=covariance,
        design_info=design_info,
        parameter_names=parameter_names,
        metric=metric,
    )
    save_csv(effects, f"{metric}_factorial_wald_effects.csv")

    # Simpan metadata model.
    save_csv(
        pd.DataFrame([metadata]),
        f"{metric}_model_diagnostics.csv",
    )

    # Post-hoc efek utama.
    posthoc_main = []

    for factor in ("normalisasi", "rasio"):
        frame = pairwise_emm(
            result=result,
            model_type=model_type,
            design_info=design_info,
            factor=factor,
            effect_name=f"Main effect: {factor}",
        )
        if not frame.empty:
            posthoc_main.append(frame)

    if posthoc_main:
        save_csv(
            pd.concat(posthoc_main, ignore_index=True),
            f"{metric}_posthoc_main.csv",
        )

    # Simple effects normalisasi pada setiap rasio.
    simple_frames = []

    for ratio in RATIO_ORDER:
        frame = pairwise_emm(
            result=result,
            model_type=model_type,
            design_info=design_info,
            factor="normalisasi",
            effect_name="Normalisasi pada rasio",
            fixed_value=ratio,
        )
        if not frame.empty:
            simple_frames.append(frame)

    # Simple effects rasio pada setiap normalisasi.
    for norm in NORMALIZATION_ORDER:
        frame = pairwise_emm(
            result=result,
            model_type=model_type,
            design_info=design_info,
            factor="rasio",
            effect_name="Rasio pada normalisasi",
            fixed_value=norm,
        )
        if not frame.empty:
            simple_frames.append(frame)

    if simple_frames:
        save_csv(
            pd.concat(simple_frames, ignore_index=True),
            f"{metric}_simple_effects.csv",
        )

    # Residuals.
    fitted = np.asarray(result.fittedvalues, dtype=float)
    residuals = np.asarray(result.resid, dtype=float)

    residual_df = pd.DataFrame({
        "fitted": fitted,
        "residual": residuals,
        "partition_group": data["partition_group"].astype(str).to_numpy(),
    })

    residual_df.to_csv(
        RESIDUAL_DIR / f"residuals_{metric}.csv",
        index=False,
    )

    create_residual_plot(metric)

    return effects, metadata


# ============================================================
# 10. PLOT DIAGNOSTIK RESIDUAL
# ============================================================

def create_residual_plot(metric):
    path = RESIDUAL_DIR / f"residuals_{metric}.csv"
    if not path.exists():
        return

    residuals = pd.read_csv(path)

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=residuals,
        x="fitted",
        y="residual",
    )
    plt.axhline(0, linestyle="--")
    plt.title(f"Residual vs Fitted: {metric}")
    plt.xlabel("Fitted value")
    plt.ylabel("Residual")
    plt.grid(True, linestyle=":", alpha=0.3)
    plt.tight_layout()

    output = FIGURE_DIR / f"residual_plot_{metric}.png"
    plt.savefig(output, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {output}")


# ============================================================
# 11. PROGRAM UTAMA
# ============================================================

def main():
    print_section("ANALISIS INFERENSIAL EKSPERIMEN FAKTORIAL 3 x 3")
    print("Input :", INPUT_FILE)
    print("Output:", OUTPUT_DIR)

    df = prepare_data()

    save_factorial_summary(df)

    # GEE hanya diagnostik. Jika tidak stabil, hasil utama accuracy
    # tetap berasal dari model faktorial dengan cluster-aware covariance.
    gee_diagnostic = analyze_accuracy_gee(df)

    all_effects = []
    all_metadata = []

    for metric in METRICS:
        create_interaction_plot(df, metric)

        try:
            effects, metadata = analyze_metric(df, metric)
            all_effects.append(effects)
            all_metadata.append(metadata)
        except Exception as exc:
            print(f"[ERROR] Analisis {metric} gagal: {exc}")
            with open(
                OUTPUT_DIR / f"{metric}_analysis_error.txt",
                "w",
                encoding="utf-8",
            ) as file:
                file.write(str(exc))

    if all_effects:
        save_csv(
            pd.concat(all_effects, ignore_index=True),
            "all_metrics_factorial_wald_effects.csv",
        )

    if all_metadata:
        save_csv(
            pd.DataFrame(all_metadata),
            "all_metrics_model_diagnostics.csv",
        )

    print_section("ANALISIS SELESAI")
    print("Folder hasil:", OUTPUT_DIR)
    print("Folder grafik:", FIGURE_DIR)
    print("Diagnostik GEE:", gee_diagnostic["status"])

    print("\nFile penting:")
    for filename in [
        "gee_accuracy_diagnostic.csv",
        "all_metrics_factorial_wald_effects.csv",
        "all_metrics_model_diagnostics.csv",
        "accuracy_posthoc_main.csv",
        "accuracy_simple_effects.csv",
    ]:
        path = OUTPUT_DIR / filename
        if path.exists():
            print(" -", path.name)


if __name__ == "__main__":
    warnings.filterwarnings(
        "ignore",
        category=RuntimeWarning,
    )
    main()
