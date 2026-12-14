#!/usr/bin/env python3
"""Mixed-design factorial ANOVA for the Banknote Authentication experiment.

Design:
- Within-subject factor : normalization method (3 levels)
- Between-subject factor: train:test ratio (3 levels)
- Subject              : one data partition within a given ratio
- Primary response     : Accuracy

Input default:
    results/experiment/experiment_results.csv

Output default:
    results/anova_mixed/

Important interpretation note:
The 12 partitions within each ratio are formed from the same source dataset.
Partitions from different ratios can overlap in their observations. Therefore,
the between-ratio independence assumption is not guaranteed. This script runs
the mixed ANOVA as an additional analysis for the course requirements; results
must be interpreted with this design limitation and alongside the previously
run cluster bootstrap max-T analysis.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pingouin as pg
import scipy
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.multitest import multipletests


NORMALIZATION_ORDER = ["StandardScaler", "MinMaxScaler", "RobustScaler"]
RATIO_ORDER = ["60:40", "70:30", "80:20"]
METRIC_CANDIDATES = {
    "accuracy": ["accuracy", "Accuracy", "acc"],
    "macro_precision": ["macro_precision", "precision_macro", "precision"],
    "macro_recall": ["macro_recall", "recall_macro", "recall"],
    "macro_f1": ["macro_f1", "macro_f1_score", "f1_macro", "f1_score", "f1"],
    "training_time": ["training_time", "train_time", "training_seconds", "fit_time"],
}


def first_existing(columns: Iterable[str], candidates: list[str], role: str) -> str:
    col_map = {str(c).strip().lower(): c for c in columns}
    for candidate in candidates:
        if candidate.lower() in col_map:
            return col_map[candidate.lower()]
    raise ValueError(
        f"Kolom untuk '{role}' tidak ditemukan. Kandidat: {candidates}. "
        f"Kolom yang tersedia: {list(columns)}"
    )


def normalize_method(value: object) -> str:
    text = str(value).strip().lower().replace("_", "").replace("-", "")
    aliases = {
        "standardscaler": "StandardScaler",
        "standard": "StandardScaler",
        "zscore": "StandardScaler",
        "minmaxscaler": "MinMaxScaler",
        "minmax": "MinMaxScaler",
        "robustscaler": "RobustScaler",
        "robust": "RobustScaler",
    }
    if text not in aliases:
        raise ValueError(f"Nama metode normalisasi tidak dikenali: {value!r}")
    return aliases[text]


def normalize_ratio(value: object) -> str:
    """Normalize common ratio representations to 60:40, 70:30, or 80:20."""
    if pd.isna(value):
        raise ValueError("Ditemukan rasio kosong.")

    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        numeric_map = {
            0.6: "60:40", 0.7: "70:30", 0.8: "80:20",
            60.0: "60:40", 70.0: "70:30", 80.0: "80:20",
        }
        for key, label in numeric_map.items():
            if abs(number - key) < 1e-8:
                return label

    text = str(value).strip().replace(" ", "")
    digits = re.findall(r"\d+", text)
    if len(digits) >= 2:
        candidate = f"{int(digits[0])}:{int(digits[1])}"
    elif len(digits) == 1:
        candidate = f"{int(digits[0])}:0"
    else:
        candidate = text

    aliases = {
        "60:40": "60:40",
        "70:30": "70:30",
        "80:20": "80:20",
        "0:6": "60:40",
        "0:7": "70:30",
        "0:8": "80:20",
    }
    if candidate in aliases:
        return aliases[candidate]

    # Handle decimal strings such as "0.6", "0.7", and "0.8".
    try:
        number = float(text)
        numeric_map = {0.6: "60:40", 0.7: "70:30", 0.8: "80:20"}
        for key, label in numeric_map.items():
            if abs(number - key) < 1e-8:
                return label
    except ValueError:
        pass

    raise ValueError(f"Format rasio tidak dikenali: {value!r}")


def safe_shapiro(values: pd.Series | np.ndarray, label: str) -> dict:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) < 3:
        return {"residual_type": label, "n": len(arr), "W": np.nan,
                "p_value": np.nan, "decision_0_05": "Tidak diuji: n < 3"}
    if np.ptp(arr) == 0:
        return {"residual_type": label, "n": len(arr), "W": np.nan,
                "p_value": np.nan, "decision_0_05": "Tidak diuji: residual konstan"}
    result = stats.shapiro(arr)
    decision = "Tidak normal" if result.pvalue <= 0.05 else "Tidak ada bukti penyimpangan normalitas"
    return {"residual_type": label, "n": len(arr), "W": result.statistic,
            "p_value": result.pvalue, "decision_0_05": decision}


def run_levene(groups: list[np.ndarray], label: str) -> dict:
    clean = [np.asarray(g, dtype=float)[np.isfinite(g)] for g in groups]
    if len(clean) < 2 or any(len(g) < 2 for g in clean):
        return {"comparison": label, "statistic": np.nan, "p_value": np.nan,
                "decision_0_05": "Tidak dapat diuji: ukuran kelompok tidak memadai"}
    result = stats.levene(*clean, center="median")
    decision = "Tidak homogen" if result.pvalue <= 0.05 else "Tidak ada bukti perbedaan varians"
    return {"comparison": label, "statistic": result.statistic,
            "p_value": result.pvalue, "decision_0_05": decision}


def make_residuals(data: pd.DataFrame, dv: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construct split-plot error diagnostics for between and within strata.

    Between-subject error: subject mean minus its ratio-group mean.
    Within-subject error: Y - subject mean - ratio-by-method cell mean + ratio mean.
    These are diagnostic residual constructions for a balanced split-plot design.
    """
    d = data.copy()
    d["subject_mean"] = d.groupby("subject_id", observed=True)[dv].transform("mean")
    d["cell_mean"] = d.groupby(["rasio", "normalisasi"], observed=True)[dv].transform("mean")
    d["ratio_mean"] = d.groupby("rasio", observed=True)[dv].transform("mean")
    d["within_residual"] = (
        d[dv] - d["subject_mean"] - d["cell_mean"] + d["ratio_mean"]
    )

    subjects = (
        d[["rasio", "subject_id", "subject_mean"]]
        .drop_duplicates(subset=["subject_id"])
        .copy()
    )
    subjects["ratio_mean"] = subjects.groupby("rasio", observed=True)["subject_mean"].transform("mean")
    subjects["between_residual"] = subjects["subject_mean"] - subjects["ratio_mean"]
    return d, subjects


def save_qq_plot(values: np.ndarray, title: str, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    qqplot(np.asarray(values, dtype=float), line="s", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Kuantil teoretis")
    ax.set_ylabel("Kuantil residual")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run_anova(data: pd.DataFrame, dv: str) -> pd.DataFrame:
    # np2 is partial eta-squared; n2 is ordinary eta-squared.
    anova_np2 = pg.mixed_anova(
        data=data, dv=dv, within="normalisasi", between="rasio",
        subject="subject_id", correction="auto", effsize="np2"
    )
    anova_n2 = pg.mixed_anova(
        data=data, dv=dv, within="normalisasi", between="rasio",
        subject="subject_id", correction="auto", effsize="n2"
    )
    if "n2" in anova_n2.columns:
        anova = anova_np2.merge(anova_n2[["Source", "n2"]], on="Source", how="left")
    else:
        anova = anova_np2.copy()
        anova["n2"] = np.nan

    # For the within factor and interaction use GG-corrected p when supplied.
    if "p_GG_corr" in anova.columns:
        anova["p_used"] = anova["p_GG_corr"].where(anova["p_GG_corr"].notna(), anova["p_unc"])
    else:
        anova["p_used"] = anova["p_unc"]

    valid = anova["p_used"].notna()
    if valid.any():
        anova.loc[valid, "p_holm_3_omnibus"] = multipletests(
            anova.loc[valid, "p_used"].astype(float).to_numpy(),
            alpha=0.05, method="holm"
        )[1]
    else:
        anova["p_holm_3_omnibus"] = np.nan

    anova["decision_raw_0_05"] = np.where(
        anova["p_used"] <= 0.05, "Signifikan", "Tidak signifikan"
    )
    anova["decision_holm_0_05"] = np.where(
        anova["p_holm_3_omnibus"] <= 0.05, "Signifikan", "Tidak signifikan"
    )
    return anova


def run_posthoc(data: pd.DataFrame, anova: pd.DataFrame, out_dir: Path, dv: str) -> None:
    """Run Bonferroni pairwise tests only for effects significant after Holm."""
    sig_sources = set(
        anova.loc[anova["p_holm_3_omnibus"] <= 0.05, "Source"].astype(str)
    )
    rows: list[pd.DataFrame] = []

    # Main effect of within-subject factor: paired comparisons, averaged over ratios.
    if "normalisasi" in sig_sources:
        ph = pg.pairwise_tests(
            data=data, dv=dv, within="normalisasi", subject="subject_id",
            padjust="bonf", effsize="hedges", marginal=True
        )
        ph["followup_scope"] = "Efek utama normalisasi (berpasangan, marginal)"
        rows.append(ph)

    # Main effect of between-subject factor: compare one mean per partition.
    if "rasio" in sig_sources:
        subject_means = data.groupby(
            ["rasio", "subject_id"], observed=True, as_index=False
        )[dv].mean().rename(columns={dv: f"{dv}_subject_mean"})
        ph = pg.pairwise_tests(
            data=subject_means, dv=f"{dv}_subject_mean", between="rasio",
            padjust="bonf", effsize="hedges"
        )
        ph["followup_scope"] = "Efek utama rasio (rata-rata tiga metode per partisi)"
        rows.append(ph)

    # Interaction: simple effects of normalization within each ratio.
    if "Interaction" in sig_sources or "interaction" in {s.lower() for s in sig_sources}:
        for ratio in RATIO_ORDER:
            sub = data[data["rasio"] == ratio].copy()
            ph = pg.pairwise_tests(
                data=sub, dv=dv, within="normalisasi", subject="subject_id",
                padjust="bonf", effsize="hedges"
            )
            ph["followup_scope"] = f"Efek sederhana normalisasi pada rasio {ratio}"
            rows.append(ph)

        # Also compare ratios separately at each normalization level.
        for method in NORMALIZATION_ORDER:
            sub = data[data["normalisasi"] == method].copy()
            ph = pg.pairwise_tests(
                data=sub, dv=dv, between="rasio", padjust="bonf", effsize="hedges"
            )
            ph["followup_scope"] = f"Efek sederhana rasio pada {method}"
            rows.append(ph)

    if rows:
        pd.concat(rows, ignore_index=True, sort=False).to_csv(
            out_dir / "posthoc_bonferroni_significant_effects.csv", index=False
        )
        (out_dir / "posthoc_status.txt").write_text(
            "Uji lanjut Bonferroni dijalankan hanya untuk efek omnibus yang signifikan "
            "setelah koreksi Holm pada tiga pengujian utama. Lihat file CSV untuk hasil.\n",
            encoding="utf-8"
        )
    else:
        pd.DataFrame(columns=["followup_scope", "Contrast", "A", "B", "p_unc", "p_corr"]).to_csv(
            out_dir / "posthoc_bonferroni_significant_effects.csv", index=False
        )
        (out_dir / "posthoc_status.txt").write_text(
            "Tidak ada efek omnibus yang signifikan setelah koreksi Holm; "
            "uji lanjut konfirmatori tidak dijalankan. Ini menghindari interpretasi "
            "perbandingan pasangan tanpa dukungan pengujian omnibus.\n",
            encoding="utf-8"
        )


def make_interaction_plot(data: pd.DataFrame, dv: str, out_dir: Path) -> pd.DataFrame:
    summary = (
        data.groupby(["rasio", "normalisasi"], observed=True)[dv]
        .agg(mean="mean", sd="std", n="count")
        .reset_index()
    )
    summary["se"] = summary["sd"] / np.sqrt(summary["n"])
    summary.to_csv(out_dir / "interaction_plot_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    x_positions = np.arange(len(RATIO_ORDER))
    for method in NORMALIZATION_ORDER:
        part = summary[summary["normalisasi"] == method].set_index("rasio").reindex(RATIO_ORDER)
        ax.errorbar(
            x_positions, part["mean"].to_numpy(),
            yerr=part["se"].to_numpy(), marker="o", linewidth=1.8,
            capsize=4, label=method
        )
    ax.set_xticks(x_positions, RATIO_ORDER)
    ax.set_xlabel("Rasio data latih-uji")
    ax.set_ylabel("Rata-rata Accuracy")
    ax.set_title("Interaction Plot: Metode Normalisasi × Rasio Data")
    ax.legend(title="Metode normalisasi")
    ax.grid(True, alpha=0.25)

    vals = summary["mean"].to_numpy(dtype=float)
    spread = max(float(np.nanmax(vals) - np.nanmin(vals)), 0.002)
    lower = max(0.0, float(np.nanmin(vals)) - 0.25 * spread)
    upper = min(1.005, float(np.nanmax(vals)) + 0.35 * spread)
    if upper > lower:
        ax.set_ylim(lower, upper)
        if lower > 0:
            ax.text(
                0.01, 0.02,
                f"Catatan: sumbu Y dipersempit (mulai {lower:.4f}) untuk memperjelas variasi.",
                transform=ax.transAxes, fontsize=8
            )
    fig.tight_layout()
    fig.savefig(out_dir / "interaction_plot_accuracy.png", dpi=200)
    plt.close(fig)
    return summary


def load_and_prepare(input_path: Path, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    if not input_path.exists():
        raise FileNotFoundError(f"Berkas input tidak ditemukan: {input_path}")
    raw = pd.read_csv(input_path)
    if raw.empty:
        raise ValueError("Berkas eksperimen tidak memiliki baris data.")

    norm_col = first_existing(raw.columns, ["normalisasi", "normalization", "scaler", "method"], "metode normalisasi")
    ratio_col = first_existing(raw.columns, ["rasio", "ratio", "split_ratio", "data_ratio"], "rasio")
    part_col = first_existing(raw.columns, ["partition_id", "partition_group", "split_id", "fold_id"], "identitas partisi")
    acc_col = first_existing(raw.columns, METRIC_CANDIDATES["accuracy"], "Accuracy")

    rename_map = {
        norm_col: "normalisasi",
        ratio_col: "rasio",
        acc_col: "accuracy",
    }
    d = raw.rename(columns=rename_map).copy()
    d["normalisasi"] = d["normalisasi"].map(normalize_method)
    d["rasio"] = d["rasio"].map(normalize_ratio)
    d["partition_raw"] = raw[part_col].astype(str).str.strip()
    # Prefix ratio so partition labels such as split_id=1 are unique across ratios.
    d["subject_id"] = d["rasio"].astype(str) + "::" + d["partition_raw"]
    d["accuracy"] = pd.to_numeric(d["accuracy"], errors="coerce")

    # Preserve optional secondary metrics for descriptive summaries.
    for target, candidates in METRIC_CANDIDATES.items():
        if target == "accuracy":
            continue
        try:
            source_col = first_existing(raw.columns, candidates, target)
            d[target] = pd.to_numeric(raw[source_col], errors="coerce")
        except ValueError:
            pass

    required = ["normalisasi", "rasio", "partition_raw", "subject_id", "accuracy"]
    if d[required].isna().any().any():
        missing = d[required].isna().sum()
        raise ValueError(f"Ada nilai kosong/tidak valid pada kolom wajib:\n{missing[missing > 0]}")

    d["normalisasi"] = pd.Categorical(d["normalisasi"], categories=NORMALIZATION_ORDER, ordered=True)
    d["rasio"] = pd.Categorical(d["rasio"], categories=RATIO_ORDER, ordered=True)

    # Check each ratio-partition subject contains exactly one of each method.
    subject_ratio_count = d.groupby("subject_id", observed=True)["rasio"].nunique()
    if not (subject_ratio_count == 1).all():
        raise ValueError("Satu subject_id ditemukan pada lebih dari satu rasio.")

    duplicate_pairs = d.duplicated(subset=["subject_id", "normalisasi"], keep=False)
    if duplicate_pairs.any():
        sample = d.loc[duplicate_pairs, ["rasio", "partition_raw", "normalisasi"]].head(10)
        raise ValueError(
            "Ditemukan lebih dari satu baris untuk kombinasi partisi dan normalisasi. "
            f"Contoh:\n{sample.to_string(index=False)}"
        )

    # Full factorial balance: 12 partitions per cell, 3 observations per subject.
    cell_n = d.groupby(["normalisasi", "rasio"], observed=False).size().reindex(
        pd.MultiIndex.from_product([NORMALIZATION_ORDER, RATIO_ORDER], names=["normalisasi", "rasio"]),
        fill_value=0
    ).rename("n").reset_index()
    cell_n.to_csv(out_dir / "design_balance_by_cell.csv", index=False)

    subject_counts = d.groupby("subject_id", observed=True).size()
    subjects_per_ratio = d[["subject_id", "rasio"]].drop_duplicates().groupby("rasio", observed=False).size()
    if len(d) != 108:
        raise ValueError(f"Diharapkan 108 baris eksperimen, ditemukan {len(d)}.")
    if not (cell_n["n"] == 12).all():
        raise ValueError("Desain tidak seimbang: setiap sel harus memiliki 12 pengulangan. Lihat design_balance_by_cell.csv.")
    if not (subject_counts == 3).all():
        raise ValueError("Setiap partisi harus memiliki tepat tiga pengukuran normalisasi.")
    if len(subject_counts) != 36:
        raise ValueError(f"Diharapkan 36 partisi/subjek, ditemukan {len(subject_counts)}.")
    if not (subjects_per_ratio.reindex(RATIO_ORDER).to_numpy() == 12).all():
        raise ValueError("Setiap rasio harus memiliki tepat 12 partisi.")
    if not d["accuracy"].between(0, 1).all():
        raise ValueError("Accuracy harus berada pada rentang 0 sampai 1.")

    metadata = {
        "input_file": str(input_path),
        "rows": int(len(d)),
        "partitions": int(d["subject_id"].nunique()),
        "normalization_levels": NORMALIZATION_ORDER,
        "ratio_levels": RATIO_ORDER,
        "replicates_per_cell": 12,
        "partition_column_used": part_col,
        "normalization_column_used": norm_col,
        "ratio_column_used": ratio_col,
        "accuracy_column_used": acc_col,
    }
    return d, metadata


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ANOVA faktorial campuran untuk eksperimen SVM Banknote Authentication."
    )
    parser.add_argument(
        "--input", default="results/experiment/experiment_results.csv",
        help="Path CSV hasil eksperimen (default: results/experiment/experiment_results.csv)."
    )
    parser.add_argument(
        "--output", default="results/anova_mixed",
        help="Folder keluaran (default: results/anova_mixed)."
    )
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pingouin 0.7.0 includes important fixes for mixed-ANOVA sphericity/GG calculations.
    try:
        from packaging.version import Version
        if Version(pg.__version__) < Version("0.7.0"):
            raise RuntimeError(
                f"Pingouin {pg.__version__} terdeteksi. Perbarui ke >=0.7.0: "
                "pip install --upgrade 'pingouin>=0.7.0'"
            )
    except AttributeError:
        warnings.warn("Versi Pingouin tidak dapat diverifikasi.")

    input_path = Path(args.input)
    data, metadata = load_and_prepare(input_path, out_dir)

    # Save descriptive statistics for all available performance indicators.
    metric_cols = [c for c in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "training_time"] if c in data.columns]
    descriptive = (
        data.groupby(["normalisasi", "rasio"], observed=True)[metric_cols]
        .agg(["count", "mean", "std", "min", "max"])
    )
    descriptive.to_csv(out_dir / "descriptive_by_treatment.csv")

    # Split-plot residual diagnostics for the primary response.
    diag_data, subject_data = make_residuals(data, "accuracy")
    normality = pd.DataFrame([
        safe_shapiro(subject_data["between_residual"], "Between-subject residual (rata-rata per partisi)"),
        safe_shapiro(diag_data["within_residual"], "Within-subject residual (metode dan interaksi)"),
    ])
    normality.to_csv(out_dir / "shapiro_residuals.csv", index=False)

    save_qq_plot(
        subject_data["between_residual"].to_numpy(),
        "Q-Q Plot: Residual Between-Subject",
        out_dir / "qqplot_between_residual.png"
    )
    save_qq_plot(
        diag_data["within_residual"].to_numpy(),
        "Q-Q Plot: Residual Within-Subject",
        out_dir / "qqplot_within_residual.png"
    )

    # Levene: between-group homogeneity for subject means, plus each repeated level.
    levene_rows = []
    means_groups = [
        subject_data.loc[subject_data["rasio"] == ratio, "subject_mean"].to_numpy()
        for ratio in RATIO_ORDER
    ]
    levene_rows.append(run_levene(means_groups, "Rasio: rata-rata Accuracy per partisi"))
    for method in NORMALIZATION_ORDER:
        groups = [
            data.loc[(data["normalisasi"] == method) & (data["rasio"] == ratio), "accuracy"].to_numpy()
            for ratio in RATIO_ORDER
        ]
        levene_rows.append(run_levene(groups, f"Rasio pada {method}"))
    pd.DataFrame(levene_rows).to_csv(out_dir / "levene_by_between_group.csv", index=False)

    # Main mixed-design factorial ANOVA.
    anova = run_anova(data, "accuracy")
    anova.to_csv(out_dir / "mixed_anova_accuracy.csv", index=False)

    # Bonferroni follow-up tests only when an omnibus effect survives Holm adjustment.
    run_posthoc(data, anova, out_dir, "accuracy")

    # Interaction plot and the plotted cell means / standard errors.
    make_interaction_plot(data, "accuracy", out_dir)

    # Save reproducibility and interpretive notes.
    metadata.update({
        "python_version": sys.version.split()[0],
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pingouin_version": pg.__version__,
        "primary_response": "accuracy",
        "within_factor": "normalisasi",
        "between_factor": "rasio",
        "subject_identifier": "subject_id = rasio + partition identifier",
        "effect_sizes": ["eta_squared (n2)", "partial_eta_squared (np2)"],
    })
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    caveat = (
        "CATATAN INTERPRETASI\n"
        "1. Mixed ANOVA memperlakukan normalisasi sebagai faktor within-subject dan rasio sebagai faktor between-subject.\n"
        "2. subject_id dibentuk dari rasio dan identitas partisi agar tiga metode normalisasi pada partisi yang sama menjadi pengukuran berulang.\n"
        "3. Partisi antar-rasio berasal dari satu dataset yang sama dan dapat memiliki observasi yang tumpang tindih. Karena itu, independensi antarsubjek pada faktor rasio tidak terjamin sepenuhnya.\n"
        "4. Hasil ANOVA ini perlu dilaporkan sebagai analisis tambahan untuk memenuhi rancangan UAS, dengan keterbatasan tersebut dinyatakan. Jangan mengklaim bahwa model telah memenuhi asumsi jika hasil diagnostik menunjukkan pelanggaran.\n"
        "5. p_GG_corr digunakan untuk efek within dan interaksi jika tersedia; efek between menggunakan p_unc. p_holm_3_omnibus merupakan penyesuaian Holm tambahan atas tiga uji omnibus.\n"
        "6. Uji lanjut Bonferroni hanya dijalankan untuk efek omnibus yang signifikan setelah koreksi Holm. Jika tidak ada efek signifikan, file posthoc berisi keterangan bahwa uji lanjut konfirmatori tidak dilakukan.\n"
        "7. interaction_plot_accuracy.png menggunakan mean dan standard error per sel. Grafik bersifat deskriptif, bukan uji signifikansi interaksi.\n"
        "8. Analisis cluster bootstrap max-T v4.3 tetap dilaporkan terpisah; jangan mencampur nilai p bootstrap dengan statistik F ANOVA.\n"
    )
    (out_dir / "interpretation_notes.txt").write_text(caveat, encoding="utf-8")

    print("\n=== MIXED FACTORIAL ANOVA SELESAI ===")
    print(f"Input       : {input_path}")
    print(f"Output      : {out_dir.resolve()}")
    print(f"Rows        : {metadata['rows']}")
    print(f"Partitions  : {metadata['partitions']}")
    print("\nANOVA Accuracy:")
    cols = [c for c in ["Source", "DF1", "DF2", "F", "p_unc", "p_GG_corr", "n2", "np2", "p_holm_3_omnibus"] if c in anova.columns]
    print(anova[cols].to_string(index=False))
    print("\nFile utama:")
    for name in [
        "mixed_anova_accuracy.csv",
        "shapiro_residuals.csv",
        "levene_by_between_group.csv",
        "posthoc_bonferroni_significant_effects.csv",
        "interaction_plot_accuracy.png",
        "interaction_plot_summary.csv",
        "run_metadata.json",
        "interpretation_notes.txt",
    ]:
        print(f" - {out_dir / name}")
    print("\nPERHATIAN: baca interpretation_notes.txt sebelum menafsirkan hasil ANOVA.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
