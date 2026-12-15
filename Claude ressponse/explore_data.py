#!/usr/bin/env python3
"""Explore cleaned_data.csv and save four charts to figures/.

Usage:
    python explore_data.py [CLEANED_CSV] [FIGURES_DIR]

Defaults: CLEANED_CSV = cleaned_data.csv, FIGURES_DIR = figures
Requires: pandas, matplotlib, numpy

Notes
-----
* `excel_row` is a bookkeeping column and is excluded from all analysis.
* Missing values are NOT filled in. Each chart uses whatever measurements
  are available for the quantity being plotted:
    - distributions drop blanks in that one column only;
    - correlations are pairwise-complete (pandas default), so each pair of
      predictors uses the rows where both are present.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PREDICTORS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
              "insulin", "bmi", "diabetes_pedigree", "age"]
LABELS = {
    "pregnancies": "Pregnancies",
    "glucose": "Glucose (mg/dL)",
    "blood_pressure": "Blood pressure (mmHg)",
    "skin_thickness": "Skin thickness (mm)",
    "insulin": "Insulin (mu U/ml)",
    "bmi": "BMI (kg/m²)",
    "diabetes_pedigree": "Diabetes pedigree function",
    "age": "Age (years)",
}
CLASS_NAMES = {0: "Negative (0)", 1: "Positive (1)"}
COLORS = {0: "#4C78A8", 1: "#E4572E"}


def load(path):
    df = pd.read_csv(path)
    df = df.drop(columns=["excel_row"], errors="ignore")
    missing_cols = [c for c in PREDICTORS + ["outcome"] if c not in df.columns]
    if missing_cols:
        sys.exit(f"Missing expected columns: {missing_cols}")
    return df


def save(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {path}")


def chart_outcome(df, out_dir):
    counts = df["outcome"].value_counts().sort_index()
    total = counts.sum()
    fig, ax = plt.subplots(figsize=(6.5, 5))
    bars = ax.bar([CLASS_NAMES[k] for k in counts.index], counts.values,
                  color=[COLORS[k] for k in counts.index], width=0.6)
    for bar, n in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, n + total * 0.01,
                f"{n}\n({n / total:.1%})", ha="center", va="bottom",
                fontsize=12, fontweight="bold")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of patients")
    ax.set_xlabel("Diabetes outcome")
    ax.set_title(f"Outcome counts and percentages (n = {total})")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out_dir, "01_outcome_counts.png")


def chart_missing(df, out_dir):
    miss = df[PREDICTORS].isna().sum().sort_values()
    n = len(df)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bars = ax.barh([LABELS[c] for c in miss.index], miss.values,
                   color="#7A7A7A")
    for bar, m in zip(bars, miss.values):
        ax.text(m + n * 0.008, bar.get_y() + bar.get_height() / 2,
                f"{m} ({m / n:.1%})", va="center", fontsize=10)
    ax.set_xlim(0, max(miss.max(), 1) * 1.22)
    ax.set_xlabel(f"Blank values (out of {n} patients)")
    ax.set_title("Missing values by predictor")
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, out_dir, "02_missing_values.png")


def chart_distributions(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, col in zip(axes, ["glucose", "bmi"]):
        data = df[[col, "outcome"]].dropna()  # drop blanks in this column only
        bins = np.histogram_bin_edges(data[col], bins=25)
        for k in (0, 1):
            vals = data.loc[data["outcome"] == k, col]
            ax.hist(vals, bins=bins, alpha=0.55, color=COLORS[k],
                    label=f"{CLASS_NAMES[k]}: n={len(vals)}, "
                          f"median={vals.median():.1f}")
            ax.axvline(vals.median(), color=COLORS[k], linestyle="--",
                       linewidth=1.8)
        ax.set_xlabel(LABELS[col])
        ax.set_ylabel("Number of patients")
        ax.set_title(f"{LABELS[col]} by outcome "
                     f"({len(data)} of {len(df)} patients with a value)")
        ax.set_ylim(0, ax.get_ylim()[1] * 1.3)  # headroom for the legend
        ax.legend(title="Outcome (dashed = median)", fontsize=9,
                  loc="upper right")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Glucose and BMI distributions by outcome", fontsize=14)
    fig.tight_layout()
    save(fig, out_dir, "03_glucose_bmi_by_outcome.png")


def chart_correlation(df, out_dir):
    # Pairwise-complete Pearson correlation, no imputation.
    corr = df[PREDICTORS].corr(method="pearson", min_periods=2)
    n_pairs = df[PREDICTORS].notna().astype(int)
    n_pairs = n_pairs.T.dot(n_pairs)
    names = [LABELS[c] for c in PREDICTORS]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
    ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            v = corr.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if abs(v) > 0.6 else "black")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Pearson correlation (r)")
    ax.set_title("Pearson correlation of the eight predictors\n"
                 f"(pairwise-complete; each pair uses {n_pairs.values.min()}"
                 f"–{n_pairs.values.max()} patients, no imputation)")
    save(fig, out_dir, "04_correlation_heatmap.png")
    return corr, n_pairs


def main():
    csv_path = Path(sys.argv[1] if len(sys.argv) > 1 else "cleaned_data.csv")
    out_dir = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
    if not csv_path.exists():
        sys.exit(f"Cannot find {csv_path}. Run clean_data.py first.")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load(csv_path)
    print(f"Loaded {len(df)} rows from {csv_path}")
    chart_outcome(df, out_dir)
    chart_missing(df, out_dir)
    chart_distributions(df, out_dir)
    chart_correlation(df, out_dir)


if __name__ == "__main__":
    main()
