#!/usr/bin/env python3
"""
Create four exploratory charts from cleaned_data.csv.

Outputs:
    figures/01_outcome_counts.png
    figures/02_missing_values.png
    figures/03_glucose_bmi_by_outcome.png
    figures/04_predictor_correlation_heatmap.png

Run:
    python explore_data.py

Optional:
    python explore_data.py cleaned_data.csv figures
"""

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


OUTCOME_COLUMN = "Outcome / Target"
GLUCOSE_COLUMN = "glucose_level (mg/dL)"
BMI_COLUMN = "BMI"

PREDICTOR_COLUMNS = [
    "Pregnancies",
    GLUCOSE_COLUMN,
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    BMI_COLUMN,
    "Diabetes_Pedigree_Func",
    "Age",
]


def main():
    parser = argparse.ArgumentParser(
        description="Generate exploratory charts for cleaned diabetes data."
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default="cleaned_data.csv",
        help="Input cleaned CSV (default: cleaned_data.csv)",
    )
    parser.add_argument(
        "output_dir",
        nargs="?",
        default="figures",
        help="Folder for PNG charts (default: figures)",
    )
    args = parser.parse_args()

    input_path = Path(args.input_csv)
    output_dir = Path(args.output_dir)

    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Read the cleaned CSV. excel_row is retained in the file for tracking,
    # but deliberately excluded from all analysis and charts.
    df = pd.read_csv(input_path)
    df = df.drop(columns=["excel_row"], errors="ignore")

    required = set(PREDICTOR_COLUMNS + [OUTCOME_COLUMN])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(sorted(missing))
        )

    # Ensure the analysis columns are numeric without imputing missing values.
    for column in PREDICTOR_COLUMNS + [OUTCOME_COLUMN]:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 160,
        "axes.titlesize": 14,
        "axes.labelsize": 11,
    })

    # 1. Outcome counts and percentages.
    counts = df[OUTCOME_COLUMN].value_counts().reindex([0, 1], fill_value=0)
    total = int(counts.sum())
    percentages = counts / total * 100 if total else counts.astype(float)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    labels = ["Negative (0)", "Positive (1)"]
    bars = ax.bar(labels, counts.values, color=["#4C78A8", "#F58518"], width=0.62)
    ax.set_title("Outcome Counts and Percentages")
    ax.set_xlabel("Outcome class")
    ax.set_ylabel("Number of records")
    ax.set_ylim(0, max(counts.max() * 1.18, 1))
    for bar, count, pct in zip(bars, counts.values, percentages.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts.max() * 0.025, 0.5),
            f"{int(count)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "01_outcome_counts.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Missing values by predictor. No values are filled.
    missing_counts = df[PREDICTOR_COLUMNS].isna().sum().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.8))
    bars = ax.barh(
        missing_counts.index,
        missing_counts.values,
        color="#72A0C1",
    )
    ax.set_title("Missing Values by Predictor")
    ax.set_xlabel("Number of missing measurements")
    ax.set_ylabel("Predictor")
    ax.set_xlim(0, max(missing_counts.max() * 1.18, 1))
    for bar, value in zip(bars, missing_counts.values):
        ax.text(
            value + max(missing_counts.max() * 0.015, 0.3),
            bar.get_y() + bar.get_height() / 2,
            str(int(value)),
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(output_dir / "02_missing_values.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Glucose and BMI distributions by outcome.
    # Boxplots use only available values; missing measurements are not imputed.
    plot_df = df[[OUTCOME_COLUMN, GLUCOSE_COLUMN, BMI_COLUMN]].copy()
    plot_df["Outcome"] = plot_df[OUTCOME_COLUMN].map({
        0: "Negative (0)",
        1: "Positive (1)",
    })
    plot_df = plot_df.drop(columns=[OUTCOME_COLUMN])

    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    palette = {"Negative (0)": "#4C78A8", "Positive (1)": "#F58518"}

    sns.boxplot(
        data=plot_df.dropna(subset=[GLUCOSE_COLUMN, "Outcome"]),
        x="Outcome",
        y=GLUCOSE_COLUMN,
        hue="Outcome",
        palette=palette,
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Glucose by Outcome")
    axes[0].set_xlabel("Outcome class")
    axes[0].set_ylabel("Glucose (mg/dL)")

    sns.boxplot(
        data=plot_df.dropna(subset=[BMI_COLUMN, "Outcome"]),
        x="Outcome",
        y=BMI_COLUMN,
        hue="Outcome",
        palette=palette,
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("BMI by Outcome")
    axes[1].set_xlabel("Outcome class")
    axes[1].set_ylabel("BMI (kg/m²)")

    fig.suptitle("Distributions of Glucose and BMI by Outcome", fontsize=15, y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "03_glucose_bmi_by_outcome.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Predictor correlation heatmap.
    # pandas computes pairwise correlations using available observations;
    # there is no imputation or inclusion of excel_row/outcome.
    correlation = df[PREDICTOR_COLUMNS].corr(method="pearson", min_periods=2)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap of Predictors")
    ax.set_xlabel("Predictor")
    ax.set_ylabel("Predictor")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    fig.savefig(output_dir / "04_predictor_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Compact numerical summaries for reproducibility and interpretation.
    print("\nEXPLORATORY DATA SUMMARY")
    print("========================")
    print(f"Input CSV: {input_path}")
    print(f"Records analyzed: {len(df)}")
    print("excel_row excluded: yes")
    print("Missing measurements imputed: no")

    print("\nOUTCOME COUNTS AND PERCENTAGES")
    for outcome, label in [(0, "Negative"), (1, "Positive")]:
        count = int(counts.loc[outcome])
        pct = float(percentages.loc[outcome])
        print(f"{label} ({outcome}): {count} ({pct:.1f}%)")

    print("\nMISSING VALUES BY PREDICTOR")
    for column, count in df[PREDICTOR_COLUMNS].isna().sum().items():
        print(f"{column}: {int(count)}")

    print("\nAVAILABLE GLUCOSE AND BMI BY OUTCOME")
    for outcome, label in [(0, "Negative"), (1, "Positive")]:
        subset = df.loc[df[OUTCOME_COLUMN] == outcome]
        for column in [GLUCOSE_COLUMN, BMI_COLUMN]:
            values = subset[column].dropna()
            if len(values):
                print(
                    f"{label} | {column}: n={len(values)}, "
                    f"median={values.median():.2f}, mean={values.mean():.2f}"
                )
            else:
                print(f"{label} | {column}: n=0")

    print("\nSTRONGEST ABSOLUTE PREDICTOR CORRELATIONS")
    corr_pairs = correlation.where(
        ~pd.DataFrame(
            [[i == j for j in range(len(correlation.columns))]
             for i in range(len(correlation.columns))],
            index=correlation.index,
            columns=correlation.columns,
        )
    ).stack().reset_index()
    corr_pairs.columns = ["Predictor 1", "Predictor 2", "Correlation"]
    corr_pairs["abs_corr"] = corr_pairs["Correlation"].abs()
    corr_pairs = corr_pairs.sort_values("abs_corr", ascending=False)
    seen = set()
    shown = 0
    for _, row in corr_pairs.iterrows():
        pair = frozenset((row["Predictor 1"], row["Predictor 2"]))
        if pair in seen:
            continue
        seen.add(pair)
        print(
            f"{row['Predictor 1']} vs {row['Predictor 2']}: "
            f"{row['Correlation']:.3f}"
        )
        shown += 1
        if shown == 5:
            break

    print(f"\nPNG charts saved in: {output_dir.resolve()}")
    for filename in [
        "01_outcome_counts.png",
        "02_missing_values.png",
        "03_glucose_bmi_by_outcome.png",
        "04_predictor_correlation_heatmap.png",
    ]:
        print(f"  {filename}")


if __name__ == "__main__":
    main()
