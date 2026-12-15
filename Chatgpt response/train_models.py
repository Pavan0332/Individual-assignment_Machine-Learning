#!/usr/bin/env python3
"""
Train and evaluate Random Forest and XGBoost using the supplied shared splits.

Inputs (default):
    cleaned_data.csv
    shared_splits.csv

Outputs:
    model_results.csv
    model_figures/
        confusion_matrix_80_20.png
        confusion_matrix_70_30.png
        validation_curve_random_forest_80_20.png
        validation_curve_xgboost_80_20.png
        validation_curve_random_forest_70_30.png
        validation_curve_xgboost_70_30.png

Run:
    python train_models.py

Optional:
    python train_models.py cleaned_data.csv shared_splits.csv model_results.csv model_figures
"""

import argparse
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from xgboost import XGBClassifier


TARGET = "Outcome / Target"
ROW_ID = "excel_row"
FEATURES = [
    "Pregnancies",
    "glucose_level (mg/dL)",
    "Blood Pressure",
    "SKIN_THICKNESS",
    "Insulin (mu U/ml)",
    "BMI",
    "Diabetes_Pedigree_Func",
    "Age",
]

SPLITS = {
    "80_20": "80_20",
    "70_30": "70_30",
}

TREE_COUNTS = [50, 100, 200]


def make_cv(seed=42):
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)


def build_searches(seed=42):
    """Return leakage-safe pipelines and compact hyperparameter grids."""

    rf_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            random_state=seed,
            n_jobs=1,
            class_weight=None,
        )),
    ])
    rf_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [None, 8],
        "model__min_samples_leaf": [1],
        "model__max_features": ["sqrt"],
    }

    xgb_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
            verbosity=0,
        )),
    ])
    xgb_grid = {
        "model__n_estimators": [50, 100, 200],
        "model__max_depth": [2, 4],
        "model__learning_rate": [0.05],
        "model__subsample": [0.8],
        "model__colsample_bytree": [0.8],
        "model__min_child_weight": [1],
    }

    return (
        ("Random Forest", rf_pipeline, rf_grid),
        ("XGBoost", xgb_pipeline, xgb_grid),
    )


def get_probabilities(estimator, X):
    return estimator.predict_proba(X)[:, 1]


def evaluate(name, split_name, y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "split": split_name,
        "model": name,
        "average_precision": average_precision_score(y_true, probabilities),
        "precision_positive": precision_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "recall_positive": recall_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
        "f1_positive": f1_score(
            y_true, predictions, pos_label=1, zero_division=0
        ),
    }, predictions


def save_confusion_figure(split_name, y_test, predictions_by_model, out_dir):
    names = list(predictions_by_model)
    fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 4.5))
    if len(names) == 1:
        axes = [axes]

    for ax, name in zip(axes, names):
        matrix = confusion_matrix(y_test, predictions_by_model[name], labels=[0, 1])
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            xticklabels=["Predicted 0", "Predicted 1"],
            yticklabels=["Actual 0", "Actual 1"],
            ax=ax,
        )
        ax.set_title(name)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("Actual class")

    fig.suptitle(f"Confusion Matrices — {split_name.replace('_', '/')} Split")
    fig.tight_layout()
    fig.savefig(
        out_dir / f"confusion_matrix_{split_name}.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_validation_curve(model_name, split_name, search, out_dir):
    """
    Plot mean five-fold validation AP against tree count using the
    GridSearchCV results. For each tree count, retain the best mean score
    across the other searched hyperparameters.
    """
    results = pd.DataFrame(search.cv_results_)
    tree_key = "param_model__n_estimators"
    means = []
    stds = []

    for n_trees in TREE_COUNTS:
        rows = results[results[tree_key].astype(int) == n_trees]
        if rows.empty:
            means.append(np.nan)
            stds.append(np.nan)
        else:
            best_index = rows["mean_test_score"].idxmax()
            means.append(float(results.loc[best_index, "mean_test_score"]))
            stds.append(float(results.loc[best_index, "std_test_score"]))

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.errorbar(
        TREE_COUNTS, means, yerr=stds,
        marker="o", linewidth=2, capsize=4,
        label="Best mean five-fold validation AP (±1 SD)",
    )
    ax.set_title(
        f"{model_name}: Validation Average Precision vs Number of Trees\n"
        f"{split_name.replace('_', '/')} Training Split"
    )
    ax.set_xlabel("Number of trees (n_estimators)")
    ax.set_ylabel("Five-fold validation average precision")
    ax.set_xticks(TREE_COUNTS)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    filename = (
        f"validation_curve_{'random_forest' if model_name == 'Random Forest' else 'xgboost'}"
        f"_{split_name}.png"
    )
    fig.savefig(out_dir / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return means, stds


def main():
    parser = argparse.ArgumentParser(
        description="Tune and evaluate Random Forest and XGBoost on shared splits."
    )
    parser.add_argument("cleaned_csv", nargs="?", default="cleaned_data.csv")
    parser.add_argument("splits_csv", nargs="?", default="shared_splits.csv")
    parser.add_argument("results_csv", nargs="?", default="model_results.csv")
    parser.add_argument("figures_dir", nargs="?", default="model_figures")
    args = parser.parse_args()

    cleaned_path = Path(args.cleaned_csv)
    splits_path = Path(args.splits_csv)
    results_path = Path(args.results_csv)
    figures_dir = Path(args.figures_dir)

    if not cleaned_path.is_file():
        raise FileNotFoundError(f"Cleaned data file not found: {cleaned_path}")
    if not splits_path.is_file():
        raise FileNotFoundError(f"Shared split file not found: {splits_path}")

    figures_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(cleaned_path)
    split_data = pd.read_csv(splits_path)

    required_data = set([ROW_ID, TARGET] + FEATURES)
    required_splits = {ROW_ID, "80_20", "70_30"}

    if not required_data.issubset(data.columns):
        raise ValueError(
            f"Cleaned CSV is missing columns: {sorted(required_data - set(data.columns))}"
        )
    if not required_splits.issubset(split_data.columns):
        raise ValueError(
            f"Split CSV is missing columns: {sorted(required_splits - set(split_data.columns))}"
        )

    if data[ROW_ID].duplicated().any():
        raise ValueError("cleaned_data.csv contains duplicate excel_row values.")
    if split_data[ROW_ID].duplicated().any():
        raise ValueError("shared_splits.csv contains duplicate excel_row values.")

    # excel_row is used only to align the two files. It is never a predictor.
    merged = data.merge(
        split_data[[ROW_ID, "80_20", "70_30"]],
        on=ROW_ID,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = merged["_merge"] != "both"
    if unmatched.any():
        raise ValueError(
            f"Files do not contain the same excel_row records. "
            f"Unmatched rows: {int(unmatched.sum())}"
        )
    merged = merged.drop(columns=["_merge"]).sort_values(ROW_ID).reset_index(drop=True)

    # Target and predictors only; excel_row and split labels are not features.
    X_all = merged[FEATURES].apply(pd.to_numeric, errors="coerce")
    y_all = pd.to_numeric(merged[TARGET], errors="coerce")

    if y_all.isna().any():
        raise ValueError("Outcome contains missing or unrecognized labels.")
    y_all = y_all.astype(int)
    if set(y_all.unique()) != {0, 1}:
        raise ValueError("Expected a binary outcome coded as 0 and 1.")

    cv = make_cv()
    searches = build_searches()
    result_rows = []
    validation_summaries = {}

    for split_name, split_column in SPLITS.items():
        labels = merged[split_column].astype(str).str.strip().str.lower()
        if not set(labels.unique()).issubset({"train", "test"}):
            raise ValueError(
                f"{split_column} must contain only 'train' and 'test'; "
                f"found {sorted(labels.unique())}"
            )

        train_mask = labels.eq("train").to_numpy()
        test_mask = labels.eq("test").to_numpy()

        X_train = X_all.loc[train_mask].copy()
        X_test = X_all.loc[test_mask].copy()
        y_train = y_all.loc[train_mask].copy()
        y_test = y_all.loc[test_mask].copy()

        if y_train.value_counts().min() < 5:
            raise ValueError(f"Not enough minority-class training rows for 5-fold CV in {split_name}.")

        print(f"\n{'=' * 65}")
        print(f"SPLIT: {split_name.replace('_', '/')}")
        print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
        print(f"Training outcomes: {y_train.value_counts().sort_index().to_dict()}")
        print(f"Test outcomes: {y_test.value_counts().sort_index().to_dict()}")

        predictions_by_model = {}

        # Simple baseline: predict the training-set prior probability.
        baseline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="prior")),
        ])
        baseline.fit(X_train, y_train)
        baseline_prob = get_probabilities(baseline, X_test)
        baseline_row, baseline_pred = evaluate(
            "Dummy prior baseline", split_name, y_test, baseline_prob
        )
        result_rows.append(baseline_row)
        predictions_by_model["Dummy prior baseline"] = baseline_pred

        for model_name, pipeline, parameter_grid in searches:
            search = GridSearchCV(
                estimator=pipeline,
                param_grid=parameter_grid,
                scoring="average_precision",
                cv=cv,
                refit=True,
                n_jobs=1,
                verbose=0,
                error_score="raise",
                return_train_score=False,
            )
            search.fit(X_train, y_train)

            test_prob = get_probabilities(search.best_estimator_, X_test)
            result_row, test_pred = evaluate(
                model_name, split_name, y_test, test_prob
            )
            result_row["best_cv_average_precision"] = search.best_score_
            result_row["best_parameters"] = str(search.best_params_)
            result_rows.append(result_row)
            predictions_by_model[model_name] = test_pred

            print(f"\n{model_name}")
            print(f"  Best 5-fold CV average precision: {search.best_score_:.4f}")
            print(f"  Best parameters: {search.best_params_}")
            print(
                "  Test AP={:.4f} | Precision={:.4f} | Recall={:.4f} | F1={:.4f}".format(
                    result_row["average_precision"],
                    result_row["precision_positive"],
                    result_row["recall_positive"],
                    result_row["f1_positive"],
                )
            )

            means, stds = save_validation_curve(
                model_name, split_name, search, figures_dir
            )
            validation_summaries[(split_name, model_name)] = (means, stds)

        print("\nDummy prior baseline")
        print(
            "  Test AP={:.4f} | Precision={:.4f} | Recall={:.4f} | F1={:.4f}".format(
                baseline_row["average_precision"],
                baseline_row["precision_positive"],
                baseline_row["recall_positive"],
                baseline_row["f1_positive"],
            )
        )

        save_confusion_figure(
            split_name, y_test, predictions_by_model, figures_dir
        )

    results = pd.DataFrame(result_rows)
    # Consistent column order; baseline has no tuned CV score/parameters.
    columns = [
        "split",
        "model",
        "average_precision",
        "precision_positive",
        "recall_positive",
        "f1_positive",
        "best_cv_average_precision",
        "best_parameters",
    ]
    results = results.reindex(columns=columns)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_path, index=False)

    print(f"\n{'=' * 65}")
    print("TEST RESULTS")
    print(results[
        ["split", "model", "average_precision",
         "precision_positive", "recall_positive", "f1_positive"]
    ].to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    print("\nFILES SAVED")
    print(f"Results CSV: {results_path.resolve()}")
    print(f"Figures folder: {figures_dir.resolve()}")
    for path in sorted(figures_dir.glob("*.png")):
        print(f"  {path.name}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=FutureWarning)
    main()
