#!/usr/bin/env python3
"""Train Random Forest and XGBoost on the shared 80/20 and 70/30 splits.

Run:
    python train_models.py

Options (all optional):
    --cleaned cleaned_data.csv     cleaned data from clean_data.py
    --splits  shared_splits.csv    columns: excel_row, 80_20, 70_30 (train/test)
    --out     results              output folder
    --models  rf,xgb               which models to train (default: both)
    --n-jobs  -1                   CPU cores for tuning (default: all)

Requires: pandas numpy scikit-learn xgboost matplotlib

Method
------
* cleaned_data.csv and shared_splits.csv are joined on `excel_row`. That
  column is used ONLY to match records; it is never a model feature.
* Each split is handled independently: tuning uses the TRAIN rows only; the
  TEST rows are touched once, at the end.
* Missing predictors are handled inside a scikit-learn Pipeline, so the
  median imputer is re-fitted on the training part of every CV fold (no
  leakage from the validation fold or the test set). Missing-value indicator
  columns are added so the trees can still use "this was missing".
* Tuning: GridSearchCV, StratifiedKFold(5, shuffle=True, random_state=42),
  scoring = average precision. The best setting is refit on all train rows.
* Test scoring: average precision from predicted probabilities, plus
  precision / recall / F1 for the positive class at a 0.5 threshold.
* Baseline: DummyClassifier(strategy="prior") -> predicts the training
  positive rate for every patient.
* Validation curves: other settings fixed at the selected values, number of
  trees varied, train vs. 5-fold validation average precision.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.base import clone
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline

SEED = 42
THRESHOLD = 0.5
PREDICTORS = ["pregnancies", "glucose", "blood_pressure", "skin_thickness",
              "insulin", "bmi", "diabetes_pedigree", "age"]
TARGET = "outcome"
SPLIT_COLUMNS = ["80_20", "70_30"]
TREE_COUNTS = [10, 25, 50, 100, 150, 200, 300, 400, 500, 700]

RF_GRID = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [3, 5, None],
    "model__min_samples_leaf": [1, 3, 5],
    "model__max_features": ["sqrt", 0.5],
}
XGB_GRID = {
    "model__n_estimators": [100, 200, 400],
    "model__max_depth": [2, 3, 4],
    "model__learning_rate": [0.03, 0.1],
    "model__subsample": [0.8, 1.0],
    "model__colsample_bytree": [0.8, 1.0],
}
MODEL_NAMES = {"rf": "Random Forest", "xgb": "XGBoost"}


# --------------------------------------------------------------- data
def load_data(cleaned_path, splits_path):
    cleaned = pd.read_csv(cleaned_path)
    splits = pd.read_csv(splits_path)
    for col in ["excel_row"] + SPLIT_COLUMNS:
        if col not in splits.columns:
            sys.exit(f"{splits_path} is missing column '{col}'")
    # `excel_row` is used only to match records between the two files.
    df = cleaned.merge(splits, on="excel_row", how="outer",
                       validate="one_to_one", indicator=True)
    if (df["_merge"] != "both").any():
        bad = df.loc[df["_merge"] != "both", "excel_row"].tolist()[:10]
        sys.exit(f"Records do not match between the files, e.g. {bad}")
    df = df.drop(columns="_merge")
    for col in SPLIT_COLUMNS:
        values = set(df[col].unique())
        if not values <= {"train", "test"}:
            sys.exit(f"Unexpected values in split column {col}: {values}")
    return df


# ------------------------------------------------------------- models
def make_pipeline(kind, n_jobs):
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    if kind == "rf":
        model = RandomForestClassifier(random_state=SEED, n_jobs=n_jobs)
    else:
        from xgboost import XGBClassifier
        model = XGBClassifier(objective="binary:logistic",
                              eval_metric="logloss", tree_method="hist",
                              random_state=SEED, n_jobs=n_jobs)
    return Pipeline([("impute", imputer), ("model", model)])


def metrics_at_threshold(y_true, proba):
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "average_precision": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def tree_count_curve(estimator, X, y, cv):
    """Train/validation average precision vs. number of trees, other
    settings fixed. Returns two arrays shaped (len(TREE_COUNTS), n_folds)."""
    train_scores, val_scores = [], []
    for n in TREE_COUNTS:
        est = clone(estimator).set_params(model__n_estimators=n)
        r = cross_validate(est, X, y, cv=cv, scoring="average_precision",
                           return_train_score=True, n_jobs=1)
        train_scores.append(r["train_score"])
        val_scores.append(r["test_score"])
    return np.array(train_scores), np.array(val_scores)


def clean_params(params):
    return {k.replace("model__", ""): v for k, v in params.items()}


# ------------------------------------------------------------- charts
def plot_validation_curves(curves, split, out_dir):
    """curves: {model_name: (tree_counts, train_scores, val_scores, best_n)}"""
    fig, axes = plt.subplots(1, len(curves), figsize=(6.5 * len(curves), 5),
                             squeeze=False)
    for ax, (name, (counts, tr, va, best_n)) in zip(axes[0], curves.items()):
        for scores, label, color in [(tr, "Training folds", "#4C78A8"),
                                     (va, "Validation folds", "#E4572E")]:
            mean, std = scores.mean(axis=1), scores.std(axis=1)
            ax.plot(counts, mean, marker="o", label=label, color=color)
            ax.fill_between(counts, mean - std, mean + std, alpha=0.18,
                            color=color)
        ax.axvline(best_n, color="grey", linestyle="--",
                   label=f"Selected: {best_n} trees")
        ax.set_xlabel("Number of trees")
        ax.set_ylabel("Average precision (5-fold CV)")
        ax.set_title(f"{name}")
        ax.legend(loc="lower right")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Validation curves, {split.replace('_', '/')} split "
                 "(other settings fixed at the selected values; "
                 "band = ±1 SD across folds)", fontsize=12)
    fig.tight_layout()
    path = out_dir / f"validation_curves_{split}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_confusion_matrices(cm_rows, out_dir):
    cm = pd.DataFrame(cm_rows)
    splits = list(dict.fromkeys(cm["split"]))
    models = list(dict.fromkeys(cm["model"]))
    fig, axes = plt.subplots(len(splits), len(models),
                             figsize=(4.2 * len(models), 4 * len(splits)),
                             squeeze=False)
    for i, split in enumerate(splits):
        for j, model in enumerate(models):
            r = cm[(cm["split"] == split) & (cm["model"] == model)].iloc[0]
            mat = np.array([[r.tn, r.fp], [r.fn, r.tp]])
            ax = axes[i][j]
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=max(mat.max(), 1))
            for a in range(2):
                for b in range(2):
                    ax.text(b, a, str(mat[a, b]), ha="center", va="center",
                            fontsize=16, fontweight="bold",
                            color="white" if mat[a, b] > mat.max() * 0.6
                            else "black")
            ax.set_xticks([0, 1], ["Negative", "Positive"])
            ax.set_yticks([0, 1], ["Negative", "Positive"])
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"{model}\n{split.replace('_', '/')} split, "
                         f"threshold {THRESHOLD}")
    fig.tight_layout()
    path = out_dir / "confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--cleaned", default="cleaned_data.csv")
    ap.add_argument("--splits", default="shared_splits.csv")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", default="rf,xgb")
    ap.add_argument("--n-jobs", type=int, default=-1)
    args = ap.parse_args()

    kinds = [m.strip() for m in args.models.split(",") if m.strip()]
    if not set(kinds) <= set(MODEL_NAMES):
        sys.exit("--models must be a comma list of: rf, xgb")
    if "xgb" in kinds:
        try:
            import xgboost  # noqa: F401
        except ImportError:
            sys.exit("xgboost is not installed. Run: pip install xgboost\n"
                     "(or train only Random Forest with --models rf)")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.cleaned, args.splits)
    print(f"Joined {len(df)} records on excel_row")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    results, cm_rows, curve_paths = [], [], []

    for split in SPLIT_COLUMNS:
        train = df[df[split] == "train"]
        test = df[df[split] == "test"]
        X_tr, y_tr = train[PREDICTORS], train[TARGET].to_numpy()
        X_te, y_te = test[PREDICTORS], test[TARGET].to_numpy()
        print(f"\n=== Split {split}: train={len(train)} "
              f"(positives {y_tr.mean():.1%}), test={len(test)} "
              f"(positives {y_te.mean():.1%}) ===")

        base = {"split": split, "n_train": len(train), "n_test": len(test),
                "test_positive_rate": round(float(y_te.mean()), 4)}

        # ---- prior-probability baseline
        dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)
        res = metrics_at_threshold(y_te, dummy.predict_proba(X_te)[:, 1])
        results.append({**base, "model": "Prior-probability baseline",
                        **res, "cv_average_precision": np.nan,
                        "selected_settings": "predicts the training "
                        f"positive rate ({y_tr.mean():.3f}) for everyone"})
        cm_rows.append({"split": split, "model": "Prior-probability baseline",
                        **{k: res[k] for k in ["tn", "fp", "fn", "tp"]}})

        curves = {}
        for kind in kinds:
            name = MODEL_NAMES[kind]
            grid = RF_GRID if kind == "rf" else XGB_GRID
            pipe = make_pipeline(kind, args.n_jobs)
            n_fits = int(np.prod([len(v) for v in grid.values()])) * 5
            print(f"[{name}] tuning ({n_fits} fits)...", flush=True)
            t0 = time.time()
            search = GridSearchCV(pipe, grid, scoring="average_precision",
                                  cv=cv, refit=True, n_jobs=1,
                                  return_train_score=False)
            search.fit(X_tr, y_tr)
            best = clean_params(search.best_params_)
            print(f"[{name}] best CV AP = {search.best_score_:.4f} "
                  f"in {time.time() - t0:.0f}s; settings: {best}")

            pd.DataFrame(search.cv_results_).sort_values("rank_test_score") \
                .to_csv(out_dir / f"tuning_results_{split}_{kind}.csv",
                        index=False)

            # ---- score on the held-out test rows (one time only)
            proba = search.best_estimator_.predict_proba(X_te)[:, 1]
            res = metrics_at_threshold(y_te, proba)
            results.append({**base, "model": name, **res,
                            "cv_average_precision": search.best_score_,
                            "selected_settings": json.dumps(best)})
            cm_rows.append({"split": split, "model": name,
                            **{k: res[k] for k in ["tn", "fp", "fn", "tp"]}})

            # ---- validation curve over number of trees (train rows only)
            tr, va = tree_count_curve(search.best_estimator_, X_tr, y_tr, cv)
            curves[name] = (TREE_COUNTS, tr, va, best["n_estimators"])

        if curves:
            curve_paths.append(plot_validation_curves(curves, split, out_dir))

    # ---- save results
    res_df = pd.DataFrame(results)
    cols = ["split", "model", "average_precision", "precision", "recall", "f1",
            "tn", "fp", "fn", "tp", "cv_average_precision", "n_train",
            "n_test", "test_positive_rate", "selected_settings"]
    res_df = res_df[cols]
    num = ["average_precision", "precision", "recall", "f1",
           "cv_average_precision"]
    res_df[num] = res_df[num].round(4)
    res_df.to_csv(out_dir / "model_results.csv", index=False)
    pd.DataFrame(cm_rows).to_csv(out_dir / "confusion_matrices.csv",
                                 index=False)
    plot_confusion_matrices(cm_rows, out_dir)

    print("\n=== TEST RESULTS (threshold 0.5, positive class) ===")
    show = res_df[["split", "model"] + num[:4] + ["tn", "fp", "fn", "tp"]]
    print(show.to_string(index=False))
    print(f"\nSaved to {out_dir.resolve()}:")
    for p in sorted(out_dir.iterdir()):
        print("  ", p.name)


if __name__ == "__main__":
    main()
