# -*- coding: utf-8 -*-
"""
PROGRAM 9: Conservative model-configuration and class-weight sensitivity analysis
Project: Movie and OTT content choices in Kolkata

Input:
  outputs/program6_model_dataset_design/02_C4_primary_candidate_dataset.csv

Output:
  outputs/program9_model_optimisation_C4/

This program evaluates a small, pre-specified set of model configurations on
identical repeated stratified folds. It does NOT use an inner hyperparameter
search, SMOTE, or external validation. Because the smallest target class has
only seven observations, a conventional nested search would be highly
unstable. The repeated-CV results are therefore model-selection diagnostics,
not an unbiased final generalisation estimate.

All preprocessing is fitted separately within each training fold.
"""

from pathlib import Path
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------- PATHS ---------------------------------
PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = (
    PROJECT_ROOT / "outputs" / "program6_model_dataset_design"
    / "02_C4_primary_candidate_dataset.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "program9_model_optimisation_C4"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Program 6 exports the C4 target under this standardized name.
TARGET = "target_C4"
RANDOM_STATE = 42
N_SPLITS = 3
N_REPEATS = 5

# --------------------------- LOAD DATA -----------------------------
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}\n"
        "Run Program 6 successfully before Program 9."
    )

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
if TARGET not in df.columns:
    candidates = [
        c for c in df.columns
        if c.strip().lower() == "target_c4"
        or c.strip().lower().startswith("c4.")
    ]
    if len(candidates) == 1:
        TARGET = candidates[0]
    else:
        raise KeyError(
            "Could not identify the C4 target. Expected 'target_C4' or one "
            f"C4 questionnaire column. Available columns: {list(df.columns)}"
        )

df = df.dropna(subset=[TARGET]).copy()
y = df[TARGET].astype(str)
X = df.drop(columns=[TARGET])

# Exclude identifiers and any accidental target-derived columns.
id_like = [
    c for c in X.columns
    if c.strip().lower() in {
        "_source_row_id", "source_row_id", "response id", "response_id",
        "timestamp", "email address", "email"
    }
]
X = X.drop(columns=id_like, errors="ignore")

# F1-F4 are future-intention/outcome variables and are excluded from C4.
future_outcome_cols = [c for c in X.columns if c.strip().upper().startswith(("F1.", "F2.", "F3.", "F4."))]
X = X.drop(columns=future_outcome_cols, errors="ignore")

# Detect numeric and categorical fields from observed data.
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

# Keep all columns as predictors except known leakage/identifier exclusions.
# E1-E17 are retained; Program 8 already tested core-only vs full-set ablation.
preprocessor = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols)
    ],
    remainder="drop"
)

class_counts = y.value_counts()
if class_counts.min() < N_SPLITS:
    raise ValueError(
        f"Smallest class has {class_counts.min()} cases; "
        f"cannot safely create {N_SPLITS} stratified folds."
    )

# --------------------- PRE-SPECIFIED CONFIGURATIONS ----------------
# The grid is deliberately small to limit overfitting and computation.
configs = []

for cw in [None, "balanced"]:
    for C in [0.1, 1.0, 10.0]:
        configs.append({
            "model": "Logistic Regression",
            "config": f"class_weight={cw}; C={C}",
            "estimator": LogisticRegression(
                C=C, class_weight=cw, max_iter=5000,
                solver="lbfgs", random_state=RANDOM_STATE
            )
        })

for cw in [None, "balanced"]:
    for leaf in [2, 4]:
        configs.append({
            "model": "Extra Trees",
            "config": f"class_weight={cw}; min_samples_leaf={leaf}",
            "estimator": ExtraTreesClassifier(
                n_estimators=400, max_features="sqrt",
                min_samples_leaf=leaf, class_weight=cw,
                random_state=RANDOM_STATE, n_jobs=-1
            )
        })

for cw in [None, "balanced"]:
    for C in [0.1, 1.0, 10.0]:
        configs.append({
            "model": "RBF-SVM",
            "config": f"class_weight={cw}; C={C}; gamma=scale",
            "estimator": SVC(
                C=C, kernel="rbf", gamma="scale",
                class_weight=cw, probability=False,
                random_state=RANDOM_STATE
            )
        })

# Generate the same split list once, then reuse it for every configuration.
cv = RepeatedStratifiedKFold(
    n_splits=N_SPLITS, n_repeats=N_REPEATS,
    random_state=RANDOM_STATE
)
splits = list(cv.split(X, y))
fold_rows = []
prediction_rows = []
confusion_rows = []

labels = sorted(y.unique())

# --------------------------- EVALUATION ----------------------------
for cfg_index, item in enumerate(configs, start=1):
    print(f"[{cfg_index}/{len(configs)}] {item['model']} | {item['config']}")
    for fold_no, (train_idx, test_idx) in enumerate(splits, start=1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        pipe = Pipeline([
            ("preprocess", preprocessor),
            ("model", item["estimator"])
        ])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)

        fold_rows.append({
            "model": item["model"],
            "configuration": item["config"],
            "fold": fold_no,
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0),
            "macro_precision": precision_score(y_test, pred, average="macro", zero_division=0),
            "macro_recall": recall_score(y_test, pred, average="macro", zero_division=0),
        })

        cm = confusion_matrix(y_test, pred, labels=labels)
        for i, actual in enumerate(labels):
            for j, predicted in enumerate(labels):
                confusion_rows.append({
                    "model": item["model"],
                    "configuration": item["config"],
                    "fold": fold_no,
                    "actual_class": actual,
                    "predicted_class": predicted,
                    "count": int(cm[i, j])
                })

        for row_index, (actual, predicted) in enumerate(zip(y_test, pred)):
            prediction_rows.append({
                "model": item["model"],
                "configuration": item["config"],
                "fold": fold_no,
                "source_index": str(y_test.index[row_index]),
                "actual": actual,
                "predicted": predicted
            })

fold_df = pd.DataFrame(fold_rows)
pred_df = pd.DataFrame(prediction_rows)
cm_df = pd.DataFrame(confusion_rows)

summary = (
    fold_df.groupby(["model", "configuration"], as_index=False)
    .agg(
        accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        macro_precision_mean=("macro_precision", "mean"),
        macro_recall_mean=("macro_recall", "mean")
    )
    .sort_values(["macro_f1_mean", "balanced_accuracy_mean"], ascending=False)
)

# Configuration-level rank is descriptive only; no significance tests are run.
summary.insert(0, "descriptive_rank_by_macro_f1", range(1, len(summary) + 1))

fold_df.to_csv(OUTPUT_DIR / "01_configuration_fold_metrics.csv", index=False, encoding="utf-8-sig")
summary.to_csv(OUTPUT_DIR / "02_configuration_comparison_summary.csv", index=False, encoding="utf-8-sig")
pred_df.to_csv(OUTPUT_DIR / "03_repeated_test_predictions.csv", index=False, encoding="utf-8-sig")
cm_df.to_csv(OUTPUT_DIR / "04_fold_confusion_matrices.csv", index=False, encoding="utf-8-sig")

# Best configuration per algorithm, selected by mean macro-F1.
best_by_model = (
    summary.sort_values(["model", "macro_f1_mean"], ascending=[True, False])
    .groupby("model", as_index=False).head(1)
)
best_by_model.to_csv(OUTPUT_DIR / "05_best_configuration_per_model.csv", index=False, encoding="utf-8-sig")

run_summary = {
    "program": "09_model_optimisation_C4",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "input_file": str(INPUT_FILE),
    "output_directory": str(OUTPUT_DIR),
    "n_rows": int(len(df)),
    "n_predictors": int(X.shape[1]),
    "numeric_predictors": numeric_cols,
    "categorical_predictors": categorical_cols,
    "excluded_identifier_columns": id_like,
    "excluded_F1_F4_columns": future_outcome_cols,
    "class_counts": {str(k): int(v) for k, v in class_counts.items()},
    "cv": {
        "method": "RepeatedStratifiedKFold",
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "folds_per_configuration": len(splits),
        "random_state": RANDOM_STATE
    },
    "configurations_evaluated": len(configs),
    "models": ["Logistic Regression", "Extra Trees", "RBF-SVM"],
    "important_limitations": [
        "The smallest C4 class contains very few observations; class-specific metrics are unstable.",
        "Configurations were compared on the same repeated-CV splits; selecting the top configuration using these results introduces selection optimism.",
        "These results are model-selection diagnostics, not an independent final performance estimate.",
        "Repeated folds overlap in respondents and are not independent inferential samples.",
        "No SMOTE, external validation, or statistical significance testing was performed.",
        "All imputation, scaling, and one-hot encoding were fitted within each training fold."
    ]
}
with open(OUTPUT_DIR / "06_program9_summary.json", "w", encoding="utf-8") as f:
    json.dump(run_summary, f, indent=2, ensure_ascii=False)

print("\nPROGRAM 9 COMPLETED")
print(f"Rows: {len(df)} | Predictors: {X.shape[1]} | Configurations: {len(configs)}")
print("\nTop configurations by mean macro-F1:")
print(summary.head(10).to_string(index=False))
print(f"\nOutputs saved to:\n{OUTPUT_DIR}")
print("\nIMPORTANT: Treat rankings as exploratory configuration-selection evidence,")
print("not as an unbiased final estimate of generalisation performance.")
