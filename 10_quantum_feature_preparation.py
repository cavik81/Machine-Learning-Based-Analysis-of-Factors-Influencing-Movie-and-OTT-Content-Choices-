# -*- coding: utf-8 -*-
"""
PROGRAM 10: Quantum-ready feature selection and dimensionality audit
Project: Movie and OTT content choices in Kolkata

Input:
  outputs/program6_model_dataset_design/02_C4_primary_candidate_dataset.csv

Output:
  outputs/program10_quantum_feature_preparation/

Purpose:
  1. Reuse the C4 target and the same predictor definition as Programs 7-9.
  2. Measure fold-wise feature-selection stability using mutual information.
  3. Compare compact feature budgets (4, 6, 8 and 10 encoded features).
  4. Export selection-frequency and fold-level audit files.

Leakage control:
  Imputation, one-hot encoding, scaling and feature ranking are fitted only
  on each training fold. This program does not create a globally selected
  modelling dataset. Do not use its full-data feature ranks as a test-set
  performance estimate.

Note:
  One-hot encoding can produce more encoded columns than the 34 source
  predictors. The feature budget refers to encoded columns.
"""

from pathlib import Path
from datetime import datetime
import json
import warnings

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import f1_score, balanced_accuracy_score
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = (
    PROJECT_ROOT / "outputs" / "program6_model_dataset_design"
    / "02_C4_primary_candidate_dataset.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "program10_quantum_feature_preparation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "target_C4"
RANDOM_STATE = 42
N_SPLITS = 3
N_REPEATS = 5
FEATURE_BUDGETS = [4, 6, 8, 10]

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
if TARGET not in df.columns:
    candidates = [c for c in df.columns if c.strip().lower().startswith("c4.")]
    if len(candidates) == 1:
        TARGET = candidates[0]
    else:
        raise KeyError(f"C4 target not found. Available columns: {list(df.columns)}")

df = df.dropna(subset=[TARGET]).copy()
y = df[TARGET].astype(str)
X = df.drop(columns=[TARGET])

# Remove identifiers and any target/future-outcome columns if present.
drop_cols = [
    c for c in X.columns
    if c.strip().lower() in {
        "_source_row_id", "source_row_id", "response id", "response_id",
        "timestamp", "email", "email address"
    } or c.strip().upper().startswith(("F1.", "F2.", "F3.", "F4."))
]
X = X.drop(columns=drop_cols, errors="ignore")

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = [c for c in X.columns if c not in numeric_cols]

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

cv = RepeatedStratifiedKFold(
    n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
)
splits = list(cv.split(X, y))
selection_rows = []
fold_eval_rows = []
encoded_names_reference = None

for fold_id, (train_idx, test_idx) in enumerate(splits, start=1):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    prep = preprocessor
    Xt_train = prep.fit_transform(X_train)
    Xt_test = prep.transform(X_test)

    try:
        feature_names = prep.get_feature_names_out().tolist()
    except Exception:
        feature_names = [f"encoded_feature_{i+1}" for i in range(Xt_train.shape[1])]

    if hasattr(Xt_train, "toarray"):
        Xt_train = Xt_train.toarray()
        Xt_test = Xt_test.toarray()
    Xt_train = np.asarray(Xt_train, dtype=float)
    Xt_test = np.asarray(Xt_test, dtype=float)

    mi = mutual_info_classif(
        Xt_train, y_train,
        discrete_features=False,
        random_state=RANDOM_STATE
    )
    order = np.argsort(mi)[::-1]
    max_budget = min(max(FEATURE_BUDGETS), Xt_train.shape[1])

    for rank, idx in enumerate(order, start=1):
        selection_rows.append({
            "fold": fold_id,
            "encoded_feature": feature_names[idx],
            "mutual_information": float(mi[idx]),
            "rank": rank,
            "selected_top4": bool(rank <= min(4, len(order))),
            "selected_top6": bool(rank <= min(6, len(order))),
            "selected_top8": bool(rank <= min(8, len(order))),
            "selected_top10": bool(rank <= min(10, len(order)))
        })

    for budget in FEATURE_BUDGETS:
        k = min(budget, Xt_train.shape[1])
        selected = order[:k]
        # A small classical probe is used only to assess whether compact
        # representations retain useful information; it is not the final
        # quantum model benchmark.
        probe = LogisticRegression(
            C=1.0, class_weight="balanced", max_iter=3000,
            random_state=RANDOM_STATE
        )
        probe.fit(Xt_train[:, selected], y_train)
        pred = probe.predict(Xt_test[:, selected])
        fold_eval_rows.append({
            "fold": fold_id,
            "feature_budget": budget,
            "actual_encoded_features": k,
            "probe_model": "Balanced Logistic Regression",
            "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred)
        })

selection_df = pd.DataFrame(selection_rows)
eval_df = pd.DataFrame(fold_eval_rows)

freq = (
    selection_df.groupby("encoded_feature", as_index=False)
    .agg(
        mean_mutual_information=("mutual_information", "mean"),
        sd_mutual_information=("mutual_information", "std"),
        mean_rank=("rank", "mean"),
        selected_top4_folds=("selected_top4", "sum"),
        selected_top6_folds=("selected_top6", "sum"),
        selected_top8_folds=("selected_top8", "sum"),
        selected_top10_folds=("selected_top10", "sum")
    )
    .sort_values(["selected_top6_folds", "mean_mutual_information"], ascending=False)
)

eval_summary = (
    eval_df.groupby("feature_budget", as_index=False)
    .agg(
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std")
    )
)

selection_df.to_csv(OUTPUT_DIR / "01_foldwise_feature_ranking.csv", index=False, encoding="utf-8-sig")
freq.to_csv(OUTPUT_DIR / "02_feature_selection_stability.csv", index=False, encoding="utf-8-sig")
eval_df.to_csv(OUTPUT_DIR / "03_compact_feature_probe_fold_metrics.csv", index=False, encoding="utf-8-sig")
eval_summary.to_csv(OUTPUT_DIR / "04_compact_feature_budget_summary.csv", index=False, encoding="utf-8-sig")

run_summary = {
    "program": "10_quantum_feature_preparation",
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "input_file": str(INPUT_FILE),
    "output_directory": str(OUTPUT_DIR),
    "n_rows": int(len(df)),
    "n_source_predictors": int(X.shape[1]),
    "n_encoded_features_after_fold_preprocessing": int(
        selection_df["encoded_feature"].nunique()
    ),
    "numeric_source_predictors": numeric_cols,
    "categorical_source_predictors": categorical_cols,
    "excluded_columns": drop_cols,
    "class_counts": {str(k): int(v) for k, v in y.value_counts().items()},
    "cv": {
        "method": "RepeatedStratifiedKFold",
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "folds": len(splits),
        "random_state": RANDOM_STATE
    },
    "feature_budgets": FEATURE_BUDGETS,
    "selection_method": "Mutual information fitted independently within each training fold",
    "probe_model": "Balanced Logistic Regression",
    "limitations": [
        "The probe model is a feature-budget diagnostic, not the final classical or quantum benchmark.",
        "Feature ranks can vary across folds and are not causal effects.",
        "The smallest target class has very few observations, so selection stability and class-specific performance are uncertain.",
        "No feature selection was fitted on the complete dataset for final testing.",
        "The program does not claim quantum advantage."
    ]
}
with open(OUTPUT_DIR / "05_program10_summary.json", "w", encoding="utf-8") as f:
    json.dump(run_summary, f, indent=2, ensure_ascii=False)

print("PROGRAM 10 COMPLETED")
print(f"Rows: {len(df)} | Source predictors: {X.shape[1]}")
print(f"Encoded feature count observed across folds: {selection_df['encoded_feature'].nunique()}")
print("\nCompact feature budget summary:")
print(eval_summary.to_string(index=False))
print(f"\nOutputs saved to: {OUTPUT_DIR}")
