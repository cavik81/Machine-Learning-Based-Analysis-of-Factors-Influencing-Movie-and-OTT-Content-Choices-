# -*- coding: utf-8 -*-
"""
PROGRAM 8 – ROBUSTNESS AND FEATURE ANALYSIS FOR C4
- Fold-wise permutation importance on held-out folds.
- Ablation: demographic/behavioural predictors vs full set (+ E1-E17).
- Model stability across repeated stratified CV folds.
- Minority-class sensitivity summaries.
- All preprocessing is fitted inside each training fold.
No causal interpretation is supported by feature importance.
"""
from pathlib import Path
import json, warnings, traceback, sys
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = PROJECT_ROOT / "outputs" / "program6_model_dataset_design" / "02_C4_primary_candidate_dataset.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "program8_robustness_feature_analysis"
RANDOM_STATE = 42
N_SPLITS = 3
N_REPEATS = 5
PERMUTATION_REPEATS = 5

def make_preprocessor(X):
    numeric_cols = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    transformers = []
    if numeric_cols:
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("cat", cat_pipe, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")

def model_specs():
    return {
        "Multinomial_Logistic_Regression": LogisticRegression(
            max_iter=3000, class_weight="balanced", solver="lbfgs"
        ),
        "Extra_Trees": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "RBF_SVM": SVC(C=1.0, kernel="rbf", class_weight="balanced")
    }

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")
    df = pd.read_csv(INPUT_FILE)
    if "target_C4" not in df.columns:
        raise ValueError("Required target_C4 column is missing.")
    y = df["target_C4"].astype(str)
    excluded = {"target_C4", "source_row_id"}
    X_full = df.drop(columns=[c for c in excluded if c in df.columns])
    # E-items were saved as ordinal numeric columns ending in __ordinal.
    e_cols = [c for c in X_full.columns if c.startswith("E") and c.endswith("__ordinal")]
    X_core = X_full.drop(columns=e_cols)
    if not e_cols:
        raise ValueError("No E1-E17 ordinal predictors detected; inspect Program 6 dataset.")
    class_counts = y.value_counts()
    if class_counts.min() < N_SPLITS:
        raise ValueError(f"Smallest class count {class_counts.min()} is below n_splits={N_SPLITS}.")

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )
    fold_rows, importance_rows, class_recall_rows = [], [], []
    split_list = list(cv.split(X_full, y))

    for model_name, estimator in model_specs().items():
        for fold_no, (train_idx, test_idx) in enumerate(split_list, start=1):
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            for feature_set_name, X in [("Core_demographic_behaviour", X_core),
                                        ("Full_core_plus_E1_E17", X_full)]:
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                pipe = Pipeline([
                    ("preprocess", make_preprocessor(X_train)),
                    ("model", estimator)
                ])
                pipe.fit(X_train, y_train)
                pred = pipe.predict(X_test)
                fold_rows.append({
                    "model": model_name, "feature_set": feature_set_name,
                    "fold": fold_no, "accuracy": accuracy_score(y_test, pred),
                    "balanced_accuracy": balanced_accuracy_score(y_test, pred),
                    "macro_f1": f1_score(y_test, pred, average="macro", zero_division=0),
                    "weighted_f1": f1_score(y_test, pred, average="weighted", zero_division=0)
                })
                for cls in sorted(y.unique()):
                    class_recall_rows.append({
                        "model": model_name, "feature_set": feature_set_name,
                        "fold": fold_no, "class": cls,
                        "support": int((y_test == cls).sum()),
                        "recall": recall_score(y_test, pred, labels=[cls],
                                               average="macro", zero_division=0)
                    })
                # Importance is calculated on held-out fold rows, with the full set only.
                if feature_set_name == "Full_core_plus_E1_E17":
                    perm = permutation_importance(
                        pipe, X_test, y_test, scoring="f1_macro",
                        n_repeats=PERMUTATION_REPEATS,
                        random_state=RANDOM_STATE + fold_no,
                        n_jobs=-1
                    )
                    for col, mean_imp, sd_imp in zip(X.columns, perm.importances_mean,
                                                     perm.importances_std):
                        importance_rows.append({
                            "model": model_name, "fold": fold_no,
                            "feature": col, "importance_mean": float(mean_imp),
                            "importance_sd": float(sd_imp)
                        })

    fold_df = pd.DataFrame(fold_rows)
    importance_df = pd.DataFrame(importance_rows)
    recall_df = pd.DataFrame(class_recall_rows)
    fold_df.to_csv(OUTPUT_DIR / "01_fold_metrics_ablation.csv", index=False)
    importance_df.to_csv(OUTPUT_DIR / "02_foldwise_permutation_importance.csv", index=False)
    recall_df.to_csv(OUTPUT_DIR / "03_class_recall_by_fold.csv", index=False)

    summary = (fold_df.groupby(["model", "feature_set"])
               .agg(accuracy_mean=("accuracy","mean"), accuracy_sd=("accuracy","std"),
                    balanced_accuracy_mean=("balanced_accuracy","mean"),
                    balanced_accuracy_sd=("balanced_accuracy","std"),
                    macro_f1_mean=("macro_f1","mean"), macro_f1_sd=("macro_f1","std"),
                    weighted_f1_mean=("weighted_f1","mean"),
                    weighted_f1_sd=("weighted_f1","std")).reset_index())
    summary.to_csv(OUTPUT_DIR / "04_ablation_model_summary.csv", index=False)

    imp_summary = (importance_df.groupby(["model","feature"])
                   .agg(importance_mean=("importance_mean","mean"),
                        importance_sd_between_folds=("importance_mean","std"),
                        within_fold_permutation_sd=("importance_sd","mean"))
                   .reset_index().sort_values(["model","importance_mean"], ascending=[True,False]))
    imp_summary.to_csv(OUTPUT_DIR / "05_permutation_importance_summary.csv", index=False)

    recall_summary = (recall_df.groupby(["model","feature_set","class"])
                      .agg(mean_recall=("recall","mean"), sd_recall=("recall","std"),
                           total_test_support_across_repeats=("support","sum"))
                      .reset_index())
    recall_summary.to_csv(OUTPUT_DIR / "06_minority_class_sensitivity_summary.csv", index=False)

    result = {
        "program": "08_robustness_feature_analysis",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": str(INPUT_FILE), "output_directory": str(OUTPUT_DIR),
        "n_rows": int(len(df)), "n_predictors_full": int(X_full.shape[1]),
        "n_core_predictors": int(X_core.shape[1]), "n_E_items": int(len(e_cols)),
        "class_counts": {str(k): int(v) for k,v in class_counts.items()},
        "cv": {"method":"RepeatedStratifiedKFold","n_splits":N_SPLITS,
               "n_repeats":N_REPEATS,"folds_per_model":len(split_list),
               "random_state":RANDOM_STATE},
        "permutation_repeats_per_fold": PERMUTATION_REPEATS,
        "models": list(model_specs().keys()),
        "important_interpretation_note": [
            "Permutation importance is a predictive diagnostic, not a causal effect.",
            "Correlated predictors can share or mask importance.",
            "Fold-level results are dependent and are not independent inferential samples.",
            "Repeated test support counts include repeated appearances across CV repetitions.",
            "Core-only and full-set comparison is an ablation experiment, not proof of incremental causal influence.",
            "Smallest class estimates remain unstable."
        ]
    }
    (OUTPUT_DIR / "07_program8_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("PROGRAM 8 COMPLETED")
    print(f"Rows: {len(df)} | Core predictors: {X_core.shape[1]} | Full predictors: {X_full.shape[1]}")
    print(f"Outputs: {OUTPUT_DIR}")
    print("No external validation or causal inference was performed.")

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("PROGRAM 8 FAILED:", exc)
        traceback.print_exc()
        sys.exit(1)
