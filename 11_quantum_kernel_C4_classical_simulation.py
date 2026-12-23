# -*- coding: utf-8 -*-
"""
PROGRAM 11: C4 quantum-kernel classification using classical CPU statevector simulation
Project: Movie and OTT content choices in Kolkata

IMPORTANT:
- This program runs locally on a CLASSICAL computer.
- Qiskit Statevector simulates quantum circuits using classical CPU memory/arithmetic.
- No physical quantum computer, IBM Quantum backend, Aer GPU or cloud runtime is used.
- The initial pilot is deliberately limited to 4- and 6-qubit feature budgets.
- All preprocessing and mutual-information feature selection are fitted inside each
  training fold to reduce data leakage.

Input:
  outputs/program6_model_dataset_design/02_C4_primary_candidate_dataset.csv

Output:
  outputs/program11_quantum_kernel_C4_classical_simulation/

Install in the project's virtual environment:
  python -m pip install --upgrade pip
  python -m pip install "qiskit>=1.0,<3.0" numpy pandas scipy scikit-learn psutil

Run:
  & "E:\\MCA2026 Project\\Minor Project\\Movie_OTT\\.venv\\Scripts\\python.exe" `
    "E:\\MCA2026 Project\\Minor Project\\Movie_OTT\\11_quantum_kernel_C4_classical_simulation.py"

If Qiskit is already installed, first check:
  python -c "import qiskit; print(qiskit.__version__)"
"""

from pathlib import Path
from datetime import datetime
import json
import time
import warnings
import platform
import sys
import traceback

import numpy as np
import pandas as pd
import psutil

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    classification_report, confusion_matrix
)

try:
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
except Exception as exc:
    raise ImportError(
        "Qiskit import failed. Install a compatible Qiskit release in this "
        "virtual environment with: python -m pip install 'qiskit>=1.0,<3.0'"
    ) from exc

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------- USER PATHS ----------------
PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = (
    PROJECT_ROOT / "outputs" / "program6_model_dataset_design"
    / "02_C4_primary_candidate_dataset.csv"
)
OUTPUT_DIR = (
    PROJECT_ROOT / "outputs"
    / "program11_quantum_kernel_C4_classical_simulation"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- PILOT SETTINGS ----------------
TARGET = "target_C4"
RANDOM_STATE = 42
N_SPLITS = 3
N_REPEATS = 2                 # pilot: 6 folds, not the final 15-fold design
FEATURE_BUDGETS = [4, 6]      # number of selected encoded features = qubits
SVC_C = 1.0
CLASS_WEIGHT = "balanced"
MAX_ROWS = None               # keep all eligible C4 rows
ANGLE_MIN = 0.0
ANGLE_MAX = np.pi

# ---------------- HELPERS ----------------
def make_one_hot_encoder():
    # Compatible with old and new scikit-learn releases.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)

def build_preprocessor(numeric_cols, categorical_cols):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", make_one_hot_encoder())
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols)
        ],
        remainder="drop",
        verbose_feature_names_out=True
    )

def feature_map_statevector(x):
    """
    Small entangling data-encoding circuit.
    x is a 1-D array of angles in [0, pi]; one qubit per selected feature.
    This circuit is executed with Qiskit's classical Statevector simulator.
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for q in range(n):
        qc.rz(2.0 * x[q], q)
    # Pairwise ZZ-style data interactions; linear chain keeps circuit compact.
    for q in range(n - 1):
        theta = 2.0 * (np.pi - x[q]) * (np.pi - x[q + 1])
        qc.rzz(float(theta), q, q + 1)
    return np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)

def statevectors_for_matrix(X_angles):
    return np.vstack([feature_map_statevector(row) for row in np.asarray(X_angles)])

def fidelity_kernel_from_states(A, B):
    # K_ij = |<phi(x_i)|phi(x_j)>|^2
    overlaps = A.conj() @ B.T
    K = np.abs(overlaps) ** 2
    # Numerical cleanup and symmetry handled by callers where applicable.
    return np.clip(np.real(K), 0.0, 1.0)

def peak_memory_mb():
    try:
        return psutil.Process().memory_info().rss / (1024 ** 2)
    except Exception:
        return float("nan")

def safe_json(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)

def evaluate_predictions(model_name, budget, fold_id, y_true, y_pred, elapsed, mem_mb):
    labels = sorted(pd.Series(y_true).astype(str).unique().tolist())
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    rows = []
    for label in labels:
        rows.append({
            "model": model_name,
            "feature_budget_qubits": budget,
            "fold": fold_id,
            "class_label": label,
            "precision": report.get(label, {}).get("precision", 0.0),
            "recall": report.get(label, {}).get("recall", 0.0),
            "f1_score": report.get(label, {}).get("f1-score", 0.0),
            "support": report.get(label, {}).get("support", 0)
        })
    metrics = {
        "model": model_name,
        "feature_budget_qubits": budget,
        "fold": fold_id,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "elapsed_seconds": elapsed,
        "process_rss_mb_after_fit_predict": mem_mb
    }
    return metrics, rows

def main():
    start_all = time.perf_counter()
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    target_col = TARGET if TARGET in df.columns else None
    if target_col is None:
        candidates = [c for c in df.columns if c.strip().lower().startswith("c4.")]
        if len(candidates) == 1:
            target_col = candidates[0]
        else:
            raise KeyError(f"Could not identify C4 target. Columns: {list(df.columns)}")

    df = df.dropna(subset=[target_col]).copy()
    if MAX_ROWS is not None:
        df = df.iloc[:MAX_ROWS].copy()

    y = df[target_col].astype(str)
    X = df.drop(columns=[target_col]).copy()

    # Never use identifiers or future-intention outcomes as C4 predictors.
    drop_cols = []
    for col in X.columns:
        low = col.strip().lower()
        if low in {
            "source_row_id", "_source_row_id", "response id", "response_id",
            "timestamp", "email", "email address"
        }:
            drop_cols.append(col)
        elif col.strip().upper().startswith(("F1.", "F2.", "F3.", "F4.")):
            drop_cols.append(col)
    X = X.drop(columns=drop_cols, errors="ignore")

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    class_counts = y.value_counts().to_dict()
    print("=" * 78)
    print("PROGRAM 11: QUANTUM KERNEL / CLASSICAL STATEVECTOR SIMULATION")
    print("=" * 78)
    print(f"Rows: {len(df)} | Source predictors: {X.shape[1]}")
    print(f"Numeric predictors: {len(numeric_cols)} | Categorical predictors: {len(categorical_cols)}")
    print("Target counts:", class_counts)
    print(f"Qiskit version: {getattr(qiskit, '__version__', 'unknown')}")
    print(f"CPU: {platform.processor()}")
    print(f"RAM total (GB): {psutil.virtual_memory().total / (1024**3):.2f}")
    print("Execution mode: local CPU statevector simulation; no quantum hardware.")

    cv = RepeatedStratifiedKFold(
        n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE
    )
    splits = list(cv.split(X, y))

    metric_rows = []
    class_rows = []
    confusion_rows = []
    feature_rows = []
    error_rows = []

    for budget in FEATURE_BUDGETS:
        print(f"\n--- Feature budget: {budget} qubits / encoded features ---")
        for fold_idx, (train_idx, test_idx) in enumerate(splits, start=1):
            fold_start = time.perf_counter()
            X_train = X.iloc[train_idx].copy()
            X_test = X.iloc[test_idx].copy()
            y_train = y.iloc[train_idx].copy()
            y_test = y.iloc[test_idx].copy()

            # Fit all preprocessing on training data only.
            pre = build_preprocessor(numeric_cols, categorical_cols)
            Xt_train = pre.fit_transform(X_train)
            Xt_test = pre.transform(X_test)
            feature_names = pre.get_feature_names_out()

            # Correct mixed-type MI: one-hot categorical columns are discrete;
            # scaled numeric/ordinal columns are continuous.
            discrete_mask = np.array(
                [str(name).startswith("cat__") for name in feature_names],
                dtype=bool
            )
            mi = mutual_info_classif(
                Xt_train, y_train,
                discrete_features=discrete_mask,
                random_state=RANDOM_STATE
            )
            order = np.argsort(-mi, kind="stable")
            chosen_idx = order[:min(budget, Xt_train.shape[1])]
            chosen_names = [str(feature_names[i]) for i in chosen_idx]
            for rank, idx in enumerate(chosen_idx, start=1):
                feature_rows.append({
                    "feature_budget_qubits": budget,
                    "fold": fold_idx,
                    "rank": rank,
                    "encoded_feature": str(feature_names[idx]),
                    "mutual_information": float(mi[idx]),
                    "is_discrete": bool(discrete_mask[idx])
                })

            # Scale selected values to valid rotation-angle range using train only.
            angle_scaler = MinMaxScaler(feature_range=(ANGLE_MIN, ANGLE_MAX))
            Z_train = angle_scaler.fit_transform(Xt_train[:, chosen_idx])
            Z_test = angle_scaler.transform(Xt_test[:, chosen_idx])
            # Clip held-out extremes to the encoding interval.
            Z_train = np.clip(Z_train, ANGLE_MIN, ANGLE_MAX)
            Z_test = np.clip(Z_test, ANGLE_MIN, ANGLE_MAX)

            # Build statevectors once per observation, then construct fidelity matrices.
            try:
                state_train = statevectors_for_matrix(Z_train)
                state_test = statevectors_for_matrix(Z_test)
                K_train = fidelity_kernel_from_states(state_train, state_train)
                K_test = fidelity_kernel_from_states(state_test, state_train)
                K_train = (K_train + K_train.T) / 2.0
                np.fill_diagonal(K_train, 1.0)

                # Matched classical comparators use the same fold-wise selected inputs.
                # A classical RBF-SVM and balanced Logistic Regression are included.
                # The preprocessed selected features are used directly here.
                Zc_train = Xt_train[:, chosen_idx]
                Zc_test = Xt_test[:, chosen_idx]

                models = [
                    ("QuantumKernel_SVC_Statevector", "quantum"),
                    ("RBF_SVM_matched_features", "rbf"),
                    ("Balanced_LogisticRegression_matched_features", "logreg"),
                    ("Dummy_MostFrequent", "dummy")
                ]

                for model_name, kind in models:
                    t0 = time.perf_counter()
                    if kind == "quantum":
                        model = SVC(
                            kernel="precomputed", C=SVC_C,
                            class_weight=CLASS_WEIGHT,
                            decision_function_shape="ovr"
                        )
                        model.fit(K_train, y_train)
                        pred = model.predict(K_test)
                    elif kind == "rbf":
                        model = SVC(
                            kernel="rbf", C=SVC_C, gamma="scale",
                            class_weight=CLASS_WEIGHT,
                            decision_function_shape="ovr"
                        )
                        model.fit(Zc_train, y_train)
                        pred = model.predict(Zc_test)
                    elif kind == "logreg":
                        model = LogisticRegression(
                            max_iter=3000, class_weight="balanced",
                            solver="lbfgs"
                        )
                        model.fit(Zc_train, y_train)
                        pred = model.predict(Zc_test)
                    else:
                        model = DummyClassifier(strategy="most_frequent")
                        model.fit(Zc_train, y_train)
                        pred = model.predict(Zc_test)

                    elapsed = time.perf_counter() - t0
                    mem = peak_memory_mb()
                    met, cls = evaluate_predictions(
                        model_name, budget, fold_idx, y_test, pred, elapsed, mem
                    )
                    metric_rows.append(met)
                    class_rows.extend(cls)
                    labels = sorted(y.unique().tolist())
                    cm = confusion_matrix(y_test, pred, labels=labels)
                    for i, true_label in enumerate(labels):
                        for j, pred_label in enumerate(labels):
                            confusion_rows.append({
                                "model": model_name,
                                "feature_budget_qubits": budget,
                                "fold": fold_idx,
                                "true_class": true_label,
                                "predicted_class": pred_label,
                                "count": int(cm[i, j])
                            })
                print(f"Budget {budget}, fold {fold_idx}/{len(splits)} complete.")
            except Exception as exc:
                error_rows.append({
                    "feature_budget_qubits": budget,
                    "fold": fold_idx,
                    "error": repr(exc),
                    "traceback": traceback.format_exc()
                })
                print(f"ERROR: budget={budget}, fold={fold_idx}: {exc}")

    metrics_df = pd.DataFrame(metric_rows)
    classes_df = pd.DataFrame(class_rows)
    conf_df = pd.DataFrame(confusion_rows)
    features_df = pd.DataFrame(feature_rows)
    errors_df = pd.DataFrame(error_rows)

    metrics_df.to_csv(OUTPUT_DIR / "01_fold_level_metrics.csv", index=False, encoding="utf-8-sig")
    classes_df.to_csv(OUTPUT_DIR / "02_classwise_metrics.csv", index=False, encoding="utf-8-sig")
    conf_df.to_csv(OUTPUT_DIR / "03_fold_confusion_matrices.csv", index=False, encoding="utf-8-sig")
    features_df.to_csv(OUTPUT_DIR / "04_foldwise_selected_features.csv", index=False, encoding="utf-8-sig")
    errors_df.to_csv(OUTPUT_DIR / "05_errors_if_any.csv", index=False, encoding="utf-8-sig")

    if not metrics_df.empty:
        summary = (
            metrics_df.groupby(["model", "feature_budget_qubits"])
            .agg(
                accuracy_mean=("accuracy", "mean"),
                accuracy_sd=("accuracy", "std"),
                balanced_accuracy_mean=("balanced_accuracy", "mean"),
                balanced_accuracy_sd=("balanced_accuracy", "std"),
                macro_f1_mean=("macro_f1", "mean"),
                macro_f1_sd=("macro_f1", "std"),
                weighted_f1_mean=("weighted_f1", "mean"),
                elapsed_seconds_mean=("elapsed_seconds", "mean"),
                elapsed_seconds_total=("elapsed_seconds", "sum"),
                max_process_rss_mb=("process_rss_mb_after_fit_predict", "max"),
                successful_folds=("fold", "nunique")
            ).reset_index()
        )
        summary.to_csv(OUTPUT_DIR / "06_model_comparison_summary.csv", index=False, encoding="utf-8-sig")
    else:
        summary = pd.DataFrame()

    run_summary = {
        "program": "11_quantum_kernel_C4_classical_simulation",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": str(INPUT_FILE),
        "output_directory": str(OUTPUT_DIR),
        "n_rows": int(len(df)),
        "n_source_predictors": int(X.shape[1]),
        "numeric_predictors": numeric_cols,
        "categorical_predictors": categorical_cols,
        "excluded_predictor_columns": drop_cols,
        "class_counts": class_counts,
        "cv": {
            "method": "RepeatedStratifiedKFold",
            "n_splits": N_SPLITS,
            "n_repeats": N_REPEATS,
            "folds": len(splits),
            "random_state": RANDOM_STATE
        },
        "feature_budgets_qubits": FEATURE_BUDGETS,
        "quantum_simulation": "Qiskit Statevector; classical CPU simulation",
        "quantum_hardware_used": False,
        "quantum_feature_map": "H layer, single-qubit RZ data encoding, nearest-neighbour RZZ data interactions",
        "quantum_kernel": "Fidelity kernel |<phi(x_i)|phi(x_j)>|^2",
        "matched_classical_models": [
            "RBF_SVM_matched_features",
            "Balanced_LogisticRegression_matched_features",
            "Dummy_MostFrequent"
        ],
        "qiskit_version": getattr(qiskit, "__version__", "unknown"),
        "python_version": sys.version,
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "total_runtime_seconds": time.perf_counter() - start_all,
        "errors": len(error_rows),
        "limitations": [
            "Pilot experiment only: 3 folds x 2 repeats.",
            "The smallest class has only seven unique respondents.",
            "Fold scores overlap in respondents and are not independent observations.",
            "Quantum circuits are simulated on classical CPU hardware; no quantum hardware is used.",
            "A quantum feature map does not establish quantum advantage.",
            "Runtime and memory measurements are hardware- and software-dependent."
        ]
    }
    with open(OUTPUT_DIR / "07_program11_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=2, ensure_ascii=False, default=safe_json)

    with open(OUTPUT_DIR / "08_program11_run_log.txt", "w", encoding="utf-8") as f:
        f.write("PROGRAM 11 RUN LOG\n")
        f.write(json.dumps(run_summary, indent=2, ensure_ascii=False, default=safe_json))
        f.write("\n\nNo quantum hardware was used. Statevector simulation ran on classical CPU.\n")

    print("\nProgram 11 finished.")
    print("Output folder:", OUTPUT_DIR)
    print("Successful metric rows:", len(metrics_df))
    print("Errors:", len(error_rows))
    if not summary.empty:
        print(summary.to_string(index=False))

if __name__ == "__main__":
    main()
