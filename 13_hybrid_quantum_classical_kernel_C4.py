# -*- coding: utf-8 -*-
r"""
PROGRAM 13: Hybrid quantum-classical kernel fusion for C4 classification
Project: Movie and OTT content choices in Kolkata

Purpose
-------
Program 12 identified six-feature ZZ feature maps (especially all-pairs and ring)
whose macro-F1 was close to the matched RBF-SVM. Program 13 tests whether a convex
combination of the quantum fidelity kernel and a classical RBF kernel can provide
more balanced classification than either kernel alone.

This is a hybrid quantum-classical KERNEL method, not a variational quantum neural
network. Qiskit Statevector runs locally on the classical CPU. No quantum hardware,
cloud backend, or GPU quantum execution is used.

For each repeated stratified fold:
  * preprocessing and mutual-information feature selection are fitted on training data;
  * six encoded features are selected (six simulated qubits);
  * a quantum fidelity kernel is calculated for ZZ ring and ZZ all-pairs maps;
  * an RBF kernel is calculated from the same selected features;
  * K_hybrid = alpha*K_quantum + (1-alpha)*K_RBF is evaluated for alpha 0,.25,.5,.75,1.
  * SVC with a precomputed kernel and balanced class weights is evaluated.

Alpha=0 and alpha=1 are the pure classical and pure quantum endpoints. All alpha
values are reported; do not select the best alpha and report it as an unbiased final
estimate. A later nested-validation experiment would be required to tune alpha
without optimistic selection bias.

Install (PowerShell):
  & "E:\MCA2026 Project\Minor Project\Movie_OTT\.venv\Scripts\python.exe" -m pip install "qiskit>=1.0,<3.0" numpy pandas scipy scikit-learn psutil

Run:
  & "E:\MCA2026 Project\Minor Project\Movie_OTT\.venv\Scripts\python.exe" "E:\MCA2026 Project\Minor Project\Movie_OTT\13_hybrid_quantum_classical_kernel_C4.py"

Input:
  outputs/program6_model_dataset_design/02_C4_primary_candidate_dataset.csv
Output:
  outputs/program13_hybrid_quantum_classical_kernel_C4/
"""
from pathlib import Path
from datetime import datetime
import json, time, platform, traceback, warnings
import numpy as np
import pandas as pd
import psutil
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, MinMaxScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.svm import SVC

try:
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
except Exception as exc:
    raise ImportError("Qiskit is required. Install with: python -m pip install 'qiskit>=1.0,<3.0'") from exc

warnings.filterwarnings('ignore', category=FutureWarning)
PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = PROJECT_ROOT / 'outputs' / 'program6_model_dataset_design' / '02_C4_primary_candidate_dataset.csv'
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'program13_hybrid_quantum_classical_kernel_C4'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET = 'target_C4'
SEED = 42
N_SPLITS, N_REPEATS = 3, 3
FEATURE_BUDGET = 6
MAPS = ['zz_ring', 'zz_all_pairs']
ALPHAS = [0.0, 0.25, 0.50, 0.75, 1.0]
SVC_C = 1.0


def make_onehot():
    try:
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown='ignore', sparse=False)


def make_preprocessor(num_cols, cat_cols):
    num_pipe = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    cat_pipe = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', make_onehot())])
    return ColumnTransformer([('num', num_pipe, num_cols), ('cat', cat_pipe, cat_cols)],
                             remainder='drop', verbose_feature_names_out=True)


def state_for(x, map_name):
    x = np.asarray(x, dtype=float)
    n = len(x)
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for q in range(n):
        qc.rz(float(2.0 * x[q]), q)
    if map_name == 'zz_ring':
        pairs = [(q, q + 1) for q in range(n - 1)] + ([(n - 1, 0)] if n > 2 else [])
    elif map_name == 'zz_all_pairs':
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        raise ValueError(f'Unsupported map: {map_name}')
    for a, b in pairs:
        theta = 2.0 * (np.pi - x[a]) * (np.pi - x[b])
        qc.rzz(float(theta), a, b)
    return np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)


def fidelity_kernel(states_a, states_b):
    overlap = states_a.conj() @ states_b.T
    return np.clip(np.real(np.abs(overlap) ** 2), 0.0, 1.0)


def record_metrics(rows, class_rows, name, fmap, alpha, fold, y_true, pred, elapsed, budget):
    rows.append({'model': name, 'quantum_map': fmap, 'alpha_quantum': alpha,
                 'feature_budget_qubits': budget, 'fold': fold,
                 'accuracy': accuracy_score(y_true, pred),
                 'balanced_accuracy': balanced_accuracy_score(y_true, pred),
                 'macro_f1': f1_score(y_true, pred, average='macro', zero_division=0),
                 'weighted_f1': f1_score(y_true, pred, average='weighted', zero_division=0),
                 'elapsed_seconds': elapsed,
                 'process_rss_mb': psutil.Process().memory_info().rss / 1048576})
    rep = classification_report(y_true, pred, output_dict=True, zero_division=0)
    for label in sorted(pd.Series(y_true).astype(str).unique()):
        z = rep.get(label, {})
        class_rows.append({'model': name, 'quantum_map': fmap, 'alpha_quantum': alpha,
                           'feature_budget_qubits': budget, 'fold': fold, 'class_label': label,
                           'precision': z.get('precision', 0), 'recall': z.get('recall', 0),
                           'f1_score': z.get('f1-score', 0), 'support': z.get('support', 0)})


def main():
    t0 = time.perf_counter()
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f'Input file not found: {INPUT_FILE}')
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
    target = TARGET if TARGET in df.columns else None
    if target is None:
        matches = [c for c in df.columns if c.strip().lower().startswith('c4.')]
        if len(matches) != 1:
            raise KeyError(f'Cannot uniquely identify C4 target. Columns: {list(df.columns)}')
        target = matches[0]
    df = df.dropna(subset=[target]).copy()
    y = df[target].astype(str)
    X = df.drop(columns=[target]).copy()
    drop_cols = []
    for c in X.columns:
        low = c.strip().lower()
        if low in {'source_row_id', '_source_row_id', 'response id', 'response_id', 'timestamp', 'email', 'email address'} or c.strip().upper().startswith(('F1.', 'F2.', 'F3.', 'F4.')):
            drop_cols.append(c)
    X = X.drop(columns=drop_cols, errors='ignore')
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    class_counts = y.value_counts().to_dict()
    if y.value_counts().min() < N_SPLITS:
        raise ValueError('Smallest class has fewer observations than the number of CV folds.')
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(cv.split(X, y))
    metric_rows, class_rows, feature_rows, error_rows = [], [], [], []
    print('=' * 76)
    print('PROGRAM 13: HYBRID QUANTUM-CLASSICAL KERNEL FUSION')
    print('=' * 76)
    print(f'Rows={len(df)} | source predictors={X.shape[1]} | classes={class_counts} | folds={len(splits)}')
    print(f'Qiskit={qiskit.__version__} | CPU simulation only | maps={MAPS} | alphas={ALPHAS}')

    for fold, (train_idx, test_idx) in enumerate(splits, 1):
        try:
            fold_start = time.perf_counter()
            X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            prep = make_preprocessor(num_cols, cat_cols)
            A = prep.fit_transform(X_train)
            B = prep.transform(X_test)
            names = prep.get_feature_names_out()
            discrete = np.array([str(n).startswith('cat__') for n in names], dtype=bool)
            mi = mutual_info_classif(A, y_train, discrete_features=discrete, random_state=SEED)
            selected = np.argsort(mi)[::-1][:FEATURE_BUDGET]
            A_sel, B_sel = A[:, selected], B[:, selected]
            angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
            A_angle = angle_scaler.fit_transform(A_sel)
            B_angle = np.clip(angle_scaler.transform(B_sel), 0.0, np.pi)
            for rank, idx in enumerate(selected, 1):
                feature_rows.append({'fold': fold, 'rank': rank, 'encoded_feature': str(names[idx]),
                                     'mutual_information': float(mi[idx]), 'is_discrete': bool(discrete[idx])})

            K_rbf_train = rbf_kernel(A_sel, A_sel, gamma=None)
            K_rbf_test = rbf_kernel(B_sel, A_sel, gamma=None)
            for fmap in MAPS:
                states_train = np.vstack([state_for(row, fmap) for row in A_angle])
                states_test = np.vstack([state_for(row, fmap) for row in B_angle])
                K_q_train = fidelity_kernel(states_train, states_train)
                K_q_test = fidelity_kernel(states_test, states_train)
                K_q_train = (K_q_train + K_q_train.T) / 2.0
                np.fill_diagonal(K_q_train, 1.0)
                for alpha in ALPHAS:
                    K_train = alpha * K_q_train + (1.0 - alpha) * K_rbf_train
                    K_test = alpha * K_q_test + (1.0 - alpha) * K_rbf_test
                    model = SVC(C=SVC_C, kernel='precomputed', class_weight='balanced')
                    tm = time.perf_counter()
                    model.fit(K_train, y_train)
                    pred = model.predict(K_test)
                    elapsed = time.perf_counter() - tm
                    if alpha == 0.0:
                        model_name = 'Pure_RBF_classical_kernel'
                    elif alpha == 1.0:
                        model_name = f'Pure_quantum_{fmap}'
                    else:
                        model_name = f'Hybrid_{fmap}_alpha_{alpha:.2f}'
                    record_metrics(metric_rows, class_rows, model_name, fmap, alpha, fold,
                                   y_test, pred, elapsed, FEATURE_BUDGET)
            print(f'Fold {fold}/{len(splits)} complete ({time.perf_counter() - fold_start:.1f}s)')
        except Exception as exc:
            error_rows.append({'fold': fold, 'error': repr(exc), 'traceback': traceback.format_exc()})
            print(f'ERROR fold={fold}: {exc}')

    metrics = pd.DataFrame(metric_rows)
    classes = pd.DataFrame(class_rows)
    features = pd.DataFrame(feature_rows)
    errors = pd.DataFrame(error_rows, columns=['fold', 'error', 'traceback'])
    metrics.to_csv(OUTPUT_DIR / '01_fold_level_metrics.csv', index=False, encoding='utf-8-sig')
    classes.to_csv(OUTPUT_DIR / '02_classwise_metrics.csv', index=False, encoding='utf-8-sig')
    features.to_csv(OUTPUT_DIR / '03_foldwise_selected_features.csv', index=False, encoding='utf-8-sig')
    errors.to_csv(OUTPUT_DIR / '04_errors_if_any.csv', index=False, encoding='utf-8-sig')
    if not metrics.empty:
        summary = metrics.groupby(['model', 'quantum_map', 'alpha_quantum', 'feature_budget_qubits']).agg(
            accuracy_mean=('accuracy', 'mean'), accuracy_sd=('accuracy', 'std'),
            balanced_accuracy_mean=('balanced_accuracy', 'mean'), balanced_accuracy_sd=('balanced_accuracy', 'std'),
            macro_f1_mean=('macro_f1', 'mean'), macro_f1_sd=('macro_f1', 'std'),
            weighted_f1_mean=('weighted_f1', 'mean'), elapsed_seconds_mean=('elapsed_seconds', 'mean'),
            elapsed_seconds_total=('elapsed_seconds', 'sum'), max_process_rss_mb=('process_rss_mb', 'max'),
            successful_folds=('fold', 'nunique')).reset_index()
        summary.to_csv(OUTPUT_DIR / '05_hybrid_kernel_comparison_summary.csv', index=False, encoding='utf-8-sig')
    else:
        summary = pd.DataFrame()
    run_summary = {
        'program': '13_hybrid_quantum_classical_kernel_C4',
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'input_file': str(INPUT_FILE), 'output_directory': str(OUTPUT_DIR),
        'n_rows': len(df), 'n_source_predictors': X.shape[1], 'class_counts': class_counts,
        'cv': {'method': 'RepeatedStratifiedKFold', 'n_splits': N_SPLITS, 'n_repeats': N_REPEATS,
               'folds': len(splits), 'random_state': SEED},
        'feature_budget_qubits': FEATURE_BUDGET, 'quantum_maps': MAPS, 'alpha_grid': ALPHAS,
        'kernel_definition': 'alpha * quantum_fidelity_kernel + (1-alpha) * classical_RBF_kernel',
        'quantum_simulation': 'Qiskit Statevector; local classical CPU simulation',
        'quantum_hardware_used': False, 'qiskit_version': getattr(qiskit, '__version__', 'unknown'),
        'runtime_seconds': time.perf_counter() - t0, 'successful_metric_rows': len(metrics),
        'errors': len(errors),
        'caution': 'Exploratory internal validation; overlapping folds; smallest class has seven unique respondents. Alpha grid is descriptive, not an unbiased tuned result. No quantum advantage claim.'}
    with open(OUTPUT_DIR / '06_program13_summary.json', 'w', encoding='utf-8') as f:
        json.dump(run_summary, f, indent=2, default=str)
    with open(OUTPUT_DIR / '07_program13_run_log.txt', 'w', encoding='utf-8') as f:
        f.write('PROGRAM 13 RUN LOG\n' + json.dumps(run_summary, indent=2, default=str) + '\n')
        if not summary.empty:
            f.write('\nHYBRID KERNEL COMPARISON SUMMARY\n' + summary.to_string(index=False) + '\n')
    print('\nCompleted. Output folder:', OUTPUT_DIR)
    print('Metric rows:', len(metrics), '| errors:', len(errors))
    if not summary.empty:
        print(summary.sort_values('macro_f1_mean', ascending=False).to_string(index=False))

if __name__ == '__main__':
    main()
