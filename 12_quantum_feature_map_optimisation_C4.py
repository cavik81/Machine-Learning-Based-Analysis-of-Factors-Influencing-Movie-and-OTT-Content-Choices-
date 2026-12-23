# -*- coding: utf-8 -*-
r"""
PROGRAM 12: Quantum feature-map optimisation and comparative kernel analysis (C4)
Project: Movie and OTT content choices in Kolkata

Runs entirely on the user's local classical CPU using Qiskit Statevector.
No quantum hardware or cloud quantum backend is used.

Compared maps (one qubit per selected feature):
  1. product_rz       : Hadamard + RZ encoding, no entangling gates
  2. zz_linear        : nearest-neighbour RZZ chain
  3. zz_ring          : nearest-neighbour RZZ chain plus closing edge
  4. zz_all_pairs     : RZZ interaction for every qubit pair

For each map and feature budget (4, 6), the program compares the quantum fidelity
kernel SVC with an RBF-SVM and balanced Logistic Regression on exactly the same
fold-wise selected features. Selection, imputation and scaling are fitted on each
training fold only. Validation uses repeated stratified 3-fold CV (3 repeats = 9
folds), as a more stable follow-up pilot to Program 11's 6 folds.

Install (PowerShell; use the project's virtual environment):
  & "E:\MCA2026 Project\Minor Project\Movie_OTT\.venv\Scripts\python.exe" -m pip install "qiskit>=1.0,<3.0" numpy pandas scipy scikit-learn psutil

Run:
  & "E:\MCA2026 Project\Minor Project\Movie_OTT\.venv\Scripts\python.exe" "E:\MCA2026 Project\Minor Project\Movie_OTT\12_quantum_feature_map_optimisation_C4.py"

Outputs are written to outputs/program12_quantum_feature_map_optimisation_C4/.
"""
from pathlib import Path
from datetime import datetime
import json, time, platform, sys, traceback, warnings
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report

try:
    import qiskit
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
except Exception as exc:
    raise ImportError("Qiskit is required in this virtual environment. Install with: python -m pip install 'qiskit>=1.0,<3.0'") from exc

warnings.filterwarnings('ignore', category=FutureWarning)
PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = PROJECT_ROOT / 'outputs' / 'program6_model_dataset_design' / '02_C4_primary_candidate_dataset.csv'
OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'program12_quantum_feature_map_optimisation_C4'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TARGET = 'target_C4'
SEED = 42
N_SPLITS, N_REPEATS = 3, 3
FEATURE_BUDGETS = [4, 6]
MAPS = ['product_rz', 'zz_linear', 'zz_ring', 'zz_all_pairs']
SVC_C = 1.0


def onehot():
    try: return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    except TypeError: return OneHotEncoder(handle_unknown='ignore', sparse=False)


def preprocessor(num_cols, cat_cols):
    n = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    c = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', onehot())])
    return ColumnTransformer([('num', n, num_cols), ('cat', c, cat_cols)], remainder='drop', verbose_feature_names_out=True)


def circuit_state(x, map_name):
    x = np.asarray(x, dtype=float)
    n = len(x)
    qc = QuantumCircuit(n)
    for q in range(n): qc.h(q)
    for q in range(n): qc.rz(float(2.0*x[q]), q)
    pairs = []
    if map_name == 'zz_linear': pairs = [(q, q+1) for q in range(n-1)]
    elif map_name == 'zz_ring':
        pairs = [(q, q+1) for q in range(n-1)]
        if n > 2: pairs.append((n-1, 0))
    elif map_name == 'zz_all_pairs': pairs = [(i, j) for i in range(n) for j in range(i+1, n)]
    elif map_name != 'product_rz': raise ValueError(f'Unknown map: {map_name}')
    for a, b in pairs:
        theta = 2.0 * (np.pi-x[a]) * (np.pi-x[b])
        qc.rzz(float(theta), a, b)
    return np.asarray(Statevector.from_instruction(qc).data, dtype=np.complex128)


def kernel(A, B):
    ov = A.conj() @ B.T
    return np.clip(np.real(np.abs(ov)**2), 0.0, 1.0)


def main():
    t0 = time.perf_counter()
    if not INPUT_FILE.exists(): raise FileNotFoundError(f'Input file not found: {INPUT_FILE}')
    df = pd.read_csv(INPUT_FILE, encoding='utf-8-sig')
    target = TARGET if TARGET in df.columns else None
    if target is None:
        matches = [c for c in df.columns if c.strip().lower().startswith('c4.')]
        if len(matches) != 1: raise KeyError(f'Cannot uniquely identify C4 target. Columns: {list(df.columns)}')
        target = matches[0]
    df = df.dropna(subset=[target]).copy()
    y = df[target].astype(str)
    X = df.drop(columns=[target]).copy()
    drop = []
    for c in X.columns:
        low = c.strip().lower()
        if low in {'source_row_id','_source_row_id','response id','response_id','timestamp','email','email address'} or c.strip().upper().startswith(('F1.','F2.','F3.','F4.')): drop.append(c)
    X = X.drop(columns=drop, errors='ignore')
    nums = X.select_dtypes(include=[np.number]).columns.tolist()
    cats = [c for c in X.columns if c not in nums]
    counts = y.value_counts().to_dict()
    if y.value_counts().min() < N_SPLITS: raise ValueError('Smallest class has fewer observations than N_SPLITS.')
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(cv.split(X, y))
    metric_rows, class_rows, feature_rows, error_rows = [], [], [], []
    print('='*76); print('PROGRAM 12: QUANTUM FEATURE-MAP OPTIMISATION'); print('='*76)
    print(f'Rows={len(df)} | predictors={X.shape[1]} | classes={counts} | folds={len(splits)}')
    print(f'Qiskit={qiskit.__version__} | CPU={platform.processor()} | no quantum hardware')

    for budget in FEATURE_BUDGETS:
        for fold, (itr, ite) in enumerate(splits, 1):
            fold_start = time.perf_counter()
            try:
                Xt, Xv = X.iloc[itr].copy(), X.iloc[ite].copy()
                yt, yv = y.iloc[itr], y.iloc[ite]
                prep = preprocessor(nums, cats)
                A = prep.fit_transform(Xt)
                B = prep.transform(Xv)
                names = prep.get_feature_names_out()
                discrete = np.array([str(n).startswith('cat__') for n in names], dtype=bool)
                mi = mutual_info_classif(A, yt, discrete_features=discrete, random_state=SEED)
                order = np.argsort(mi)[::-1][:budget]
                A_sel, B_sel = A[:, order], B[:, order]
                # Convert selected columns to bounded circuit angles using train-fitted scaling.
                angle_scaler = MinMaxScaler(feature_range=(0.0, np.pi))
                A_ang = angle_scaler.fit_transform(A_sel)
                B_ang = np.clip(angle_scaler.transform(B_sel), 0.0, np.pi)
                for rank, idx in enumerate(order, 1):
                    feature_rows.append({'feature_budget_qubits':budget,'fold':fold,'rank':rank,'encoded_feature':str(names[idx]),'mutual_information':float(mi[idx]),'is_discrete':bool(discrete[idx])})
                # Classical comparators share the same selected, scaled feature matrix.
                for model_name, model in [
                    ('RBF_SVM_matched_features', SVC(C=SVC_C, kernel='rbf', class_weight='balanced')),
                    ('Balanced_LogisticRegression_matched_features', LogisticRegression(max_iter=3000, class_weight='balanced', solver='lbfgs'))
                ]:
                    tm = time.perf_counter(); model.fit(A_sel, yt); pred = model.predict(B_sel); elapsed = time.perf_counter()-tm
                    metric_rows.append({'feature_map':'classical_baseline','model':model_name,'feature_budget_qubits':budget,'fold':fold,'accuracy':accuracy_score(yv,pred),'balanced_accuracy':balanced_accuracy_score(yv,pred),'macro_f1':f1_score(yv,pred,average='macro',zero_division=0),'weighted_f1':f1_score(yv,pred,average='weighted',zero_division=0),'elapsed_seconds':elapsed,'process_rss_mb':psutil.Process().memory_info().rss/1048576})
                    rep = classification_report(yv,pred,output_dict=True,zero_division=0)
                    for label in sorted(y.unique()):
                        z=rep.get(label,{})
                        class_rows.append({'feature_map':'classical_baseline','model':model_name,'feature_budget_qubits':budget,'fold':fold,'class_label':label,'precision':z.get('precision',0),'recall':z.get('recall',0),'f1_score':z.get('f1-score',0),'support':z.get('support',0)})
                for fmap in MAPS:
                    tm = time.perf_counter()
                    st_train = np.vstack([circuit_state(row,fmap) for row in A_ang])
                    st_test = np.vstack([circuit_state(row,fmap) for row in B_ang])
                    K_train = kernel(st_train,st_train); K_test = kernel(st_test,st_train)
                    # Symmetrise and stabilise tiny floating-point deviations.
                    K_train = (K_train + K_train.T)/2.0
                    np.fill_diagonal(K_train,1.0)
                    clf = SVC(C=SVC_C, kernel='precomputed', class_weight='balanced')
                    clf.fit(K_train,yt); pred=clf.predict(K_test)
                    elapsed=time.perf_counter()-tm
                    model_name=f'QuantumKernelSVC_{fmap}'
                    metric_rows.append({'feature_map':fmap,'model':model_name,'feature_budget_qubits':budget,'fold':fold,'accuracy':accuracy_score(yv,pred),'balanced_accuracy':balanced_accuracy_score(yv,pred),'macro_f1':f1_score(yv,pred,average='macro',zero_division=0),'weighted_f1':f1_score(yv,pred,average='weighted',zero_division=0),'elapsed_seconds':elapsed,'process_rss_mb':psutil.Process().memory_info().rss/1048576})
                    rep=classification_report(yv,pred,output_dict=True,zero_division=0)
                    for label in sorted(y.unique()):
                        z=rep.get(label,{})
                        class_rows.append({'feature_map':fmap,'model':model_name,'feature_budget_qubits':budget,'fold':fold,'class_label':label,'precision':z.get('precision',0),'recall':z.get('recall',0),'f1_score':z.get('f1-score',0),'support':z.get('support',0)})
                print(f'Budget {budget}, fold {fold}/{len(splits)} complete ({time.perf_counter()-fold_start:.1f}s)')
            except Exception as exc:
                error_rows.append({'feature_budget_qubits':budget,'fold':fold,'error':repr(exc),'traceback':traceback.format_exc()})
                print(f'ERROR budget={budget} fold={fold}: {exc}')

    metrics=pd.DataFrame(metric_rows); classes=pd.DataFrame(class_rows); features=pd.DataFrame(feature_rows); errors=pd.DataFrame(error_rows,columns=['feature_budget_qubits','fold','error','traceback'])
    metrics.to_csv(OUTPUT_DIR/'01_fold_level_metrics.csv',index=False,encoding='utf-8-sig')
    classes.to_csv(OUTPUT_DIR/'02_classwise_metrics.csv',index=False,encoding='utf-8-sig')
    features.to_csv(OUTPUT_DIR/'03_foldwise_selected_features.csv',index=False,encoding='utf-8-sig')
    errors.to_csv(OUTPUT_DIR/'04_errors_if_any.csv',index=False,encoding='utf-8-sig')
    if not metrics.empty:
        summary=metrics.groupby(['feature_map','model','feature_budget_qubits']).agg(
            accuracy_mean=('accuracy','mean'),accuracy_sd=('accuracy','std'),
            balanced_accuracy_mean=('balanced_accuracy','mean'),balanced_accuracy_sd=('balanced_accuracy','std'),
            macro_f1_mean=('macro_f1','mean'),macro_f1_sd=('macro_f1','std'),
            weighted_f1_mean=('weighted_f1','mean'),elapsed_seconds_mean=('elapsed_seconds','mean'),
            elapsed_seconds_total=('elapsed_seconds','sum'),max_process_rss_mb=('process_rss_mb','max'),successful_folds=('fold','nunique')).reset_index()
        summary.to_csv(OUTPUT_DIR/'05_model_comparison_summary.csv',index=False,encoding='utf-8-sig')
    else: summary=pd.DataFrame()
    run_summary={
        'program':'12_quantum_feature_map_optimisation_C4','generated_at':datetime.now().isoformat(timespec='seconds'),
        'input_file':str(INPUT_FILE),'output_directory':str(OUTPUT_DIR),'n_rows':len(df),'n_source_predictors':X.shape[1],
        'class_counts':counts,'cv':{'method':'RepeatedStratifiedKFold','n_splits':N_SPLITS,'n_repeats':N_REPEATS,'folds':len(splits),'random_state':SEED},
        'feature_budgets_qubits':FEATURE_BUDGETS,'feature_maps':MAPS,'matched_classical_models':['RBF_SVM_matched_features','Balanced_LogisticRegression_matched_features'],
        'quantum_simulation':'Qiskit Statevector; local classical CPU simulation','quantum_hardware_used':False,'qiskit_version':getattr(qiskit,'__version__','unknown'),
        'runtime_seconds':time.perf_counter()-t0,'successful_metric_rows':len(metrics),'errors':len(errors),
        'caution':'Pilot internal validation only; folds overlap in respondents; smallest class has seven unique respondents; no quantum advantage claim.'}
    with open(OUTPUT_DIR/'06_program12_summary.json','w',encoding='utf-8') as f: json.dump(run_summary,f,indent=2,default=str)
    with open(OUTPUT_DIR/'07_program12_run_log.txt','w',encoding='utf-8') as f:
        f.write('PROGRAM 12 RUN LOG\n'+json.dumps(run_summary,indent=2,default=str)+'\n')
        if not summary.empty: f.write('\nMODEL COMPARISON SUMMARY\n'+summary.to_string(index=False)+'\n')
    print('\nCompleted. Outputs:',OUTPUT_DIR)
    print('Successful metric rows:',len(metrics),'Errors:',len(errors))
    if not summary.empty: print(summary.sort_values(['feature_budget_qubits','macro_f1_mean'],ascending=[True,False]).to_string(index=False))

if __name__=='__main__': main()
