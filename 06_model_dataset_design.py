# -*- coding: utf-8 -*-
"""
PROGRAM 6: Conservative Modelling Dataset Design and Feature Audit
Project: Movie and OTT Preferences in Kolkata

Purpose
-------
1. Build auditable candidate modelling datasets for C4 and F1-F4.
2. Keep source data unchanged; do not impute, encode, scale, or train models.
3. Exclude the known suspicious source row 178 from all candidate datasets.
4. Exclude identifiers, timestamps, optional free text, unused export columns,
   and variables held for further audit.
5. Preserve raw categorical values and validated ordinal Likert values.

Input
-----
E:\\MCA2026 Project\\Minor Project\\outputs\\program4_validation\\05_conservative_analysis_copy.csv

Output
------
E:\\MCA2026 Project\\Minor Project\\outputs\\program6_model_dataset_design

Run with the project's Python environment:
python 06_model_dataset_design.py
"""

from pathlib import Path
from datetime import datetime
import json
import re
import sys
import traceback

import pandas as pd


# ---------------------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "program4_validation"
    / "05_conservative_analysis_copy.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "program6_model_dataset_design"

# This source row was identified in the earlier validation audit as
# substantially misaligned. Keep this exclusion explicit and auditable.
SUSPECT_SOURCE_ROW_IDS = {178}

# C4 valid target labels, copied from the candidate target profile.
C4_VALID_LABELS = {
    "Both / depends on the film or situation",
    "OTT platform",
    "Cinema hall",
    "No clear preference",
}

# Confirmed questionnaire agreement scale.
LIKERT_LABEL_TO_SCORE = {
    "Strongly disagree": 1,
    "Disagree": 2,
    "Neither agree nor disagree": 3,
    "Agree": 4,
    "Strongly agree": 5,
}

# Fields deliberately held out of the first candidate feature set.
# D5 is a multi-select field with a suspicious response; G1 has an invalid
# response. G1a/G2 and all "a" follow-up fields are optional free text.
HELD_OUT_EXACT_PREFIXES = ("D5.", "G1.", "G1a.", "G2")
FREE_TEXT_PREFIXES = ("B3a.", "C5a.", "D1a.", "D2a.", "D5a.", "G1a.", "G2")
UNUSED_EXPORT_PREFIXES = ("Column 1", "Column 2", "Column 3", "Column 4",
                          "Column 5", "Column 6")

# Core demographic and viewing-behaviour candidate predictors.
# Exact column names are discovered by their question-number prefix.
CORE_PREFIXES = (
    "B1.", "B2.", "B3.", "B4.", "B5.", "B6.", "B7.",
    "C1.", "C2.", "C3.", "C5.", "C6.", "C7.", "C8.",
    "C9.", "C10.", "C11.",
)

# E1-E17 explanatory Likert items are included as candidate predictors.
E_PREFIX = "E - "
F_PREFIX = "F - "


# ---------------------------------------------------------------------
# 2. HELPERS
# ---------------------------------------------------------------------
def log(message, log_file):
    print(message)
    with open(log_file, "a", encoding="utf-8") as handle:
        handle.write(str(message) + "\n")


def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def find_column_by_prefix(columns, prefix):
    matches = [c for c in columns if str(c).strip().startswith(prefix)]
    return matches[0] if matches else None


def find_likert_columns(columns, section_prefix):
    return [
        c for c in columns
        if str(c).strip().startswith(section_prefix)
    ]


def parse_valid_likert(value):
    """
    Return an ordinal score only if the text contains a score 1-5 and
    the accompanying label exactly matches the confirmed questionnaire scale.
    Missing or unverified values remain missing.
    """
    if pd.isna(value):
        return pd.NA

    text_value = str(value).strip()
    match = re.match(r"^\s*([1-5])\s*[-–:]\s*(.*?)\s*$", text_value)
    if not match:
        return pd.NA

    score = int(match.group(1))
    label = match.group(2).strip()
    expected = next(
        (name for name, number in LIKERT_LABEL_TO_SCORE.items()
         if number == score),
        None
    )
    if expected is not None and label.casefold() == expected.casefold():
        return score
    return pd.NA


def source_row_series(df):
    if "_source_row_id" in df.columns:
        return pd.to_numeric(df["_source_row_id"], errors="coerce")
    return pd.Series(range(1, len(df) + 1), index=df.index)


def write_csv(df, path):
    df.to_csv(path, index=False, encoding="utf-8-sig")


def target_distribution(df, target_name, target_col, target_type):
    # Convert to object/string before inserting a text missing-value label.
    # Nullable pandas Int64 columns reject filling with a non-numeric string.
    values = df[target_col].astype("string").fillna("[MISSING]")
    counts = values.value_counts(dropna=False)
    total = len(df)
    rows = []
    for value, count in counts.items():
        rows.append({
            "target": target_name,
            "target_type": target_type,
            "value": value,
            "count": int(count),
            "percentage_of_dataset": round(100 * count / total, 2) if total else 0,
        })
    return rows


# ---------------------------------------------------------------------
# 3. MAIN
# ---------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_file = OUTPUT_DIR / "08_program6_run_log.txt"
    with open(log_file, "w", encoding="utf-8") as handle:
        handle.write("PROGRAM 6 RUN LOG\n")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input file not found:\n{INPUT_FILE}\n\n"
            "Run Program 4 successfully before running Program 6."
        )

    # Read as strings to preserve original categories and prevent coercion.
    df = pd.read_csv(INPUT_FILE, dtype=str, keep_default_na=True,
                     encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    original_rows, original_cols = df.shape
    row_ids = source_row_series(df)

    log(f"Input file: {INPUT_FILE}", log_file)
    log(f"Input dimensions: {original_rows} rows x {original_cols} columns", log_file)

    # Locate required target columns.
    c4_col = find_column_by_prefix(df.columns, "C4.")
    f_cols = {
        f"F{i}": find_likert_columns(df.columns, F_PREFIX)
        for i in range(1, 5)
    }
    f_target_cols = {}
    for f_name, candidates in f_cols.items():
        expected = f"[{f_name}."
        exact = [c for c in candidates if expected in c]
        if exact:
            f_target_cols[f_name] = exact[0]

    if c4_col is None:
        raise ValueError("Could not locate the C4 preferred viewing medium column.")
    missing_f = [f for f in ("F1", "F2", "F3", "F4") if f not in f_target_cols]
    if missing_f:
        raise ValueError(
            "Could not locate target column(s): " + ", ".join(missing_f)
        )

    e_cols = find_likert_columns(df.columns, E_PREFIX)
    if len(e_cols) != 17:
        log(
            f"WARNING: Expected 17 E-section Likert columns; detected {len(e_cols)}.",
            log_file
        )

    # Known suspect row flag.
    suspect_mask = row_ids.isin(SUSPECT_SOURCE_ROW_IDS)
    suspect_count = int(suspect_mask.sum())
    log(f"Known suspect source row(s) found: {suspect_count}", log_file)

    # Identify candidate predictors using explicit prefixes.
    core_cols = [
        c for c in df.columns
        if any(str(c).startswith(prefix) for prefix in CORE_PREFIXES)
    ]
    candidate_predictors = core_cols + e_cols

    # Remove duplicates while retaining order.
    candidate_predictors = list(dict.fromkeys(candidate_predictors))

    # Explicitly remove any target, ID, timestamp, free-text, unused and held-out fields.
    exclusion_reasons = {}
    for col in df.columns:
        s = str(col)
        if s == "_source_row_id":
            exclusion_reasons[col] = "Identifier; traceability only"
        elif s.lower() == "timestamp":
            exclusion_reasons[col] = "Submission timestamp; metadata only"
        elif s.startswith(F_PREFIX):
            exclusion_reasons[col] = "Outcome variable; excluded from predictor set"
        elif any(s.startswith(p) for p in FREE_TEXT_PREFIXES):
            exclusion_reasons[col] = "Optional free-text field; qualitative review only"
        elif any(s.startswith(p) for p in UNUSED_EXPORT_PREFIXES):
            exclusion_reasons[col] = "Unused/empty export column; exclude after audit"
        elif s.startswith("D5."):
            exclusion_reasons[col] = "Multi-select field held out pending response audit"
        elif s.startswith("G1."):
            exclusion_reasons[col] = "Contains an invalid category; held out pending audit"
        elif s.startswith("G1a.") or s.startswith("G2"):
            exclusion_reasons[col] = "Optional text/comment field; qualitative review only"
        elif s == c4_col:
            exclusion_reasons[col] = "C4 target; not a predictor for C4 experiment"

    # Prepare numeric ordinal versions of E and F variables without overwriting raw columns.
    numeric_likert = pd.DataFrame(index=df.index)
    for col in e_cols + list(f_target_cols.values()):
        numeric_likert[col + "__ordinal"] = df[col].apply(parse_valid_likert).astype("Int64")

    # Keep candidate predictors as raw strings, but use validated numeric E items.
    # Categorical fields are retained as raw strings for Program 7's fold-wise encoding.
    model_predictors = []
    predictor_data = pd.DataFrame(index=df.index)

    for col in core_cols:
        # C4 target must not enter its own predictor set (not in core prefixes anyway).
        predictor_data[col] = df[col]
        model_predictors.append(col)

    for col in e_cols:
        ordinal_col = col + "__ordinal"
        predictor_data[ordinal_col] = numeric_likert[ordinal_col]
        model_predictors.append(ordinal_col)

    # Build inventory with inclusion decisions.
    inventory_rows = []
    for col in df.columns:
        if col in model_predictors:
            reason = (
                "Candidate demographic/behaviour predictor; raw category retained"
                if col in core_cols
                else "Candidate E1-E17 explanatory item; only validated score-label pairs coded"
            )
            decision = "INCLUDE_AS_CANDIDATE"
        elif col in f_target_cols.values():
            reason = "Separate ordinal outcome; never included as a predictor in this program"
            decision = "TARGET_ONLY"
        elif col == c4_col:
            reason = "Primary multiclass target"
            decision = "TARGET_ONLY"
        else:
            reason = exclusion_reasons.get(
                col, "Not selected for the initial conservative feature set"
            )
            decision = "EXCLUDE_OR_HOLD"
        inventory_rows.append({
            "column": col,
            "decision": decision,
            "reason": reason,
        })

    write_csv(pd.DataFrame(inventory_rows), OUTPUT_DIR / "01_feature_inventory.csv")

    # C4 primary dataset: exclude suspect row and any target label outside the
    # four valid categories. This removes the known invalid "No personal income".
    c4_text = df[c4_col].map(clean_text)
    c4_valid_mask = c4_text.isin(C4_VALID_LABELS)
    c4_keep_mask = (~suspect_mask) & c4_valid_mask

    c4_dataset = predictor_data.loc[c4_keep_mask].copy()
    c4_dataset.insert(0, "source_row_id", row_ids.loc[c4_keep_mask].astype("Int64"))
    c4_dataset["target_C4"] = c4_text.loc[c4_keep_mask]
    write_csv(c4_dataset, OUTPUT_DIR / "02_C4_primary_candidate_dataset.csv")

    # Target audit: all rows, with suspect/invalid/missing status visible.
    c4_audit = pd.DataFrame({
        "source_row_id": row_ids,
        "raw_C4_target": df[c4_col],
        "is_known_suspect_row": suspect_mask,
        "is_valid_C4_category": c4_valid_mask,
    })
    c4_audit["C4_disposition"] = "eligible_candidate"
    c4_audit.loc[~c4_valid_mask, "C4_disposition"] = "invalid_or_missing_target"
    c4_audit.loc[suspect_mask, "C4_disposition"] = "exclude_known_suspect_row"
    write_csv(c4_audit, OUTPUT_DIR / "03_C4_target_row_audit.csv")

    # F1-F4 separate ordinal datasets. Each F target is coded only when its
    # score-label pair matches the confirmed 1-5 scale. Other F outcomes are
    # never included as predictors. C4 and E1-E17 remain candidate predictors.
    f_dataset_summaries = {}
    all_target_dist = []
    for f_name, target_col in f_target_cols.items():
        target_numeric_col = target_col + "__ordinal"
        valid_target = numeric_likert[target_numeric_col].notna()
        keep_mask = (~suspect_mask) & valid_target

        # Predictors for F outcomes: core variables + validated E1-E17 + C4.
        f_predictors = predictor_data.copy()
        f_predictors[c4_col] = df[c4_col]

        # Remove any row-level invalid C4 response from the predictor by making
        # it missing, rather than dropping the respondent for an F target.
        f_predictors.loc[~c4_text.isin(C4_VALID_LABELS), c4_col] = pd.NA

        f_dataset = f_predictors.loc[keep_mask].copy()
        f_dataset.insert(0, "source_row_id", row_ids.loc[keep_mask].astype("Int64"))
        f_dataset[f"target_{f_name}_ordinal"] = (
            numeric_likert.loc[keep_mask, target_numeric_col].astype("Int64")
        )
        f_dataset[f"target_{f_name}_raw"] = df.loc[keep_mask, target_col]
        write_csv(f_dataset, OUTPUT_DIR / f"0{4 + int(f_name[1])}_{f_name}_ordinal_candidate_dataset.csv")

        # Target audit including invalid/unverified/missing and suspect status.
        f_audit = pd.DataFrame({
            "source_row_id": row_ids,
            "raw_target": df[target_col],
            "validated_ordinal_score": numeric_likert[target_numeric_col],
            "is_known_suspect_row": suspect_mask,
        })
        f_audit["disposition"] = "eligible_candidate"
        f_audit.loc[f_audit["validated_ordinal_score"].isna(), "disposition"] = (
            "missing_or_unverified_target"
        )
        f_audit.loc[suspect_mask, "disposition"] = "exclude_known_suspect_row"
        write_csv(f_audit, OUTPUT_DIR / f"{f_name}_target_row_audit.csv")

        f_dataset_summaries[f_name] = {
            "target_column": target_col,
            "valid_non_suspect_rows": int(keep_mask.sum()),
            "missing_or_unverified_or_suspect_rows": int(original_rows - keep_mask.sum()),
            "target_scale": "1=Strongly disagree; 2=Disagree; 3=Neither agree nor disagree; 4=Agree; 5=Strongly agree",
        }
        all_target_dist.extend(
            target_distribution(
                pd.DataFrame({"target": numeric_likert[target_numeric_col].loc[~suspect_mask]}),
                f_name,
                "target",
                "ordinal_1_to_5"
            )
        )

    # Target distribution summary for C4 and F1-F4.
    all_target_dist.extend(
        target_distribution(
            pd.DataFrame({"target": c4_text.loc[~suspect_mask]}),
            "C4",
            "target",
            "nominal_multiclass"
        )
    )
    write_csv(
        pd.DataFrame(all_target_dist),
        OUTPUT_DIR / "09_target_distributions.csv"
    )

    # Categorical predictor category frequencies. Do not normalize categories.
    frequency_rows = []
    for col in core_cols:
        series = df.loc[~suspect_mask, col].fillna("[MISSING]").astype(str).str.strip()
        counts = series.value_counts(dropna=False)
        for value, count in counts.items():
            frequency_rows.append({
                "column": col,
                "raw_category": value,
                "count": int(count),
                "percentage_of_non_suspect_rows": round(
                    100 * count / max(1, len(series)), 2
                ),
            })
    write_csv(
        pd.DataFrame(frequency_rows),
        OUTPUT_DIR / "10_candidate_predictor_category_frequencies.csv"
    )

    # E-item validation summary.
    e_validation_rows = []
    for col in e_cols:
        ordinal_col = col + "__ordinal"
        e_validation_rows.append({
            "column": col,
            "non_missing_raw": int(df[col].notna().sum()),
            "validated_score_count": int(numeric_likert[ordinal_col].notna().sum()),
            "missing_or_unverified_count": int(numeric_likert[ordinal_col].isna().sum()),
        })
    write_csv(
        pd.DataFrame(e_validation_rows),
        OUTPUT_DIR / "11_E1_E17_validated_score_summary.csv"
    )

    # Explicit anomaly register for issues already identified in previous audits.
    anomaly_rows = [
        {
            "issue": "Known source row 178",
            "detail": "Previously flagged as substantially misaligned; excluded from all candidate datasets.",
            "action": "Excluded; original values preserved in source input.",
        },
        {
            "issue": "C4 invalid category",
            "detail": "The earlier target profile contained 'No personal income' as one C4 response.",
            "action": "Excluded from C4 target dataset; retained in row audit.",
        },
        {
            "issue": "D5 multi-select response",
            "detail": "A D5 response resembles a D1 genre selection; D5 also has formatting anomalies.",
            "action": "Held out of initial model features; no automatic parsing/correction.",
        },
        {
            "issue": "G1 invalid response",
            "detail": "The earlier category profile contained '2 - Disagree' in G1.",
            "action": "G1 held out of initial model features.",
        },
        {
            "issue": "Likert score-label mismatches",
            "detail": "Program 4 blanked unverified Likert cells in its conservative copy.",
            "action": "Only exact validated score-label pairs are coded; no imputation.",
        },
    ]
    write_csv(pd.DataFrame(anomaly_rows), OUTPUT_DIR / "12_known_anomaly_register.csv")

    summary = {
        "program": "06_model_dataset_design",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": str(INPUT_FILE),
        "output_directory": str(OUTPUT_DIR),
        "input_rows": int(original_rows),
        "input_columns": int(original_cols),
        "known_suspect_source_row_ids": sorted(SUSPECT_SOURCE_ROW_IDS),
        "known_suspect_rows_found": suspect_count,
        "primary_C4_target_column": c4_col,
        "C4_valid_classes": sorted(C4_VALID_LABELS),
        "C4_candidate_rows": int(len(c4_dataset)),
        "C4_candidate_predictor_count": int(len(model_predictors)),
        "C4_invalid_or_missing_target_rows": int((~c4_valid_mask).sum()),
        "E_likert_columns_detected": int(len(e_cols)),
        "F_target_datasets": f_dataset_summaries,
        "processing_performed": {
            "automatic_category_correction": False,
            "imputation": False,
            "scaling": False,
            "encoding_of_categorical_predictors": False,
            "model_training": False,
        },
        "important_notes": [
            "The original Program 4 conservative analysis copy was not modified.",
            "Program 6 creates candidate datasets only; it does not certify construct validity.",
            "Categorical predictors remain raw strings for leakage-safe encoding in Program 7.",
            "E1-E17 and F1-F4 scores are retained only when score and label match the confirmed five-point scale.",
            "The known suspect source row 178 is excluded from all candidate datasets.",
            "D5 and G1 are held out pending manual review; free-text fields are not model predictors.",
            "No imputation, scaling, SMOTE, feature selection, or model training was performed.",
            "Review class frequencies and missingness before choosing cross-validation and models.",
        ],
    }
    with open(OUTPUT_DIR / "13_program6_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)

    log("PROGRAM 6 COMPLETED", log_file)
    log(f"C4 candidate rows: {len(c4_dataset)}", log_file)
    log(f"C4 candidate predictors: {len(model_predictors)}", log_file)
    log(f"E Likert columns detected: {len(e_cols)}", log_file)
    for name, info in f_dataset_summaries.items():
        log(f"{name} ordinal candidate rows: {info['valid_non_suspect_rows']}", log_file)
    log("No corrections, imputation, encoding, scaling, or model training performed.", log_file)
    log(f"Outputs saved in: {OUTPUT_DIR}", log_file)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nPROGRAM 6 FAILED")
        print(str(exc))
        traceback.print_exc()
        sys.exit(1)
