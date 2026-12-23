"""
PROGRAM 5: FINAL DATASET READINESS AND FEATURE AUDIT
===================================================

Purpose
-------
Create a transparent readiness audit of the conservative analysis copy produced
by Program 4. This program does NOT train models, impute values, recode
categories, or modify the source dataset.

Input
-----
outputs/program4_validation/05_conservative_analysis_copy.csv

Outputs
-------
outputs/program5_readiness/
  01_column_profile.csv
  02_missingness_by_column.csv
  03_category_profiles.csv
  04_numeric_profiles.csv
  05_candidate_target_profiles.csv
  06_feature_readiness_flags.csv
  07_dataset_readiness_summary.json
  08_program5_run_log.txt

Run
---
python 05_final_dataset_readiness_audit.py

Dependencies
------------
pip install pandas numpy
"""

from pathlib import Path
import json
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(r"E:\MCA2026 Project\Minor Project")
INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "program4_validation"
    / "05_conservative_analysis_copy.csv"
)
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "program5_readiness"

# Candidate target fields. The script matches these by column-name fragments.
# It reports distributions only; it does not decide the final target.
TARGET_FRAGMENTS = {
    "C4_preferred_viewing_medium": ["C4", "preferred viewing medium"],
    "F1": ["F1"],
    "F2": ["F2"],
    "F3": ["F3"],
    "F4": ["F4"],
}

# Columns that are generally identifiers or administrative metadata rather
# than model predictors. Matching is deliberately conservative.
ID_FRAGMENTS = [
    "_source_row_id", "source_row_id", "timestamp", "email address",
    "name", "respondent id", "response id"
]

# Common free-text indicators. These are flagged for manual review only.
TEXT_FRAGMENTS = [
    "other (please specify)", "please specify", "comments", "suggestion",
    "remarks", "feedback", "additional information"
]


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------
def normalise_name(value):
    return re.sub(r"\s+", " ", str(value).strip().lower())


def find_columns_by_fragments(columns, fragments):
    matches = []
    for col in columns:
        name = normalise_name(col)
        if any(normalise_name(fragment) in name for fragment in fragments):
            matches.append(col)
    return matches


def safe_json_value(value):
    if pd.isna(value):
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return str(value)


def write_csv(df, filename):
    path = OUTPUT_DIR / filename
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def detect_likert_columns(columns):
    # Program 4 detected 21 columns beginning with E - or F -.
    return [
        col for col in columns
        if re.match(r"^\s*[EF]\s*-\s*", str(col), flags=re.IGNORECASE)
    ]


def is_probably_numeric(series):
    nonmissing = series.dropna().astype(str).str.strip()
    if len(nonmissing) == 0:
        return False
    converted = pd.to_numeric(nonmissing, errors="coerce")
    return converted.notna().mean() >= 0.80


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    log_lines = []

    def log(message):
        print(message)
        log_lines.append(message)

    log("=" * 72)
    log("PROGRAM 5: FINAL DATASET READINESS AND FEATURE AUDIT")
    log("=" * 72)
    log(f"Started: {datetime.now().isoformat(timespec='seconds')}")
    log(f"Input: {INPUT_FILE}")

    if not INPUT_FILE.exists():
        log("ERROR: Program 4 conservative analysis copy was not found.")
        log("Check the input path in the CONFIGURATION section.")
        (OUTPUT_DIR / "08_program5_run_log.txt").write_text(
            "\n".join(log_lines), encoding="utf-8"
        )
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)
    n_rows, n_cols = df.shape
    log(f"Loaded dataset: {n_rows} rows x {n_cols} columns")

    # 1. Column profile
    profile_rows = []
    missing_rows = []
    numeric_rows = []
    category_rows = []
    readiness_rows = []

    likert_cols = detect_likert_columns(df.columns)
    id_cols = find_columns_by_fragments(df.columns, ID_FRAGMENTS)
    text_cols = find_columns_by_fragments(df.columns, TEXT_FRAGMENTS)

    for col in df.columns:
        s = df[col]
        nonmissing = s.dropna()
        missing_n = int(s.isna().sum())
        missing_pct = round((missing_n / n_rows) * 100, 2) if n_rows else 0.0
        unique_n = int(s.nunique(dropna=True))
        sample_values = " | ".join(
            str(x)[:80] for x in nonmissing.astype(str).drop_duplicates().head(5)
        )

        if col in likert_cols:
            inferred_type = "Likert response (verify scale and completeness)"
        elif col in id_cols:
            inferred_type = "Identifier/metadata (normally exclude from predictors)"
        elif col in text_cols:
            inferred_type = "Potential free-text field (manual review)"
        elif is_probably_numeric(s):
            inferred_type = "Numeric-like"
        else:
            inferred_type = "Categorical/text-like"

        profile_rows.append({
            "column": col,
            "inferred_type": inferred_type,
            "non_missing_n": int(s.notna().sum()),
            "missing_n": missing_n,
            "missing_pct": missing_pct,
            "unique_non_missing": unique_n,
            "sample_values": sample_values
        })
        missing_rows.append({
            "column": col,
            "missing_n": missing_n,
            "non_missing_n": int(s.notna().sum()),
            "missing_pct": missing_pct
        })

        if is_probably_numeric(s):
            nums = pd.to_numeric(s, errors="coerce")
            numeric_rows.append({
                "column": col,
                "valid_numeric_n": int(nums.notna().sum()),
                "missing_or_non_numeric_n": int(nums.isna().sum()),
                "min": safe_json_value(nums.min()),
                "q1": safe_json_value(nums.quantile(0.25)),
                "median": safe_json_value(nums.median()),
                "mean": safe_json_value(nums.mean()),
                "q3": safe_json_value(nums.quantile(0.75)),
                "max": safe_json_value(nums.max()),
                "std": safe_json_value(nums.std())
            })
        else:
            counts = s.astype("string").fillna("<MISSING>").value_counts(dropna=False)
            for category, count in counts.items():
                category_rows.append({
                    "column": col,
                    "category": str(category),
                    "count": int(count),
                    "percentage_of_all_rows": round((int(count) / n_rows) * 100, 2)
                    if n_rows else 0.0
                })

        flags = []
        if missing_pct >= 40:
            flags.append("high_missingness_40pct_or_more")
        elif missing_pct >= 20:
            flags.append("moderate_missingness_20_to_40pct")
        if unique_n <= 1:
            flags.append("constant_or_all_missing")
        if col in id_cols:
            flags.append("identifier_or_metadata_review")
        if col in text_cols:
            flags.append("possible_free_text_review")
        if col in likert_cols:
            flags.append("likert_scale_and_validity_review")
        readiness_rows.append({
            "column": col,
            "missing_pct": missing_pct,
            "unique_non_missing": unique_n,
            "readiness_flags": "; ".join(flags) if flags else "no_automatic_flag"
        })

    profile_df = pd.DataFrame(profile_rows)
    missing_df = pd.DataFrame(missing_rows).sort_values(
        ["missing_pct", "column"], ascending=[False, True]
    )
    numeric_df = pd.DataFrame(numeric_rows)
    category_df = pd.DataFrame(category_rows)
    readiness_df = pd.DataFrame(readiness_rows)

    write_csv(profile_df, "01_column_profile.csv")
    write_csv(missing_df, "02_missingness_by_column.csv")
    write_csv(category_df, "03_category_profiles.csv")
    write_csv(numeric_df, "04_numeric_profiles.csv")
    write_csv(readiness_df, "06_feature_readiness_flags.csv")

    # 2. Candidate outcome profiles
    target_rows = []
    target_matches = {}
    for target_name, fragments in TARGET_FRAGMENTS.items():
        matches = find_columns_by_fragments(df.columns, fragments)
        target_matches[target_name] = matches
        for col in matches:
            counts = df[col].astype("string").fillna("<MISSING>").value_counts()
            for value, count in counts.items():
                target_rows.append({
                    "candidate_target": target_name,
                    "matched_column": col,
                    "value": str(value),
                    "count": int(count),
                    "percentage_of_all_rows": round((int(count) / n_rows) * 100, 2)
                    if n_rows else 0.0
                })

    target_df = pd.DataFrame(target_rows)
    write_csv(target_df, "05_candidate_target_profiles.csv")

    # 3. Summary metrics
    total_cells = int(n_rows * n_cols)
    missing_cells = int(df.isna().sum().sum())
    summary = {
        "program": "05_final_dataset_readiness_audit",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_file": str(INPUT_FILE),
        "rows": int(n_rows),
        "columns": int(n_cols),
        "total_cells": total_cells,
        "missing_cells_in_conservative_copy": missing_cells,
        "missing_cell_percentage": round(
            (missing_cells / total_cells) * 100, 2
        ) if total_cells else 0.0,
        "likert_columns_detected": int(len(likert_cols)),
        "likert_column_names": [str(x) for x in likert_cols],
        "identifier_or_metadata_columns_detected": [str(x) for x in id_cols],
        "potential_free_text_columns_detected": [str(x) for x in text_cols],
        "candidate_target_matches": {
            k: [str(x) for x in v] for k, v in target_matches.items()
        },
        "columns_with_20pct_or_more_missing": int(
            (profile_df["missing_pct"] >= 20).sum()
        ),
        "columns_constant_or_all_missing": int(
            (profile_df["unique_non_missing"] <= 1).sum()
        ),
        "automatic_corrections": 0,
        "imputation_performed": False,
        "model_training_performed": False,
        "interpretation_note": (
            "This is a descriptive readiness audit only. It does not certify "
            "that a variable is valid, does not select a final target, and "
            "does not establish that the dataset is suitable for a particular "
            "model. Review the questionnaire and source responses before "
            "finalising variable definitions."
        )
    }

    summary_path = OUTPUT_DIR / "07_dataset_readiness_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    log("-" * 72)
    log(f"Rows / columns: {n_rows} / {n_cols}")
    log(f"Likert columns detected: {len(likert_cols)}")
    log(f"Missing cells in conservative copy: {missing_cells} ({summary['missing_cell_percentage']}%)")
    log(f"Columns with >=20% missing: {summary['columns_with_20pct_or_more_missing']}")
    log(f"Constant/all-missing columns: {summary['columns_constant_or_all_missing']}")
    log(f"Candidate target matches: {target_matches}")
    log("Automatic corrections: 0")
    log("Imputation performed: NO")
    log("Model training performed: NO")
    log(f"Outputs saved in: {OUTPUT_DIR}")
    log("=" * 72)
    (OUTPUT_DIR / "08_program5_run_log.txt").write_text(
        "\n".join(log_lines), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
