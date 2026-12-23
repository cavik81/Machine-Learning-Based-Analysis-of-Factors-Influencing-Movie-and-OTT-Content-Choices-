# -*- coding: utf-8 -*-
"""
PROGRAM 4: Conservative Data Validation and Audit
Project: Movie and OTT Content Choices in Kolkata

Purpose
-------
1. Preserve the input dataset unchanged.
2. Validate E1-E17 and F1-F4 against the confirmed 5-point scale:
   1 Strongly disagree
   2 Disagree
   3 Neither agree nor disagree
   4 Agree
   5 Strongly agree
3. Identify score/label mismatches and non-Likert text in Likert columns.
4. Flag the known suspicious fields in source_row_id 178.
5. Create a separate conservative analysis copy in which only unverified
   Likert cells and the two known suspicious multiple-response cells in
   source row 178 are blanked. All original values remain in the raw copy
   and in the audit log.
6. Do NOT infer or replace any value.

Run:
    pip install pandas

Then run this script using Python or PyCharm.
"""

from pathlib import Path
import re
import json
from datetime import datetime

import pandas as pd


# ---------------------------------------------------------------------
# 1. FILE LOCATIONS
# ---------------------------------------------------------------------
INPUT_FILE = Path(
    r"E:\MCA2026 Project\Minor Project\outputs\processed"
    r"\movie_ott_cleaned_eligible.csv"
)

OUTPUT_DIR = Path(
    r"E:\MCA2026 Project\Minor Project\outputs\program4_validation"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Confirmed questionnaire scale
SCALE = {
    1: "Strongly disagree",
    2: "Disagree",
    3: "Neither agree nor disagree",
    4: "Agree",
    5: "Strongly agree",
}

# Exact question-column prefixes used in the supplied validation report.
LIKERT_PREFIXES = ("E - ", "F - ")

# Known suspicious non-Likert fields in source row 178.
# These are flagged and blanked only in the separate analysis copy.
KNOWN_ROW_178_FIELDS = {
    "C5. Which OTT services have you used in the last 12 months? "
    "(select all that apply)": "North Kolkata",
    "D2. Which language(s) do you commonly watch films in? "
    "(select all that apply)": "â‚¹200-â‚¹499",
}


# ---------------------------------------------------------------------
# 2. HELPERS
# ---------------------------------------------------------------------
def clean_text(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def normalise_label(label):
    """Normalise only whitespace/case for comparison, not the data itself."""
    return re.sub(r"\s+", " ", clean_text(label)).casefold()


def parse_likert_value(value):
    """
    Return (score, label, status).
    Does not change or repair the original value.
    """
    text_value = clean_text(value)
    if not text_value:
        return None, None, "missing"

    # Accept formats such as '3 - Disagree' or '3–Disagree'.
    match = re.match(r"^\s*(\d+)\s*[-–—:]\s*(.*?)\s*$", text_value)
    if not match:
        return None, None, "not_in_score_label_format"

    score = int(match.group(1))
    label = match.group(2)

    if score not in SCALE:
        return score, label, "score_outside_1_to_5"

    expected = normalise_label(SCALE[score])
    observed = normalise_label(label)

    if observed != expected:
        return score, label, "score_label_mismatch"

    return score, label, "valid"


def is_likert_column(column_name):
    name = str(column_name).strip()
    return name.startswith(LIKERT_PREFIXES)


def find_column_by_question_fragment(df, fragment):
    """Find a column containing the supplied question text fragment."""
    fragment_norm = re.sub(r"\s+", " ", fragment).casefold()
    for col in df.columns:
        col_norm = re.sub(r"\s+", " ", str(col)).casefold()
        if fragment_norm in col_norm:
            return col
    return None


# ---------------------------------------------------------------------
# 3. LOAD INPUT AND CREATE AN UNCHANGED COPY
# ---------------------------------------------------------------------
if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Input file not found:\n{INPUT_FILE}\n"
        "Please check the path at the top of the script."
    )

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", dtype=object)
original = df.copy(deep=True)

# Identify source row ID column.
source_id_col = None
for candidate in ("_source_row_id", "source_row_id", "Source Row ID"):
    if candidate in df.columns:
        source_id_col = candidate
        break

if source_id_col is None:
    raise ValueError(
        "Could not find the source-row identifier column. "
        "Expected '_source_row_id' or 'source_row_id'."
    )

likert_cols = [c for c in df.columns if is_likert_column(c)]

# The expected questionnaire has 17 E items and 4 F items.
if not likert_cols:
    raise ValueError(
        "No Likert columns beginning with 'E - ' or 'F - ' were found. "
        "Check the actual CSV column headers."
    )


# ---------------------------------------------------------------------
# 4. VALIDATE LIKERT CELLS
# ---------------------------------------------------------------------
likert_flags = []
cells_to_blank = []

for idx, row in df.iterrows():
    source_id = clean_text(row[source_id_col])

    for col in likert_cols:
        value = row[col]
        score, label, status = parse_likert_value(value)

        if status in ("missing", "valid"):
            continue

        likert_flags.append({
            "dataframe_index": idx,
            "source_row_id": source_id,
            "column": col,
            "original_value": value,
            "parsed_score": score,
            "parsed_label": label,
            "validation_status": status,
            "action": "Manual verification required; no automatic correction",
        })

        # Conservative modelling copy: unverified Likert cell is excluded.
        cells_to_blank.append((idx, col))


likert_flags_df = pd.DataFrame(likert_flags)


# ---------------------------------------------------------------------
# 5. FLAG KNOWN ROW 178 NON-LIKERT ANOMALIES
# ---------------------------------------------------------------------
row178_flags = []
row178_cells_to_blank = []

for fragment, expected_suspicious_value in KNOWN_ROW_178_FIELDS.items():
    col = find_column_by_question_fragment(df, fragment)

    if col is None:
        row178_flags.append({
            "source_row_id": "178",
            "column_search": fragment,
            "observed_column": "",
            "original_value": "",
            "status": "Column not found; inspect actual header",
        })
        continue

    matching_rows = df.index[
        df[source_id_col].astype(str).str.strip() == "178"
    ].tolist()

    if not matching_rows:
        row178_flags.append({
            "source_row_id": "178",
            "column_search": fragment,
            "observed_column": col,
            "original_value": "",
            "status": "Source row 178 not found",
        })
        continue

    for idx in matching_rows:
        value = df.at[idx, col]
        if clean_text(value):
            row178_flags.append({
                "dataframe_index": idx,
                "source_row_id": "178",
                "column": col,
                "original_value": value,
                "expected_suspicious_value_from_review": expected_suspicious_value,
                "status": "Suspicious response; verify original Google Forms record",
                "action": "No automatic correction",
            })
            row178_cells_to_blank.append((idx, col))

row178_flags_df = pd.DataFrame(row178_flags)


# ---------------------------------------------------------------------
# 6. CREATE CONSERVATIVE ANALYSIS COPY
# ---------------------------------------------------------------------
analysis_df = df.copy(deep=True)

# Blank only cells explicitly flagged by the checks above.
# The original file is never overwritten.
for idx, col in set(cells_to_blank + row178_cells_to_blank):
    analysis_df.at[idx, col] = pd.NA

# Keep a cell-level audit of all values blanked in the analysis copy.
blanked_audit = []

for idx, col in set(cells_to_blank + row178_cells_to_blank):
    blanked_audit.append({
        "dataframe_index": idx,
        "source_row_id": clean_text(df.at[idx, source_id_col]),
        "column": col,
        "original_value": df.at[idx, col],
        "analysis_copy_value": "",
        "reason": (
            "Unverified Likert response"
            if col in likert_cols
            else "Known suspicious source-row-178 response"
        ),
        "note": "Original value preserved in source CSV; no value was inferred.",
    })

blanked_audit_df = pd.DataFrame(blanked_audit)


# ---------------------------------------------------------------------
# 7. SAVE OUTPUTS
# ---------------------------------------------------------------------
# Original snapshot (same values, separate file for traceability).
original.to_csv(
    OUTPUT_DIR / "01_input_snapshot_unchanged.csv",
    index=False,
    encoding="utf-8-sig"
)

likert_flags_df.to_csv(
    OUTPUT_DIR / "02_likert_validation_flags.csv",
    index=False,
    encoding="utf-8-sig"
)

row178_flags_df.to_csv(
    OUTPUT_DIR / "03_source_row_178_review_flags.csv",
    index=False,
    encoding="utf-8-sig"
)

blanked_audit_df.to_csv(
    OUTPUT_DIR / "04_analysis_copy_exclusion_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

analysis_df.to_csv(
    OUTPUT_DIR / "05_conservative_analysis_copy.csv",
    index=False,
    encoding="utf-8-sig"
)


# ---------------------------------------------------------------------
# 8. SUMMARY REPORT
# ---------------------------------------------------------------------
status_counts = (
    likert_flags_df["validation_status"].value_counts().to_dict()
    if not likert_flags_df.empty else {}
)

summary = {
    "program": "Program 4 - Conservative Data Validation and Audit",
    "input_file": str(INPUT_FILE),
    "output_directory": str(OUTPUT_DIR),
    "rows": int(df.shape[0]),
    "columns": int(df.shape[1]),
    "likert_columns_detected": int(len(likert_cols)),
    "likert_cells_flagged": int(len(likert_flags_df)),
    "likert_flag_status_counts": status_counts,
    "source_row_178_review_flags": int(len(row178_flags_df)),
    "cells_blank_in_analysis_copy": int(len(set(cells_to_blank + row178_cells_to_blank))),
    "original_input_modified": False,
    "automatic_value_corrections": 0,
    "confirmed_scale": SCALE,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "important_note": (
        "The conservative analysis copy blanks unverified cells only. "
        "It does not repair or infer responses. The input CSV remains unchanged. "
        "Review all audit files before using the analysis copy."
    ),
}

with open(
    OUTPUT_DIR / "06_program4_validation_summary.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, indent=4, ensure_ascii=False)


# ---------------------------------------------------------------------
# 9. CONSOLE SUMMARY
# ---------------------------------------------------------------------
print("\n" + "=" * 72)
print("PROGRAM 4 COMPLETED")
print("=" * 72)
print(f"Input rows/columns       : {df.shape[0]} / {df.shape[1]}")
print(f"Likert columns detected  : {len(likert_cols)}")
print(f"Likert cells flagged     : {len(likert_flags_df)}")
print(f"Source row 178 flags     : {len(row178_flags_df)}")
print(f"Cells blanked in copy    : {len(set(cells_to_blank + row178_cells_to_blank))}")
print("Original input modified : NO")
print("Automatic corrections   : 0")
print(f"\nOutputs saved in:\n{OUTPUT_DIR}")
print("\nIMPORTANT: Review the audit CSV files before modelling.")
print("=" * 72)
