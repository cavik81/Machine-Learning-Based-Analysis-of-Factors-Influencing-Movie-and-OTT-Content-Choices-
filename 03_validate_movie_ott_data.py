# 03_validate_movie_ott_data.py
# Audits questionnaire values without modifying the original cleaned dataset.
# Run: python 03_validate_movie_ott_data.py

from pathlib import Path
import pandas as pd
import re
import json
from datetime import datetime

INPUT = Path(r"E:\MCA2026 Project\Minor Project\outputs\processed\movie_ott_cleaned_eligible.csv")
OUT = Path(r"E:\MCA2026 Project\Minor Project\outputs\validation")
OUT.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(f"Input file not found: {INPUT}")

df = pd.read_csv(INPUT, dtype=str, keep_default_na=False)
original = df.copy()

# Exact questionnaire option sets. These are used for flagging only.
allowed = {
    "B1. Age group": {
        "18-24", "25-34", "35-44", "45-54", "55 or above", "Prefer not to say"
    },
    "B2. Gender": {
        "Man", "Woman", "Non-binary/another identity",
        "Prefer to self-describe", "Prefer not to say"
    },
    "B3. Current occupational group": {
        "Student", "Salaried/employed", "Self-employed/business",
        "Homemaker/unpaid care work", "Unemployed/seeking work",
        "Retired", "Other", "Prefer not to say"
    },
    "B5. Monthly personal income (if applicable)": {
        "No personal income", "Below ₹15,000", "₹15,000-₹29,999",
        "₹30,000-₹49,999", "₹50,000-₹99,999", "₹1,00,000 or above",
        "Prefer not to say"
    },
    "C4. Which viewing medium do you generally prefer for films?": {
        "OTT platform", "Cinema hall", "Both / depends on the film or situation",
        "No clear preference"
    },
    "C1. How often do you watch films or movies on an OTT platform?": {
        "Never", "Less than once a month", "1-3 times a month",
        "About once a week", "Several times a week", "Daily or almost daily"
    },
    "C2. How often do you visit a cinema hall to watch a film?": {
        "Never", "Less than once in 6 months", "Once every 2-6 months",
        "Less than once a month", "About once a month",
        "Several times a month", "Once a week or more"
    },
}

# Normalise only whitespace and case for comparison; preserve original values.
def norm(x):
    return re.sub(r"\s+", " ", str(x)).strip().casefold()

allowed_norm = {col: {norm(v): v for v in vals} for col, vals in allowed.items()}

issues = []
for col, valid in allowed_norm.items():
    if col not in df.columns:
        continue
    for idx, value in df[col].items():
        value = str(value).strip()
        if not value:
            continue
        if norm(value) not in valid:
            issues.append({
                "dataframe_index": idx,
                "source_row_id": df.loc[idx, "_source_row_id"] if "_source_row_id" in df else "",
                "column": col,
                "original_value": value,
                "issue": "Value not in listed questionnaire options",
                "suggested_action": "Review against original response; do not auto-correct"
            })

# Audit all E1-E17 and F1-F4 scale values, checking both numeric score and label.
likert_cols = [c for c in df.columns if c.startswith("E - ") or
               (c.startswith("F - ") and any(f"[F{i}." in c for i in range(1, 5)))]

scale_issues = []
scale_pattern = re.compile(r"^\s*([1-5])\s*[-–—]\s*(.+?)\s*$")
label_to_score = {
    "strongly disagree": 1,
    "disagree": 2,
    "neither agree nor disagree": 3,
    "agree": 4,
    "strongly agree": 5,
}
for col in likert_cols:
    for idx, raw in df[col].items():
        raw = str(raw).strip()
        if not raw:
            continue
        m = scale_pattern.match(raw)
        if not m:
            scale_issues.append({
                "dataframe_index": idx,
                "source_row_id": df.loc[idx, "_source_row_id"] if "_source_row_id" in df else "",
                "column": col, "original_value": raw,
                "issue": "Not in expected '1-Strongly disagree' to '5-Strongly agree' format"
            })
            continue
        score, label = int(m.group(1)), norm(m.group(2))
        if label not in label_to_score or label_to_score[label] != score:
            scale_issues.append({
                "dataframe_index": idx,
                "source_row_id": df.loc[idx, "_source_row_id"] if "_source_row_id" in df else "",
                "column": col, "original_value": raw,
                "issue": "Numeric score and response label do not agree"
            })

# Audit multiple-response fields for suspicious entries copied from unrelated questions.
multi_cols = [
    c for c in df.columns if c.startswith("B7.") or c.startswith("C5.") or
    c.startswith("D1.") or c.startswith("D2.") or c.startswith("D5.")
]
# These are indicators only, not proof of a data-entry error.
suspicious_terms = {
    "Student", "North Kolkata", "South Kolkata", "Central Kolkata",
    "₹0", "₹200-₹499", "1-3 hours", "No personal income",
    "Laptop/desktop", "Friends"
}
multi_issues = []
for col in multi_cols:
    for idx, raw in df[col].items():
        if not str(raw).strip():
            continue
        tokens = [t.strip() for t in str(raw).split(",")]
        hits = [t for t in tokens if t in suspicious_terms]
        if hits:
            multi_issues.append({
                "dataframe_index": idx,
                "source_row_id": df.loc[idx, "_source_row_id"] if "_source_row_id" in df else "",
                "column": col, "original_value": raw,
                "suspicious_tokens": "; ".join(hits),
                "issue": "Review token against the questionnaire options"
            })

pd.DataFrame(issues).to_csv(OUT / "01_invalid_single_response_values.csv", index=False)
pd.DataFrame(scale_issues).to_csv(OUT / "02_likert_score_label_issues.csv", index=False)
pd.DataFrame(multi_issues).to_csv(OUT / "03_multiple_response_review_flags.csv", index=False)

summary = {
    "input_file": str(INPUT),
    "rows": int(len(df)),
    "columns": int(len(df.columns)),
    "single_response_value_flags": len(issues),
    "likert_format_or_label_flags": len(scale_issues),
    "multiple_response_review_flags": len(multi_issues),
    "original_dataset_modified": False,
    "generated_at": datetime.now().isoformat(timespec="seconds"),
    "note": "All flags require review against the questionnaire/raw response. No records or values were automatically changed."
}
(OUT / "04_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
print(f"\nValidation reports saved to: {OUT}")
