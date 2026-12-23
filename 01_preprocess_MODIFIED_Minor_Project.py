r"""
PROGRAM 1: COMPLETE DATA PREPROCESSING
Movie and OTT Viewing Preference Study – Kolkata

INPUT:
E:\MCA2026 Project\Minor Project\Movie_OTT\OTT Kolkata Survey.csv

OUTPUT:
E:\MCA2026 Project\Minor Project\outputs

This program:
1. Loads the original CSV.
2. Creates a source-row identifier.
3. Generates missing-value and duplicate-candidate reports.
4. Applies consent, age and Kolkata-area eligibility filters.
5. Validates the 17 Likert items.
6. Saves the eligible dataset and separate C4, F2 and F3 datasets.
7. Saves all reports under the specified outputs folder.

No records are removed merely because timestamps repeat or rows are flagged
as possible duplicates. Review those reports manually.
"""

from pathlib import Path
import hashlib
import json
import re
import sys

import numpy as np
import pandas as pd


# ============================================================
# 1. EXACT WINDOWS PATHS
# ============================================================

INPUT_FILE = Path(
    r"E:\MCA2026 Project\Minor Project\Movie_OTT\OTT Kolkata Survey.csv"
)

OUTPUT_ROOT = Path(
    r"E:\MCA2026 Project\Minor Project\outputs"
)

PROCESSED_DIR = OUTPUT_ROOT / "processed"
REPORTS_DIR = OUTPUT_ROOT / "reports"
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURES_DIR = OUTPUT_ROOT / "figures"

for folder in (
    PROCESSED_DIR,
    REPORTS_DIR,
    TABLES_DIR,
    FIGURES_DIR,
):
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. QUESTIONNAIRE COLUMN HEADINGS
#    These match the uploaded Google Forms CSV.
# ============================================================

COL = {
    "timestamp": "Timestamp",

    "consent": (
        "A1. I have read the study information above and voluntarily agree to participate."
    ),

    "age_eligible": (
        "A2. Are you 18 years of age or older?"
    ),

    "area_eligible": (
        "A3. Do you currently live, study, or work in the defined Kolkata study area?"
    ),

    "age_group": "B1. Age group",
    "gender": "B2. Gender",
    "occupation": "B3. Current occupational group",
    "income": "B5. Monthly personal income (if applicable)",
    "area": "B6. Which area best describes where you mainly live, study, or work?",
    "area_relationship": (
        "B7. What is your current relationship to the study area? (select all that apply)"
    ),

    "ott_frequency": (
        "C1. How often do you watch films or movies on an OTT platform?"
    ),

    "cinema_frequency": (
        "C2. How often do you visit a cinema hall to watch a film?"
    ),

    "weekly_hours": (
        "C3. Approximately how many hours per week do you spend watching films or movie-length content (across all platforms)?"
    ),

    "preferred_medium": (
        "C4. Which viewing medium do you generally prefer for films?"
    ),

    "ott_platforms": (
        "C5. Which OTT services have you used in the last 12 months? (select all that apply)"
    ),

    "ott_expenditure": (
        "C7. Approximately how much do you personally spend per month on OTT subscriptions/rentals?"
    ),

    "cinema_expenditure": (
        "C8. Approximately how much do you personally spend on cinema tickets in a typical month?"
    ),

    "genres": (
        "D1. Which genres do you usually prefer? (select all that apply)"
    ),

    "languages": (
        "D2. Which language(s) do you commonly watch films in? (select all that apply)"
    ),

    "ott_intention": (
        "F - Satisfaction and intention [F2. I expect to continue using OTT platforms to watch films over the next six months.]"
    ),

    "cinema_intention": (
        "F - Satisfaction and intention [F3. I expect to visit cinema halls to watch films over the next six months.]"
    ),
}


LIKERT_COLUMNS = [
    "E - Convenience [E1. I prefer OTT because I can watch films at a time convenient to me.]",
    "E - Convenience [E2. Watching films at home is more convenient than travelling to a cinema hall.]",
    "E - Convenience [E3. OTT gives me more flexibility to pause, resume, or rewatch content.]",

    "E - Cost / value [E4. The total cost of a cinema visit affects whether I go to a cinema hall.]",
    "E - Cost / value [E5. OTT subscription prices influence which service I use.]",
    "E - Cost / value [E6. I consider OTT good value for money.]",

    "E - Content and experience [E7. The availability of my preferred genres influences my choice of viewing medium.]",
    "E - Content and experience [E8. The availability of films in my preferred language influences my choice.]",
    "E - Content and experience [E9. Picture and sound quality are important when I choose where to watch a film.]",
    "E - Content and experience [E10. The big-screen experience makes cinema halls attractive to me.]",

    "E - Social influence [E11. Friends or family recommendations influence which films I watch.]",
    "E - Social influence [E12. Online ratings and reviews influence my decision to watch a film.]",
    "E - Social influence [E13. Social media discussions or trailers influence my viewing choices.]",

    "E - Access / perceived control [E14. I have suitable devices available to watch OTT content when I want.]",
    "E - Access / perceived control [E15. My internet connection usually allows me to stream content without major difficulty.]",
    "E - Access / perceived control [E16. My schedule and leisure time affect whether I choose OTT or cinema.]",
    "E - Access / perceived control [E17. I can generally afford the viewing option I prefer.]",
]


# ============================================================
# 3. HELPER FUNCTIONS
# ============================================================

def print_section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def normalize_text(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip()).casefold()


def yes_response(series):
    accepted_yes = {"yes", "yes.", "y"}
    return series.map(normalize_text).isin(accepted_yes)


def save_csv(dataframe, path):
    dataframe.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )
    print(f"SAVED: {path}")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_frequency_table(series):
    counts = (
        series.fillna("[Missing]")
        .astype(str)
        .value_counts(dropna=False)
    )

    result = counts.rename_axis("Response").reset_index(name="Frequency")
    total = result["Frequency"].sum()
    result["Percentage_of_all_eligible_records"] = (
        result["Frequency"] / total * 100
    ).round(2)

    return result


# ============================================================
# 4. CHECK INPUT FILE
# ============================================================

print_section("STEP 1 – CHECKING INPUT FILE")

print("Input file:")
print(INPUT_FILE)

print("Output root:")
print(OUTPUT_ROOT)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "\nThe CSV file was not found.\n"
        f"Expected location:\n{INPUT_FILE}\n\n"
        "Please confirm that the file exists and that its name is exactly:\n"
        "OTT Kolkata Survey.csv"
    )

print("Input CSV found successfully.")


# ============================================================
# 5. LOAD DATASET
# ============================================================

print_section("STEP 2 – LOADING DATASET")

# utf-8-sig handles common Google Forms CSV exports.
try:
    raw_df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig",
        low_memory=False
    )
except UnicodeDecodeError:
    raw_df = pd.read_csv(
        INPUT_FILE,
        encoding="cp1252",
        low_memory=False
    )

raw_df.columns = raw_df.columns.astype(str).str.strip()

print(f"Loaded: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")

if raw_df.empty:
    raise ValueError("The CSV file contains no data rows.")

# Preserve source row number for audit trail.
df = raw_df.copy()
df.insert(
    0,
    "_source_row_id",
    np.arange(1, len(df) + 1)
)


# ============================================================
# 6. VERIFY REQUIRED QUESTIONNAIRE COLUMNS
# ============================================================

print_section("STEP 3 – VERIFYING QUESTIONNAIRE COLUMNS")

required_keys = [
    "consent",
    "age_eligible",
    "area_eligible",
    "age_group",
    "gender",
    "occupation",
    "preferred_medium",
]

missing_required = [
    COL[key]
    for key in required_keys
    if COL[key] not in df.columns
]

if missing_required:
    print("The following expected columns were not found:")
    for name in missing_required:
        print(" -", name)

    raise KeyError(
        "Column-heading mismatch. Check the original CSV headings."
    )

print("All required screening and core analysis columns were found.")

found_likert = [
    column for column in LIKERT_COLUMNS
    if column in df.columns
]

missing_likert = [
    column for column in LIKERT_COLUMNS
    if column not in df.columns
]

print(f"Likert items found: {len(found_likert)} / {len(LIKERT_COLUMNS)}")

if missing_likert:
    print("Likert items not found:")
    for item in missing_likert:
        print(" -", item)


# ============================================================
# 7. MISSING VALUE REPORT
# ============================================================

print_section("STEP 4 – MISSING VALUE ANALYSIS")

missing_report = pd.DataFrame({
    "Column": df.columns,
    "Missing_Count": [
        int(df[column].isna().sum())
        for column in df.columns
    ],
    "Missing_Percentage": [
        round(df[column].isna().mean() * 100, 2)
        for column in df.columns
    ],
    "Unique_Non_Missing_Values": [
        int(df[column].nunique(dropna=True))
        for column in df.columns
    ],
})

save_csv(
    missing_report,
    REPORTS_DIR / "01_missing_value_report.csv"
)


# ============================================================
# 8. EXACT DUPLICATE CANDIDATES
# ============================================================

print_section("STEP 5 – EXACT DUPLICATE CANDIDATE ANALYSIS")

comparison_columns = [
    column for column in df.columns
    if column != "_source_row_id"
]

exact_duplicate_mask = df.duplicated(
    subset=comparison_columns,
    keep=False
)

exact_duplicate_candidates = df.loc[
    exact_duplicate_mask
].copy()

print(
    "Exact duplicate candidate rows:",
    len(exact_duplicate_candidates)
)

save_csv(
    exact_duplicate_candidates,
    REPORTS_DIR / "02_exact_duplicate_candidates.csv"
)


# ============================================================
# 9. REPEATED TIMESTAMP CANDIDATES
# ============================================================

print_section("STEP 6 – REPEATED TIMESTAMP ANALYSIS")

timestamp_column = COL["timestamp"]

if timestamp_column in df.columns:

    valid_timestamp = df[timestamp_column].notna()

    repeated_timestamp_mask = (
        df[timestamp_column].duplicated(keep=False)
        & valid_timestamp
    )

    repeated_timestamp_candidates = df.loc[
        repeated_timestamp_mask
    ].copy()

    print(
        "Rows with repeated timestamps:",
        len(repeated_timestamp_candidates)
    )

    save_csv(
        repeated_timestamp_candidates,
        REPORTS_DIR / "03_repeated_timestamp_candidates.csv"
    )

else:
    repeated_timestamp_candidates = pd.DataFrame()
    print("Timestamp column not found; report not generated.")


# ============================================================
# 10. ELIGIBILITY SCREENING
# ============================================================

print_section("STEP 7 – ELIGIBILITY SCREENING")

eligible = df.copy()

screening_rows = []

screening_rows.append({
    "Screening_Stage": "Original Google Forms submissions",
    "Records_Before": len(eligible),
    "Records_Excluded": 0,
    "Records_After": len(eligible),
    "Rule": "All submitted records"
})


screening_rules = [
    ("consent", "Informed consent", "A1 must be Yes"),
    ("age_eligible", "Age eligibility", "A2 must be Yes"),
    ("area_eligible", "Kolkata study-area eligibility", "A3 must be Yes"),
]

for key, label, rule in screening_rules:

    column = COL[key]

    before_count = len(eligible)

    keep_mask = yes_response(eligible[column])

    eligible = eligible.loc[keep_mask].copy()

    after_count = len(eligible)
    excluded_count = before_count - after_count

    screening_rows.append({
        "Screening_Stage": label,
        "Records_Before": before_count,
        "Records_Excluded": excluded_count,
        "Records_After": after_count,
        "Rule": rule,
    })

    print(
        f"{label}: before={before_count}, "
        f"excluded={excluded_count}, after={after_count}"
    )

screening_table = pd.DataFrame(screening_rows)

save_csv(
    screening_table,
    REPORTS_DIR / "04_screening_flow.csv"
)


# ============================================================
# 11. CATEGORICAL RESPONSE FREQUENCIES
# ============================================================

print_section("STEP 8 – CATEGORICAL FREQUENCY TABLES")

frequency_keys = [
    "age_group",
    "gender",
    "occupation",
    "income",
    "area",
    "area_relationship",
    "ott_frequency",
    "cinema_frequency",
    "preferred_medium",
    "ott_intention",
    "cinema_intention",
]

for key in frequency_keys:

    column = COL.get(key)

    if column and column in eligible.columns:

        table = safe_frequency_table(eligible[column])

        output_file = TABLES_DIR / f"frequency_{key}.csv"

        save_csv(table, output_file)


# ============================================================
# 12. LIKERT SCALE CLEANING AND VALIDATION
# ============================================================

print_section("STEP 9 – LIKERT SCALE VALIDATION")

likert_numeric = pd.DataFrame(index=eligible.index)
likert_validation_rows = []

for column in found_likert:

    # Google Forms values may appear as "5 - Strongly agree".
    # Extract only a leading integer from 1 to 5.
    extracted = (
        eligible[column]
        .astype("string")
        .str.extract(r"^\s*([1-5])", expand=False)
    )

    numeric_values = pd.to_numeric(
        extracted,
        errors="coerce"
    )

    likert_numeric[column] = numeric_values

    original_non_missing = eligible[column].notna()

    invalid_count = int(
        (original_non_missing & numeric_values.isna()).sum()
    )

    likert_validation_rows.append({
        "Likert_Item": column,
        "Valid_Numeric_Responses": int(numeric_values.notna().sum()),
        "Missing_Responses": int(numeric_values.isna().sum()),
        "Unparsed_Non_Missing_Responses": invalid_count,
        "Minimum": (
            float(numeric_values.min())
            if numeric_values.notna().any()
            else np.nan
        ),
        "Maximum": (
            float(numeric_values.max())
            if numeric_values.notna().any()
            else np.nan
        ),
    })

if found_likert:

    validation_df = pd.DataFrame(likert_validation_rows)

    save_csv(
        validation_df,
        REPORTS_DIR / "05_likert_validation.csv"
    )

    # Save the numeric Likert responses separately.
    likert_output = eligible[
        ["_source_row_id"]
    ].join(likert_numeric)

    save_csv(
        likert_output,
        PROCESSED_DIR / "likert_responses_numeric.csv"
    )

else:
    print("No Likert columns were found. Numeric Likert file not created.")


# ============================================================
# 13. SAVE ELIGIBLE CLEANED DATASET
# ============================================================

print_section("STEP 10 – SAVING ELIGIBLE DATASET")

cleaned_file = (
    PROCESSED_DIR / "movie_ott_cleaned_eligible.csv"
)

save_csv(
    eligible,
    cleaned_file
)


# ============================================================
# 14. SAVE TARGET-SPECIFIC DATASETS
# ============================================================

print_section("STEP 11 – CREATING TARGET-SPECIFIC DATASETS")

target_definitions = {
    "C4": "preferred_medium",
    "F2": "ott_intention",
    "F3": "cinema_intention",
}

for target_name, key in target_definitions.items():

    target_column = COL[key]

    target_data = eligible.loc[
        eligible[target_column].notna()
        & eligible[target_column].astype(str).str.strip().ne("")
    ].copy()

    target_file = (
        PROCESSED_DIR / f"analysis_{target_name}.csv"
    )

    save_csv(
        target_data,
        target_file
    )

    print(
        f"{target_name}: {len(target_data)} records "
        f"with a non-missing target response."
    )


# ============================================================
# 15. SAVE A COPY OF THE SOURCE FILE HASH AND RUN SUMMARY
# ============================================================

print_section("STEP 12 – GENERATING PREPROCESSING SUMMARY")

source_hash = sha256_file(INPUT_FILE)

summary = {
    "input_file": str(INPUT_FILE),
    "output_folder": str(OUTPUT_ROOT),
    "sha256": source_hash,
    "raw_rows": int(len(raw_df)),
    "raw_columns": int(len(raw_df.columns)),
    "eligible_rows": int(len(eligible)),
    "eligible_columns_including_source_id": int(len(eligible.columns)),
    "exact_duplicate_candidate_rows": int(len(exact_duplicate_candidates)),
    "repeated_timestamp_candidate_rows": int(
        len(repeated_timestamp_candidates)
    ),
    "likert_items_expected": int(len(LIKERT_COLUMNS)),
    "likert_items_found": int(len(found_likert)),
    "note": (
        "Repeated timestamps and duplicate candidates were reported only. "
        "No records were automatically deleted on those grounds."
    ),
}

summary_file = (
    REPORTS_DIR / "06_preprocessing_run_summary.json"
)

with summary_file.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4, ensure_ascii=False)

print(json.dumps(summary, indent=4, ensure_ascii=False))


# ============================================================
# 16. VERIFY THAT OUTPUT FILES EXIST
# ============================================================

print_section("STEP 13 – FINAL OUTPUT VERIFICATION")

expected_files = [
    PROCESSED_DIR / "movie_ott_cleaned_eligible.csv",
    PROCESSED_DIR / "analysis_C4.csv",
    PROCESSED_DIR / "analysis_F2.csv",
    PROCESSED_DIR / "analysis_F3.csv",
    REPORTS_DIR / "01_missing_value_report.csv",
    REPORTS_DIR / "02_exact_duplicate_candidates.csv",
    REPORTS_DIR / "04_screening_flow.csv",
    REPORTS_DIR / "06_preprocessing_run_summary.json",
]

all_outputs_exist = True

for output_file in expected_files:

    if output_file.exists():
        print(f"[OK] {output_file}")
    else:
        all_outputs_exist = False
        print(f"[MISSING] {output_file}")

print("\nAll files currently present under outputs:")

for path in sorted(OUTPUT_ROOT.rglob("*")):
    if path.is_file():
        print(f" - {path}")

if not all_outputs_exist:
    raise RuntimeError(
        "Preprocessing ended, but one or more expected output files are missing."
    )


# ============================================================
# 17. FINAL STATUS
# ============================================================

print_section("PREPROCESSING COMPLETED SUCCESSFULLY")

print(f"Original records: {len(raw_df)}")
print(f"Eligible records: {len(eligible)}")
print(f"Original columns: {len(raw_df.columns)}")
print(f"Likert items found: {len(found_likert)}")
print(f"Output folder: {OUTPUT_ROOT}")

print(
    "\nReview duplicate and repeated-timestamp reports manually. "
    "No records were deleted for these reasons."
)
