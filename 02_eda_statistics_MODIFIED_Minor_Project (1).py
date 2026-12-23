r"""
PROGRAM 2: EXPLORATORY DATA ANALYSIS AND STATISTICAL ANALYSIS
Movie and OTT Viewing Preference Study – Kolkata

Reads:
E:\MCA2026 Project\Minor Project\outputs\processed\movie_ott_cleaned_eligible.csv

Writes all outputs to:
E:\MCA2026 Project\Minor Project\outputs

IMPORTANT:
- This program does not modify the original or cleaned dataset.
- Multi-select response percentages use the eligible respondent count as denominator.
- Likert responses are parsed conservatively; unparseable/out-of-range values
  are reported as invalid/missing rather than silently corrected.
- Expenditure questions are categorical bands in this questionnaire. This
  program analyses them as categories and does not invent numerical midpoints.
- Chi-square expected-cell diagnostics are saved; sparse tables need cautious
  interpretation and may require an exact/Monte Carlo method.
"""

from pathlib import Path
import json
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import chi2_contingency, kruskal, spearmanr


# ============================================================
# 1. EXACT WINDOWS PATHS
# ============================================================

OUTPUT_ROOT = Path(
    r"E:\MCA2026 Project\Minor Project\outputs"
)

INPUT_FILE = (
    OUTPUT_ROOT
    / "processed"
    / "movie_ott_cleaned_eligible.csv"
)

PROCESSED_DIR = OUTPUT_ROOT / "processed"
TABLES_DIR = OUTPUT_ROOT / "tables"
FIGURES_DIR = OUTPUT_ROOT / "figures"
REPORTS_DIR = OUTPUT_ROOT / "reports"

for folder in (PROCESSED_DIR, TABLES_DIR, FIGURES_DIR, REPORTS_DIR):
    folder.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. EXACT QUESTIONNAIRE HEADINGS
# ============================================================

COL = {
    "age_group": "B1. Age group",
    "gender": "B2. Gender",
    "occupation": "B3. Current occupational group",
    "education": "B4. Highest educational qualification completed",
    "income": "B5. Monthly personal income (if applicable)",
    "area": "B6. Which area best describes where you mainly live, study, or work?",
    "area_relationship": "B7. What is your current relationship to the study area? (select all that apply)",

    "ott_frequency": "C1. How often do you watch films or movies on an OTT platform?",
    "cinema_frequency": "C2. How often do you visit a cinema hall to watch a film?",
    "weekly_hours": "C3. Approximately how many hours per week do you spend watching films or movie-length content (across all platforms)?",
    "preferred_medium": "C4. Which viewing medium do you generally prefer for films?",
    "ott_platforms": "C5. Which OTT services have you used in the last 12 months? (select all that apply)",
    "access_mode": "C6. How do you usually access OTT content?",
    "ott_expenditure": "C7. Approximately how much do you personally spend per month on OTT subscriptions/rentals?",
    "cinema_expenditure": "C8. Approximately how much do you personally spend on cinema tickets in a typical month?",
    "device": "C9. What device do you most often use to watch OTT content?",
    "internet_reliability": "C10. How reliable is your internet connection for streaming video?",
    "viewing_company": "C11. With whom do you most often watch films?",

    "genres": "D1. Which genres do you usually prefer? (select all that apply)",
    "languages": "D2. Which language(s) do you commonly watch films in? (select all that apply)",
    "release_type": "D3. Which type of release most interests you?",
    "release_importance": "D4. How important is watching a film soon after its release to you?",
    "decision_factors": "D5. What most often influences your decision to watch a particular film? (select all that apply)",

    "F1": "F - Satisfaction and intention [F1. Overall, I am satisfied with the options available to me for watching films.]",
    "F2": "F - Satisfaction and intention [F2. I expect to continue using OTT platforms to watch films over the next six months.]",
    "F3": "F - Satisfaction and intention [F3. I expect to visit cinema halls to watch films over the next six months.]",
    "F4": "F - Satisfaction and intention [F4. I would recommend my preferred way of watching films to others.]",
}

LIKERT_ITEMS = {
    "Convenience": [
        "E - Convenience [E1. I prefer OTT because I can watch films at a time convenient to me.]",
        "E - Convenience [E2. Watching films at home is more convenient than travelling to a cinema hall.]",
        "E - Convenience [E3. OTT gives me more flexibility to pause, resume, or rewatch content.]",
    ],
    "Cost_Value": [
        "E - Cost / value [E4. The total cost of a cinema visit affects whether I go to a cinema hall.]",
        "E - Cost / value [E5. OTT subscription prices influence which service I use.]",
        "E - Cost / value [E6. I consider OTT good value for money.]",
    ],
    "Content_Experience": [
        "E - Content and experience [E7. The availability of my preferred genres influences my choice of viewing medium.]",
        "E - Content and experience [E8. The availability of films in my preferred language influences my choice.]",
        "E - Content and experience [E9. Picture and sound quality are important when I choose where to watch a film.]",
        "E - Content and experience [E10. The big-screen experience makes cinema halls attractive to me.]",
    ],
    "Social_Influence": [
        "E - Social influence [E11. Friends or family recommendations influence which films I watch.]",
        "E - Social influence [E12. Online ratings and reviews influence my decision to watch a film.]",
        "E - Social influence [E13. Social media discussions or trailers influence my viewing choices.]",
    ],
    "Access_Control": [
        "E - Access / perceived control [E14. I have suitable devices available to watch OTT content when I want.]",
        "E - Access / perceived control [E15. My internet connection usually allows me to stream content without major difficulty.]",
        "E - Access / perceived control [E16. My schedule and leisure time affect whether I choose OTT or cinema.]",
        "E - Access / perceived control [E17. I can generally afford the viewing option I prefer.]",
    ],
}

ALL_LIKERT_ITEMS = [
    item for items in LIKERT_ITEMS.values() for item in items
]

PREFERRED_MEDIUM_VALID = {
    "both / depends on the film or situation",
    "ott platform",
    "cinema hall",
    "no clear preference",
}


# ============================================================
# 3. GENERAL HELPERS
# ============================================================

def section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def save_table(data, filename, index=False):
    path = TABLES_DIR / filename
    data.to_csv(path, index=index, encoding="utf-8-sig")
    print(f"SAVED TABLE: {path}")


def save_figure(filename):
    path = FIGURES_DIR / filename
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"SAVED FIGURE: {path}")


def clean_label(value):
    if pd.isna(value):
        return "[Missing]"
    return re.sub(r"\s+", " ", str(value)).strip()


def frequency_table(series):
    values = series.map(clean_label)
    counts = values.value_counts(dropna=False)
    result = counts.rename_axis("Response").reset_index(name="Frequency")
    denominator = int(result["Frequency"].sum())
    result["Percentage"] = (
        result["Frequency"] / denominator * 100
    ).round(2)
    return result


def plot_frequency(table, title, filename):
    plot_data = table[table["Response"] != "[Missing]"].copy()
    if plot_data.empty:
        return

    plot_data = plot_data.sort_values("Frequency", ascending=True)

    plt.figure(figsize=(10, max(5, 0.38 * len(plot_data))))
    plt.barh(
        plot_data["Response"].astype(str),
        plot_data["Frequency"]
    )
    plt.title(title)
    plt.xlabel("Number of respondents")
    plt.ylabel("Response category")
    save_figure(filename)


def parse_likert(series):
    """
    Extract a leading response code only when it is 1–5 and followed by
    a separator/end. Examples: '5 - Strongly agree', '2- Disagree', '3'.
    Values beginning with 6, 8, text, or unrelated content become NaN.
    """
    text = series.astype("string").str.strip()
    extracted = text.str.extract(
        r"^\s*([1-5])(?:\s*(?:-|–|—|$))",
        expand=False
    )
    return pd.to_numeric(extracted, errors="coerce")


def cronbach_alpha(data):
    data = data.dropna(axis=0, how="any")
    k = data.shape[1]

    if k < 2 or len(data) < 3:
        return np.nan, len(data)

    item_variances = data.var(axis=0, ddof=1)
    total_variance = data.sum(axis=1).var(ddof=1)

    if pd.isna(total_variance) or total_variance <= 0:
        return np.nan, len(data)

    alpha = (k / (k - 1)) * (
        1 - item_variances.sum() / total_variance
    )
    return float(alpha), len(data)


def cramers_v(chi2, n, rows, cols):
    denominator = n * min(rows - 1, cols - 1)
    if denominator <= 0:
        return np.nan
    return float(np.sqrt(chi2 / denominator))


# ============================================================
# 4. LOAD CLEANED DATA
# ============================================================

section("STEP 1 – LOADING PREPROCESSED DATA")

print("Input file:")
print(INPUT_FILE)
print("Output folder:")
print(OUTPUT_ROOT)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        "The cleaned dataset was not found. Run Program 1 first.\n"
        f"Expected file: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig", low_memory=False)
df.columns = df.columns.astype(str).str.strip()

print(f"Loaded cleaned dataset: {df.shape[0]} rows x {df.shape[1]} columns")


# Verify available columns
missing_columns = [
    col for col in COL.values()
    if col not in df.columns
]

if missing_columns:
    print("\nWARNING – Some mapped columns are not present:")
    for col in missing_columns:
        print(" -", col)

available_likert = [
    item for item in ALL_LIKERT_ITEMS if item in df.columns
]

print(f"Likert items available: {len(available_likert)} / 17")


# ============================================================
# 5. DATASET PROFILE AND MISSINGNESS
# ============================================================

section("STEP 2 – DATASET PROFILE")

profile = pd.DataFrame({
    "Measure": [
        "Number of eligible records",
        "Number of columns",
        "Total missing cells",
        "Total cells",
        "Overall missing percentage",
    ],
    "Value": [
        len(df),
        len(df.columns),
        int(df.isna().sum().sum()),
        int(df.shape[0] * df.shape[1]),
        round(
            df.isna().sum().sum()
            / max(df.shape[0] * df.shape[1], 1) * 100,
            2
        ),
    ],
})

save_table(profile, "01_dataset_profile.csv")

missing = pd.DataFrame({
    "Variable": df.columns,
    "Missing_N": [int(df[c].isna().sum()) for c in df.columns],
    "Missing_Percentage": [
        round(df[c].isna().mean() * 100, 2) for c in df.columns
    ],
    "Unique_Valid_Values": [
        int(df[c].nunique(dropna=True)) for c in df.columns
    ],
})
save_table(missing, "02_eda_missingness_by_variable.csv")


# ============================================================
# 6. DEMOGRAPHIC DESCRIPTIVE ANALYSIS
# ============================================================

section("STEP 3 – DEMOGRAPHIC DISTRIBUTIONS")

demographic_keys = [
    "age_group",
    "gender",
    "occupation",
    "education",
    "income",
    "area",
]

for key in demographic_keys:
    column = COL.get(key)
    if column and column in df.columns:
        table = frequency_table(df[column])
        save_table(table, f"demographic_{key}.csv")
        plot_frequency(
            table,
            f"Respondent distribution by {key.replace('_', ' ').title()}",
            f"demographic_{key}.png",
        )


# ============================================================
# 7. VIEWING BEHAVIOUR AND PREFERENCES
# ============================================================

section("STEP 4 – OTT AND CINEMA VIEWING PATTERNS")

behaviour_keys = [
    "ott_frequency",
    "cinema_frequency",
    "weekly_hours",
    "preferred_medium",
    "access_mode",
    "device",
    "internet_reliability",
    "viewing_company",
    "release_type",
    "release_importance",
    "ott_expenditure",
    "cinema_expenditure",
    "F1",
    "F2",
    "F3",
    "F4",
]

for key in behaviour_keys:
    column = COL.get(key)
    if column and column in df.columns:
        table = frequency_table(df[column])
        save_table(table, f"behaviour_{key}.csv")
        plot_frequency(
            table,
            f"Distribution: {key.replace('_', ' ').title()}",
            f"behaviour_{key}.png",
        )


# ============================================================
# 8. MULTIPLE-RESPONSE ANALYSIS
# ============================================================

section("STEP 5 – MULTIPLE-RESPONSE QUESTIONS")

multi_response_keys = [
    "ott_platforms",
    "genres",
    "languages",
    "decision_factors",
    "area_relationship",
]

for key in multi_response_keys:

    column = COL.get(key)

    if not column or column not in df.columns:
        continue

    response_count = len(df)
    selections = []

    for value in df[column].dropna():
        text = str(value).strip()
        if not text:
            continue

        # Google Forms multiple-selection answers are comma-separated.
        parts = [part.strip() for part in text.split(",")]
        selections.extend([part for part in parts if part])

    if not selections:
        print(f"No selections found for {key}")
        continue

    counts = pd.Series(selections).value_counts()

    table = counts.rename_axis("Selected_Response").reset_index(
        name="Number_of_Selections"
    )

    # This is respondent-level prevalence, not share of all selections.
    table["Percentage_of_Eligible_Respondents"] = (
        table["Number_of_Selections"] / response_count * 100
    ).round(2)

    save_table(table, f"multiple_response_{key}.csv")

    plot_data = table.sort_values(
        "Number_of_Selections",
        ascending=True
    )

    plt.figure(figsize=(11, max(5, 0.38 * len(plot_data))))
    plt.barh(
        plot_data["Selected_Response"],
        plot_data["Number_of_Selections"]
    )
    plt.title(f"Multiple-response analysis: {key.replace('_', ' ').title()}")
    plt.xlabel("Number of respondents selecting the option")
    plt.ylabel("Option")
    save_figure(f"multiple_response_{key}.png")


# ============================================================
# 9. LIKERT ITEM DESCRIPTIVE STATISTICS
# ============================================================

section("STEP 6 – LIKERT SCALE DESCRIPTIVE ANALYSIS")

likert_numeric = pd.DataFrame(index=df.index)
likert_quality_rows = []

for item in available_likert:

    numeric = parse_likert(df[item])
    likert_numeric[item] = numeric

    nonmissing_original = df[item].notna()
    invalid_n = int(
        (nonmissing_original & numeric.isna()).sum()
    )

    likert_quality_rows.append({
        "Item": item,
        "Valid_Responses": int(numeric.notna().sum()),
        "Missing_Original": int(df[item].isna().sum()),
        "Unparsed_or_Invalid": invalid_n,
        "Mean": round(numeric.mean(), 3) if numeric.notna().any() else np.nan,
        "Median": numeric.median() if numeric.notna().any() else np.nan,
        "SD": numeric.std(ddof=1) if numeric.notna().sum() > 1 else np.nan,
    })

likert_quality = pd.DataFrame(likert_quality_rows)
save_table(likert_quality, "likert_item_descriptive_statistics.csv")
save_table(likert_quality, "likert_item_data_quality.csv")

if not likert_numeric.empty:

    # Item response distributions
    item_distribution_rows = []

    for item in likert_numeric.columns:
        for score in [1, 2, 3, 4, 5]:
            count = int((likert_numeric[item] == score).sum())
            valid_n = int(likert_numeric[item].notna().sum())

            item_distribution_rows.append({
                "Item": item,
                "Likert_Score": score,
                "Frequency": count,
                "Percentage_of_valid_item_responses": (
                    round(count / valid_n * 100, 2) if valid_n else np.nan
                ),
            })

    save_table(
        pd.DataFrame(item_distribution_rows),
        "likert_response_distribution.csv"
    )

    # Mean score chart
    plot_data = likert_quality.dropna(subset=["Mean"]).copy()

    if not plot_data.empty:
        plot_data = plot_data.sort_values("Mean", ascending=True)

        plt.figure(figsize=(12, 9))
        plt.barh(
            plot_data["Item"].str.slice(0, 95),
            plot_data["Mean"]
        )
        plt.xlim(1, 5)
        plt.xlabel("Mean Likert score (1–5)")
        plt.title("Mean response score for each Likert item")
        save_figure("likert_item_mean_scores.png")


# ============================================================
# 10. CRONBACH'S ALPHA AND CONSTRUCT SCORES
# ============================================================

section("STEP 7 – INTERNAL CONSISTENCY AND CONSTRUCT SCORES")

alpha_rows = []
construct_scores = pd.DataFrame(index=df.index)

for construct, items in LIKERT_ITEMS.items():

    present_items = [item for item in items if item in likert_numeric.columns]

    if len(present_items) != len(items):
        alpha_rows.append({
            "Construct": construct,
            "Number_of_Items_Expected": len(items),
            "Number_of_Items_Found": len(present_items),
            "Complete_Case_N": 0,
            "Cronbach_Alpha": np.nan,
            "Status": "Not calculated: one or more items missing",
        })
        continue

    construct_data = likert_numeric[present_items]

    alpha, complete_n = cronbach_alpha(construct_data)

    alpha_rows.append({
        "Construct": construct,
        "Number_of_Items_Expected": len(items),
        "Number_of_Items_Found": len(present_items),
        "Complete_Case_N": complete_n,
        "Cronbach_Alpha": (
            round(alpha, 4) if pd.notna(alpha) else np.nan
        ),
        "Status": "Calculated on complete cases",
    })

    # Mean construct score if at least 80% of items are answered.
    min_answers = int(np.ceil(0.80 * len(present_items)))

    construct_scores[construct] = construct_data.mean(
        axis=1,
        skipna=True
    ).where(
        construct_data.notna().sum(axis=1) >= min_answers
    )

alpha_table = pd.DataFrame(alpha_rows)
save_table(alpha_table, "cronbach_alpha_constructs.csv")

if not construct_scores.empty:
    construct_scores.insert(
        0,
        "_source_row_id",
        df["_source_row_id"] if "_source_row_id" in df.columns else np.arange(1, len(df) + 1)
    )

    save_table(
        construct_scores,
        "likert_construct_scores.csv"
    )

    construct_summary = construct_scores.drop(
        columns=["_source_row_id"],
        errors="ignore"
    ).agg(["count", "mean", "std", "median", "min", "max"]).T

    construct_summary = construct_summary.reset_index(
        names="Construct"
    )

    save_table(
        construct_summary,
        "likert_construct_score_summary.csv"
    )


# ============================================================
# 11. CHI-SQUARE TESTS: DEMOGRAPHICS VS PREFERRED MEDIUM
# ============================================================

section("STEP 8 – CHI-SQUARE ASSOCIATION TESTS")

medium_col = COL["preferred_medium"]

chi_square_rows = []

if medium_col in df.columns:

    medium_clean = df[medium_col].astype("string").str.strip().str.casefold()

    valid_medium_mask = medium_clean.isin(PREFERRED_MEDIUM_VALID)

    chi_groups = [
        ("occupation", "Occupation"),
        ("gender", "Gender"),
        ("age_group", "Age group"),
        ("income", "Income group"),
    ]

    for key, label in chi_groups:

        group_col = COL.get(key)

        if not group_col or group_col not in df.columns:
            continue

        subset = df.loc[
            valid_medium_mask,
            [group_col, medium_col]
        ].copy()

        subset = subset.dropna()

        # Trim whitespace for consistent categories.
        subset[group_col] = subset[group_col].astype(str).str.strip()
        subset[medium_col] = subset[medium_col].astype(str).str.strip()

        # Drop empty labels.
        subset = subset[
            subset[group_col].ne("")
            & subset[medium_col].ne("")
        ]

        contingency = pd.crosstab(
            subset[group_col],
            subset[medium_col]
        )

        if contingency.shape[0] < 2 or contingency.shape[1] < 2:
            continue

        chi2, p_value, dof, expected = chi2_contingency(contingency)

        n = int(contingency.to_numpy().sum())
        v = cramers_v(
            chi2,
            n,
            contingency.shape[0],
            contingency.shape[1]
        )

        expected_below_5 = int((expected < 5).sum())
        total_cells = int(expected.size)
        pct_below_5 = (
            expected_below_5 / total_cells * 100
            if total_cells else np.nan
        )

        min_expected = float(expected.min())

        assumption_note = (
            "Expected-frequency diagnostic acceptable under common rule"
            if pct_below_5 <= 20 and min_expected >= 1
            else
            "Sparse expected counts: interpret Pearson chi-square cautiously; "
            "consider Monte Carlo/exact inference or substantively justified category consolidation"
        )

        contingency.to_csv(
            TABLES_DIR / f"crosstab_{key}_by_preferred_medium.csv",
            encoding="utf-8-sig"
        )

        chi_square_rows.append({
            "Demographic_Variable": label,
            "N": n,
            "Chi_Square": chi2,
            "Degrees_of_Freedom": dof,
            "P_Value": p_value,
            "Cramers_V": v,
            "Minimum_Expected_Count": min_expected,
            "Cells_Expected_Below_5": expected_below_5,
            "Percentage_Cells_Expected_Below_5": round(pct_below_5, 2),
            "Interpretation_Caution": assumption_note,
        })

chi_square_table = pd.DataFrame(chi_square_rows)
save_table(chi_square_table, "chi_square_demographics_by_preferred_medium.csv")


# ============================================================
# 12. KRUSKAL-WALLIS: CONSTRUCT SCORES BY DEMOGRAPHIC GROUP
# ============================================================

section("STEP 9 – KRUSKAL-WALLIS TESTS")

kruskal_rows = []

for construct in LIKERT_ITEMS.keys():

    if construct not in construct_scores.columns:
        continue

    for group_key, group_label in [
        ("occupation", "Occupation"),
        ("gender", "Gender"),
        ("age_group", "Age group"),
    ]:

        group_col = COL[group_key]

        if group_col not in df.columns:
            continue

        temp = pd.DataFrame({
            "group": df[group_col],
            "score": construct_scores[construct],
        }).dropna()

        temp["group"] = temp["group"].astype(str).str.strip()

        # Keep categories with at least 2 observed scores.
        groups = [
            g["score"].to_numpy()
            for _, g in temp.groupby("group")
            if len(g) >= 2
        ]

        group_count = len(groups)

        if group_count < 2:
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            statistic, p_value = kruskal(*groups)

        total_n = int(sum(len(g) for g in groups))

        # Epsilon-squared effect-size estimate for Kruskal-Wallis.
        # Can be slightly negative in small samples; retain raw estimate.
        epsilon_sq = (
            (statistic - group_count + 1)
            / (total_n - group_count)
            if total_n > group_count else np.nan
        )

        kruskal_rows.append({
            "Construct": construct,
            "Grouping_Variable": group_label,
            "N_Analysed": total_n,
            "Number_of_Groups": group_count,
            "H_Statistic": statistic,
            "Degrees_of_Freedom": group_count - 1,
            "P_Value": p_value,
            "Epsilon_Squared": epsilon_sq,
        })

kruskal_table = pd.DataFrame(kruskal_rows)
save_table(kruskal_table, "kruskal_construct_scores_by_demographics.csv")


# ============================================================
# 13. SPEARMAN CORRELATIONS
# ============================================================

section("STEP 10 – SPEARMAN CORRELATION ANALYSIS")

spearman_rows = []

# Ordinal constructs are continuous-ish composite means.
# F2/F3 are treated as ordinal only after valid Likert parsing.
ordinal_outcomes = {}

for key in ["F1", "F2", "F3", "F4"]:
    col = COL[key]
    if col in df.columns:
        ordinal_outcomes[key] = parse_likert(df[col])

# Include weekly viewing hours only if responses can be explicitly mapped.
weekly_col = COL["weekly_hours"]

weekly_order = {
    "less than 1 hour": 1,
    "1-3 hours": 2,
    "4-6 hours": 3,
    "7-10 hours": 4,
    "more than 10 hours": 5,
}

if weekly_col in df.columns:
    weekly_numeric = (
        df[weekly_col]
        .astype("string")
        .str.strip()
        .str.casefold()
        .map(weekly_order)
    )
    ordinal_outcomes["Weekly_Viewing_Hours_Ordinal"] = weekly_numeric

for construct in LIKERT_ITEMS.keys():

    if construct not in construct_scores.columns:
        continue

    for outcome_name, outcome_series in ordinal_outcomes.items():

        paired = pd.DataFrame({
            "construct": construct_scores[construct],
            "outcome": outcome_series,
        }).dropna()

        if len(paired) < 5:
            continue

        rho, p_value = spearmanr(
            paired["construct"],
            paired["outcome"]
        )

        spearman_rows.append({
            "Construct": construct,
            "Outcome": outcome_name,
            "N": len(paired),
            "Spearman_Rho": rho,
            "P_Value": p_value,
        })

spearman_table = pd.DataFrame(spearman_rows)
save_table(spearman_table, "spearman_constructs_with_ordinal_outcomes.csv")


# ============================================================
# 14. OCCUPATION BY PREFERRED MEDIUM – ROW PERCENTAGES
# ============================================================

section("STEP 11 – OCCUPATION-WISE PREFERRED MEDIUM")

occupation_col = COL["occupation"]

if occupation_col in df.columns and medium_col in df.columns:

    medium_clean = df[medium_col].astype("string").str.strip().str.casefold()
    mask = medium_clean.isin(PREFERRED_MEDIUM_VALID)

    cross_data = df.loc[mask, [occupation_col, medium_col]].dropna()

    count_table = pd.crosstab(
        cross_data[occupation_col],
        cross_data[medium_col]
    )

    row_percent = (
        pd.crosstab(
            cross_data[occupation_col],
            cross_data[medium_col],
            normalize="index"
        ) * 100
    ).round(2)

    count_table.to_csv(
        TABLES_DIR / "occupation_by_preferred_medium_counts.csv",
        encoding="utf-8-sig"
    )

    row_percent.to_csv(
        TABLES_DIR / "occupation_by_preferred_medium_row_percent.csv",
        encoding="utf-8-sig"
    )

    print("Saved occupation-wise count and row-percentage tables.")


# ============================================================
# 15. EXPENDITURE BAND ANALYSIS – CATEGORICAL ONLY
# ============================================================

section("STEP 12 – EXPENDITURE CATEGORY ANALYSIS")

for key in ["ott_expenditure", "cinema_expenditure"]:

    col = COL[key]

    if col in df.columns:

        table = frequency_table(df[col])

        save_table(
            table,
            f"expenditure_category_{key}.csv"
        )

        # Do not calculate means/correlations from bands.
        print(
            f"{key}: analysed as categorical spending bands; "
            "no numeric midpoint has been assigned."
        )


# ============================================================
# 16. RUN SUMMARY AND OUTPUT VERIFICATION
# ============================================================

section("STEP 13 – RUN SUMMARY")

summary = {
    "input_file": str(INPUT_FILE),
    "output_root": str(OUTPUT_ROOT),
    "eligible_records_read": int(len(df)),
    "columns_read": int(len(df.columns)),
    "likert_items_available": int(len(available_likert)),
    "tables_folder": str(TABLES_DIR),
    "figures_folder": str(FIGURES_DIR),
    "reports_folder": str(REPORTS_DIR),
    "notes": [
        "Multiple-response percentages use eligible respondent count as denominator.",
        "Expenditure ranges are treated as categories, not converted to numeric midpoints.",
        "Chi-square expected cell frequencies are reported for assumption checking.",
        "Likert construct scores require at least 80 percent item completion.",
        "No records are deleted or modified by this analysis program.",
    ],
}

summary_path = REPORTS_DIR / "07_eda_run_summary.json"

with summary_path.open("w", encoding="utf-8") as file:
    json.dump(summary, file, indent=4, ensure_ascii=False)

print(json.dumps(summary, indent=4, ensure_ascii=False))


# ============================================================
# 17. FINAL OUTPUT VERIFICATION
# ============================================================

section("STEP 14 – VERIFYING GENERATED OUTPUTS")

for label, folder in [
    ("TABLES", TABLES_DIR),
    ("FIGURES", FIGURES_DIR),
    ("REPORTS", REPORTS_DIR),
]:

    files = sorted(folder.glob("*"))

    print(f"\n{label}: {len(files)} file(s)")

    for path in files:
        if path.is_file():
            print(" [OK]", path.name)

table_count = len(list(TABLES_DIR.glob("*.csv")))
figure_count = len(list(FIGURES_DIR.glob("*.png")))

if table_count == 0:
    raise RuntimeError("No tables were generated. Check the column mappings.")

if figure_count == 0:
    print(
        "\nWARNING: No figures were generated. "
        "Check whether the mapped categorical variables contain usable responses."
    )

print("\n" + "=" * 72)
print("EDA AND STATISTICAL ANALYSIS COMPLETED")
print("=" * 72)
print(f"Eligible records analysed: {len(df)}")
print(f"CSV tables generated: {table_count}")
print(f"PNG figures generated: {figure_count}")
print(f"Output folder: {OUTPUT_ROOT}")
