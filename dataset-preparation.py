# cleaning and preparing the main dataset for regression
# taking care of duplicates, removing the problematic samples, etc...

"""Summary:
This is the first part of the cleaning process, focusing on finding and removing
duplicates. The dataset (all.csv) originally had 11274 rows. After remvoing the
duplicates, it now has 11227 rows.
The cleaning process is NOT FINISHED YET! The second part is done in one-final-check.py
"""

from pathlib import Path

import pandas as pd


# Loading the dataset
script_dir = Path(__file__).resolve().parent
input_path = script_dir / "all.csv" # all.csv is the original dataset that I downloaded

df = pd.read_csv(input_path)

# 1. Dataset size and column names
print("1. Dataset size & column names:")
print(f"Rows:    {df.shape[0]}")
print(f"Columns: {df.shape[1]}")
print(f"Names:   {list(df.columns)}")

print("#--------------------")

# 2. Showing the first 5 rows
print("2. Showing the 5 five rows:")
print(df.head())

print("#--------------------")

# 3. Column data types and missing values
print("3. Column data types and missing values:")
df.info()

print("#--------------------")

# 4. Statistical summary
print("4. Statistical summary:")
print(df.describe(include="all"))

print("#--------------------")

# 5. Information on duplicates
print("5. Info on the duplicates:")

# Completely identical rows
duplicate_rows = df[df.duplicated(keep=False)] #checking every row in df, returning T/F.
# keep=False marks all copies of a duplicate as T.

# Identical original sentence strings
duplicate_sentences = df[
    df.duplicated(
        subset=["sentence"],
        keep=False,
    )
]

# Normalizing sentences for duplicate detection (for example, case folding.)
df["sentence_normalized"] = (
    df["sentence"]
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

# Identical normalized sentence strings
normalized_duplicates = df[
    df.duplicated(
        subset=["sentence_normalized"],
        keep=False,
    )
]

print(
    f"Completely duplicated rows:               "
    f"{len(duplicate_rows)}"
)
print(
    f"Rows with repeated sentences:             "
    f"{len(duplicate_sentences)}"
)
print(
    f"Rows with normalized duplicate sentences: "
    f"{len(normalized_duplicates)}"
)

print("#--------------------")

# 6. Inspecting a frequent duplicate
print("6. Inspecting a frequent duplicate:")

blackberry_rows = (
    df[df["sentence"] == "BlackBerry.net)"]
    .sort_values(["domain", "avg_score"])
)

print(blackberry_rows.to_string(index=True))

print("#--------------------")

# 7. Creating a duplicate report
print("7. Creating a duplicate report:")

duplicate_report = (
    df.groupby(
        "sentence_normalized",
        dropna=False,
    )
    .agg(
        occurrence_count=("sentence", "size"),
        original_sentences=(
            "sentence",
            lambda values: list(values),
        ),
        domains=(
            "domain",
            lambda values: sorted(set(values)),
        ),
        scores=(
            "avg_score",
            lambda values: list(values),
        ),
        minimum_score=("avg_score", "min"),
        maximum_score=("avg_score", "max"),
        unique_score_count=("avg_score", "nunique"),
    )
    .reset_index()
)

duplicate_report = (
    duplicate_report[
        duplicate_report["occurrence_count"] > 1
    ]
    .sort_values(
        [
            "occurrence_count",
            "sentence_normalized",
        ],
        ascending=[False, True],
    )
)

duplicate_report_path = (
    script_dir / "duplicate_report.csv"
)

duplicate_report.to_csv(
    duplicate_report_path,
    index=False,
)

print(
    f"Duplicate groups found: "
    f"{len(duplicate_report)}"
)
print(
    f"Duplicate report saved to: "
    f"{duplicate_report_path}"
)

print("#--------------------")

# 8. Separating duplicate groups
print("8. Separating duplicate groups by score agreement:")

same_score_duplicates = duplicate_report[
    duplicate_report["unique_score_count"] == 1
]

score_conflicts = duplicate_report[
    duplicate_report["unique_score_count"] > 1
]

print(
    f"Groups with identical scores: "
    f"{len(same_score_duplicates)}"
)
print(
    f"Groups with different scores: "
    f"{len(score_conflicts)}"
)

print("#--------------------")

# 9. Removing broken fragments and email-signature artifacts
print("9. Removing broken fragments & email-signature artifacts:")

artifact_sentences = {
    "blackberry.net)",
    "jeb sent from my blackberry wireless handheld (www.",
    "5.",
    ">>",
    '>> > "jeb bush"',
    "__________________________________________________ do you yahoo!?",
    "sent from my blackberry wireless handheld (www.",
}

artifact_mask = df["sentence_normalized"].isin(
    artifact_sentences
)

removed_artifacts = df[artifact_mask].copy()
work_df = df[~artifact_mask].copy()

print(
    f"Artifact rows identified: "
    f"{len(removed_artifacts)}"
)

print("#--------------------")

# 10. Removing conflicting cross-domain duplicates
print("10. Removing conflicting cross-domain duplicates:")

cross_domain_sentences = {
    "god bless you.",
    "what do you think?",
}

cross_domain_mask = work_df[
    "sentence_normalized"
].isin(cross_domain_sentences)

removed_cross_domain = work_df[
    cross_domain_mask
].copy()

work_df = work_df[
    ~cross_domain_mask
].copy()

print(
    f"Cross-domain rows identified: "
    f"{len(removed_cross_domain)}"
)

print("#--------------------")

# 11. Checking for remaining cross-domain duplicates
print("11. Checking for remaining cross-domain duplicates:")

domain_counts = (
    work_df.groupby(
        "sentence_normalized"
    )["domain"]
    .nunique()
)

remaining_cross_domain = domain_counts[
    domain_counts > 1
]

if not remaining_cross_domain.empty:
    raise ValueError(
        "Some cross-domain duplicates remain:\n"
        f"{remaining_cross_domain}"
    )

print("No cross-domain duplicates remain.")

print("#--------------------")


# 12. Combining valid same-domain duplicates
print("12. Combining valid same-domain duplicates:")

clean_df = (
    work_df.groupby(
        "sentence_normalized",
        as_index=False,
        sort=False,
    )
    .agg(
        sentence=("sentence", "first"),
        domain=("domain", "first"),
        avg_score=("avg_score", "mean"),
        source_occurrences=("avg_score", "size"),
        score_min=("avg_score", "min"),
        score_max=("avg_score", "max"),
        score_std=(
            "avg_score",
            lambda scores: scores.std(ddof=0),
        ),
    )
)

collapsed_rows = len(work_df) - len(clean_df)

print(
    f"Duplicate copies collapsed: "
    f"{collapsed_rows}"
)

print("#--------------------")

# 13. Adding score and source
print("13. Adding score & source metadata:")

clean_df["score_normalized"] = (
    clean_df["avg_score"] + 3
) / 6

clean_df["text_origin"] = "human"
clean_df["label_source"] = "human_annotation"

clean_df = clean_df[
    [
        "domain",
        "sentence",
        "sentence_normalized",
        "avg_score",
        "score_normalized",
        "source_occurrences",
        "score_min",
        "score_max",
        "score_std",
        "text_origin",
        "label_source",
    ]
]

print("Metadata columns added.")

print("#--------------------")

# 14. Saving the  files
print("14. Saving the prepared files:")

clean_output_path = (
    script_dir / "gold_formality_clean.csv" # 11227 rows remain.
)

artifact_output_path = (
    script_dir / "removed_artifacts.csv" #27 were removed.
)

cross_domain_output_path = (
    script_dir
    / "removed_cross_domain_duplicates.csv" # 4 removed.
)

clean_df.to_csv(
    clean_output_path,
    index=False,
)

removed_artifacts.to_csv(
    artifact_output_path,
    index=False,
)

removed_cross_domain.to_csv(
    cross_domain_output_path,
    index=False,
)

print(f"Clean dataset: {clean_output_path}")
print(f"Removed artifacts: {artifact_output_path}")
print(
    "Removed cross-domain duplicates: "
    f"{cross_domain_output_path}"
)

print("#--------------------")


# 15. Cleaning summary
print("15. Cleaning summary:")

print(
    f"Original rows:                    "
    f"{len(df)}"
)
print(
    f"Artifact rows removed:            "
    f"{len(removed_artifacts)}"
)
print(
    f"Cross-domain duplicates removed:  "
    f"{len(removed_cross_domain)}"
)
print(
    f"Duplicate copies collapsed:       "
    f"{collapsed_rows}"
)
print(
    f"Final rows:                       "
    f"{len(clean_df)}"
)