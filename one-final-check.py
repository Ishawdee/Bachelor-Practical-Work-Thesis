# one final check for cleaning (the second part of cleaning the dataset)

""" Summary of what was done in this file:
Dataset was originally cleaned in dataset-preparation.py file; going from 11274
rows to 11227. That was the first part of the cleaning.
Aside from the duplicates (that were removed in dataset-preparation.py), there were
also 44 texts containing zero or one word. Some were simply short words
(for example, “Yup.”). However, there were Formatting markers (*, >), Isolated
numbers (2., 207.), Email quotation artifact (>> Kathleen), and names (John) among
them that carry little to no importance, so they needed to be removed, too. 15 were
removed, therefore the dataset now has 11212 rows. With this, cleaning the original
combined dataset is over.
gold_formality_final.csv is the final, cleaned main dataset. """

from pathlib import Path

import numpy as np
import pandas as pd


# Storing validation results
failures = []
warnings = []


# Printing the result of a critical check
def check(name, condition, details=""):
    if condition:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name}")

        if details:
            print(f"       {details}")

        failures.append(name)


# Printing the result of a non-critical check
def warn(name, condition, details=""):
    if condition:
        print(f"[PASS] {name}")
    else:
        print(f"[WARN] {name}")

        if details:
            print(f"       {details}")

        warnings.append(name)


# Loading the cleaned dataset
script_dir = Path(__file__).resolve().parent
input_path = script_dir / "gold_formality_clean.csv"

df = pd.read_csv(input_path)


# 1. Dataset size and column names
print("1. Dataset size and column names:")
print(f"File:    {input_path}")
print(f"Rows:    {df.shape[0]}")
print(f"Columns: {df.shape[1]}")
print(f"Names:   {list(df.columns)}")

print("#--------------------")


# 2. Checking the required columns
print("2. Checking the required columns:")

required_columns = [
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

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

check(
    "All expected columns are present",
    len(missing_columns) == 0,
    f"Missing columns: {missing_columns}",
)

if missing_columns:
    raise SystemExit(
        "Validation stopped because required columns are missing."
    )

print("#--------------------")


# 3. Checking missing and empty values
print("3. Checking missing and empty values:")

missing_counts = (
    df[required_columns]
    .isna()
    .sum()
)

columns_with_missing = missing_counts[
    missing_counts > 0
]

empty_sentence_mask = (
    df["sentence"]
    .astype(str)
    .str.strip()
    .eq("")
)

empty_normalized_mask = (
    df["sentence_normalized"]
    .astype(str)
    .str.strip()
    .eq("")
)

check(
    "No missing values in required columns",
    columns_with_missing.empty,
    columns_with_missing.to_string(),
)

check(
    "No empty sentences",
    not empty_sentence_mask.any(),
    f"Empty sentence rows: {empty_sentence_mask.sum()}",
)

check(
    "No empty normalized sentences",
    not empty_normalized_mask.any(),
    (
        f"Empty normalized rows: "
        f"{empty_normalized_mask.sum()}"
    ),
)

print("#--------------------")


# 4. Checking normalized sentences
print("4. Checking normalized sentences:")

recalculated_normalized = (
    df["sentence"]
    .astype(str)
    .str.lower()
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

normalization_mismatch = (
    recalculated_normalized
    != df["sentence_normalized"]
)

check(
    "sentence_normalized matches the normalization procedure",
    not normalization_mismatch.any(),
    (
        f"Mismatching rows: "
        f"{normalization_mismatch.sum()}"
    ),
)

if normalization_mismatch.any():
    print(
        df.loc[
            normalization_mismatch,
            [
                "sentence",
                "sentence_normalized",
            ],
        ]
        .head(10)
        .to_string(index=False)
    )

print("#--------------------")


# 5. Checking duplicates
print("5. Checking duplicates:")

complete_duplicate_mask = df.duplicated(
    keep=False
)

exact_sentence_duplicate_mask = df.duplicated(
    subset=["sentence"],
    keep=False,
)

normalized_duplicate_mask = df.duplicated(
    subset=["sentence_normalized"],
    keep=False,
)

check(
    "No completely duplicated rows",
    not complete_duplicate_mask.any(),
    (
        f"Rows involved: "
        f"{complete_duplicate_mask.sum()}"
    ),
)

check(
    "No repeated exact sentence strings",
    not exact_sentence_duplicate_mask.any(),
    (
        f"Rows involved: "
        f"{exact_sentence_duplicate_mask.sum()}"
    ),
)

check(
    "No repeated normalized sentences",
    not normalized_duplicate_mask.any(),
    (
        f"Rows involved: "
        f"{normalized_duplicate_mask.sum()}"
    ),
)

if normalized_duplicate_mask.any():
    print("Remaining normalized duplicates:")

    print(
        df.loc[
            normalized_duplicate_mask,
            [
                "domain",
                "avg_score",
                "sentence",
                "sentence_normalized",
            ],
        ]
        .sort_values("sentence_normalized")
        .to_string(index=False)
    )

print("#--------------------")


# 6. Checking cross-domain duplicates
print("6. Checking cross-domain duplicates:")

domains_per_sentence = (
    df.groupby(
        "sentence_normalized"
    )["domain"]
    .nunique()
)

cross_domain_groups = domains_per_sentence[
    domains_per_sentence > 1
]

check(
    "No normalized sentence occurs in multiple domains",
    cross_domain_groups.empty,
    (
        f"Cross-domain sentence groups: "
        f"{len(cross_domain_groups)}"
    ),
)

print("#--------------------")


# 7. Checking numeric columns
print("7. Checking numeric columns:")

numeric_columns = [
    "avg_score",
    "score_normalized",
    "source_occurrences",
    "score_min",
    "score_max",
    "score_std",
]

non_numeric_problems = {}

for column in numeric_columns:
    converted_values = pd.to_numeric(
        df[column],
        errors="coerce",
    )

    invalid_count = converted_values.isna().sum()

    if invalid_count > 0:
        non_numeric_problems[column] = invalid_count

check(
    "All score and occurrence columns are numeric",
    len(non_numeric_problems) == 0,
    f"Problems: {non_numeric_problems}",
)

score_columns = [
    "avg_score",
    "score_normalized",
    "score_min",
    "score_max",
    "score_std",
]

finite_scores = np.isfinite(
    df[score_columns].to_numpy(dtype=float)
).all()

check(
    "All score values are finite",
    finite_scores,
    "NaN or infinite score values were found.",
)

print("#--------------------")


# 8. Checking score ranges
print("8. Checking score ranges:")

raw_score_in_range = (
    df["avg_score"]
    .between(-3, 3)
    .all()
)

normalized_score_in_range = (
    df["score_normalized"]
    .between(0, 1)
    .all()
)

check(
    "All avg_score values are within [-3, 3]",
    raw_score_in_range,
    (
        f"Observed range: "
        f"{df['avg_score'].min()} to "
        f"{df['avg_score'].max()}"
    ),
)

check(
    "All score_normalized values are within [0, 1]",
    normalized_score_in_range,
    (
        f"Observed range: "
        f"{df['score_normalized'].min()} to "
        f"{df['score_normalized'].max()}"
    ),
)

print("#--------------------")


# 9. Checking the normalized-score calculation
print("9. Checking the normalized-score calculation:")

expected_normalized_score = (
    df["avg_score"] + 3
) / 6

score_formula_matches = np.allclose(
    df["score_normalized"],
    expected_normalized_score,
    atol=1e-10,
    rtol=0,
)

check(
    "score_normalized equals (avg_score + 3) / 6",
    score_formula_matches,
    (
        "At least one normalized score does not "
        "match the expected formula."
    ),
)

print("#--------------------")


# 10. Checking merged-score metadata
print("10. Checking merged-score metadata:")

valid_occurrence_counts = (
    (df["source_occurrences"] >= 1)
    & np.isclose(
        df["source_occurrences"],
        np.round(df["source_occurrences"]),
    )
)

min_mean_max_valid = (
    (
        df["score_min"]
        <= df["avg_score"] + 1e-10
    )
    & (
        df["avg_score"]
        <= df["score_max"] + 1e-10
    )
)

non_negative_standard_deviation = (
    df["score_std"] >= 0
)

check(
    "source_occurrences contains positive integer counts",
    valid_occurrence_counts.all(),
    (
        f"Invalid rows: "
        f"{(~valid_occurrence_counts).sum()}"
    ),
)

check(
    "Every mean score lies between score_min and score_max",
    min_mean_max_valid.all(),
    (
        f"Invalid rows: "
        f"{(~min_mean_max_valid).sum()}"
    ),
)

check(
    "All score_std values are non-negative",
    non_negative_standard_deviation.all(),
    (
        f"Invalid rows: "
        f"{(~non_negative_standard_deviation).sum()}"
    ),
)

single_occurrence_mask = (
    df["source_occurrences"] == 1
)

single_occurrence_metadata_valid = (
    np.isclose(
        df.loc[
            single_occurrence_mask,
            "avg_score",
        ],
        df.loc[
            single_occurrence_mask,
            "score_min",
        ],
        atol=1e-10,
    )
    & np.isclose(
        df.loc[
            single_occurrence_mask,
            "avg_score",
        ],
        df.loc[
            single_occurrence_mask,
            "score_max",
        ],
        atol=1e-10,
    )
    & np.isclose(
        df.loc[
            single_occurrence_mask,
            "score_std",
        ],
        0,
        atol=1e-10,
    )
)

check(
    "Single-occurrence rows have min=max=mean and std=0",
    single_occurrence_metadata_valid.all(),
    (
        f"Invalid rows: "
        f"{(~single_occurrence_metadata_valid).sum()}"
    ),
)

print("#--------------------")


# 11. Checking previously removed artifacts
print("11. Checking previously removed artifacts:")

removed_artifact_sentences = {
    "blackberry.net)",
    "jeb sent from my blackberry wireless handheld (www.",
    "5.",
    ">>",
    '>> > "jeb bush"',
    "__________________________________________________ do you yahoo!?",
    "sent from my blackberry wireless handheld (www.",
}

remaining_artifact_mask = df[
    "sentence_normalized"
].isin(removed_artifact_sentences)

check(
    "None of the identified extraction artifacts remain",
    not remaining_artifact_mask.any(),
    (
        f"Remaining artifact rows: "
        f"{remaining_artifact_mask.sum()}"
    ),
)

print("#--------------------")


# 12. Checking previously removed cross-domain conflicts
print("12. Checking previously removed cross-domain conflicts:")

removed_cross_domain_sentences = {
    "god bless you.",
    "what do you think?",
}

remaining_conflict_mask = df[
    "sentence_normalized"
].isin(removed_cross_domain_sentences)

check(
    "Removed cross-domain conflicts are absent",
    not remaining_conflict_mask.any(),
    (
        f"Remaining rows: "
        f"{remaining_conflict_mask.sum()}"
    ),
)

print("#--------------------")


# 13. Checking source metadata
print("13. Checking source metadata:")

print("Domain counts:")
print(
    df["domain"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nText origin values:")
print(
    df["text_origin"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nLabel source values:")
print(
    df["label_source"]
    .value_counts(dropna=False)
    .to_string()
)

check(
    "All rows are marked as human text",
    df["text_origin"].eq("human").all(),
    (
        f"Unexpected values: "
        f"{df['text_origin'].unique().tolist()}"
    ),
)

check(
    "All labels are marked as human annotations",
    df["label_source"]
    .eq("human_annotation")
    .all(),
    (
        f"Unexpected values: "
        f"{df['label_source'].unique().tolist()}"
    ),
)

print("#--------------------")


# 14. Checking whitespace and control characters
print("14. Checking whitespace and control characters:")

leading_or_trailing_whitespace = (
    df["sentence"]
    != df["sentence"].str.strip()
)

repeated_whitespace = (
    df["sentence"]
    .str.contains(
        r"\s{2,}",
        regex=True,
        na=False,
    )
)

control_character_mask = (
    df["sentence"]
    .str.contains(
        r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]",
        regex=True,
        na=False,
    )
)

warn(
    "No sentences have leading or trailing whitespace",
    not leading_or_trailing_whitespace.any(),
    (
        f"Rows involved: "
        f"{leading_or_trailing_whitespace.sum()}"
    ),
)

print(
    "Rows containing repeated whitespace: "
    f"{repeated_whitespace.sum()}"
)
print(
    "Repeated whitespace will be removed when "
    "sentence_clean is created."
)

check(
    "No unexpected control characters",
    not control_character_mask.any(),
    (
        f"Rows involved: "
        f"{control_character_mask.sum()}"
    ),
)

print("#--------------------")


# 15. Inspecting very short texts
print("15. Inspecting very short texts:")

word_counts = (
    df["sentence"]
    .str.findall(r"\b\w+\b")
    .str.len()
)

very_short_mask = word_counts <= 1

print(
    f"Rows containing zero or one word: "
    f"{very_short_mask.sum()}"
)

if very_short_mask.any():
    print(
        df.loc[
            very_short_mask,
            [
                "domain",
                "avg_score",
                "sentence",
            ],
        ]
        .sort_values(
            [
                "domain",
                "sentence",
            ]
        )
        .to_string(index=False)
    )

print("#--------------------")


# 16. Score summary
print("16. Score summary:")

print(
    df[
        [
            "avg_score",
            "score_normalized",
            "source_occurrences",
            "score_std",
        ]
    ]
    .describe()
    .to_string()
)

print("#--------------------")


# 17. Merged-sentence summary
print("17. Merged-sentence summary:")

merged_rows = df[
    df["source_occurrences"] > 1
]

print(
    f"Rows representing merged sentences: "
    f"{len(merged_rows)}"
)
print(
    f"Maximum number of combined source rows: "
    f"{df['source_occurrences'].max()}"
)

if not merged_rows.empty:
    print(
        merged_rows[
            [
                "domain",
                "sentence",
                "avg_score",
                "source_occurrences",
                "score_min",
                "score_max",
                "score_std",
            ]
        ]
        .sort_values(
            "source_occurrences",
            ascending=False,
        )
        .to_string(index=False)
    )

print("#--------------------")


# 18. Checking the preliminary validation result
print("18. Checking the preliminary validation result:")

if failures:
    print(
        f"Critical checks failed: "
        f"{len(failures)}"
    )

    for failure in failures:
        print(f"- {failure}")

    raise SystemExit(
        "Final cleaning was not performed because "
        "critical checks failed."
    )

print("All critical preliminary checks passed.")

if warnings:
    print(
        f"Non-critical warnings: "
        f"{len(warnings)}"
    )

    for warning in warnings:
        print(f"- {warning}")

print("#--------------------")


# 19. Removing short non-sentence artifacts
print("19. Removing short non-sentence artifacts:")

short_artifacts = {
    "*",
    "- - Costas.",
    "-liza",
    "2.",
    "207.",
    "=====================================================",
    ">",
    ">> Kathleen, >>",
    "Adam",
    "Berthy",
    "CJR",
    "John",
    "Karen",
    "Tramm",
    "ann",
}

missing_short_artifacts = (
    short_artifacts
    - set(df["sentence"])
)

check(
    "All manually identified short artifacts were found",
    len(missing_short_artifacts) == 0,
    (
        f"Missing artifacts: "
        f"{sorted(missing_short_artifacts)}"
    ),
)

short_artifact_mask = df["sentence"].isin(
    short_artifacts
)

removed_short_artifacts = df[
    short_artifact_mask
].copy()

df_final = df[
    ~short_artifact_mask
].copy()

print(
    f"Rows before final artifact cleanup: "
    f"{len(df)}"
)
print(
    f"Short artifacts removed: "
    f"{len(removed_short_artifacts)}"
)
print(
    f"Rows after final artifact cleanup: "
    f"{len(df_final)}"
)

print("\nRemoved rows:")

print(
    removed_short_artifacts[
        [
            "domain",
            "avg_score",
            "sentence",
        ]
    ]
    .sort_values(
        [
            "domain",
            "sentence",
        ]
    )
    .to_string(index=False)
)

print("#--------------------")


# 20. Creating the final model-input column
print("20. Creating the final model-input column:")

df_final["sentence_clean"] = (
    df_final["sentence"]
    .astype(str)
    .str.replace(r"\s+", " ", regex=True)
    .str.strip()
)

print(
    "sentence_clean was created while preserving "
    "capitalization and punctuation."
)

print("#--------------------")


# 21. Saving the final files
print("21. Saving the final files:")

output_path = (
    script_dir / "gold_formality_final.csv" # with 11212 rows remaining.
)

removed_output_path = (
    script_dir / "removed_short_artifacts.csv" # 15 removed.
)

df_final.to_csv(
    output_path,
    index=False,
)

removed_short_artifacts.to_csv(
    removed_output_path,
    index=False,
)

print(f"Final dataset: {output_path}")
print(
    f"Removed short artifacts: "
    f"{removed_output_path}"
)

print("#--------------------")


# 22. Running final safety checks
print("22. Running final safety checks:")

final_empty_sentence_mask = (
    df_final["sentence_clean"]
    .eq("")
)

final_exact_duplicate_mask = (
    df_final.duplicated(
        subset=["sentence_clean"],
        keep=False,
    )
)

final_normalized_duplicate_mask = (
    df_final.duplicated(
        subset=["sentence_normalized"],
        keep=False,
    )
)

final_repeated_whitespace_mask = (
    df_final["sentence_clean"]
    .str.contains(
        r"\s{2,}",
        regex=True,
        na=False,
    )
)

final_leading_or_trailing_whitespace = (
    df_final["sentence_clean"]
    != df_final["sentence_clean"].str.strip()
)

remaining_short_artifact_mask = (
    df_final["sentence"]
    .isin(short_artifacts)
)

check(
    "The final dataset has no missing values",
    df_final.isna().sum().sum() == 0,
    (
        f"Missing values: "
        f"{df_final.isna().sum().sum()}"
    ),
)

check(
    "No final model-input sentence is empty",
    not final_empty_sentence_mask.any(),
    (
        f"Empty rows: "
        f"{final_empty_sentence_mask.sum()}"
    ),
)

check(
    "No exact model-input sentence is duplicated",
    not final_exact_duplicate_mask.any(),
    (
        f"Rows involved: "
        f"{final_exact_duplicate_mask.sum()}"
    ),
)

check(
    "No normalized sentence is duplicated",
    not final_normalized_duplicate_mask.any(),
    (
        f"Rows involved: "
        f"{final_normalized_duplicate_mask.sum()}"
    ),
)

check(
    "All raw scores remain within [-3, 3]",
    df_final["avg_score"]
    .between(-3, 3)
    .all(),
    (
        f"Observed range: "
        f"{df_final['avg_score'].min()} to "
        f"{df_final['avg_score'].max()}"
    ),
)

check(
    "All normalized scores remain within [0, 1]",
    df_final["score_normalized"]
    .between(0, 1)
    .all(),
    (
        f"Observed range: "
        f"{df_final['score_normalized'].min()} to "
        f"{df_final['score_normalized'].max()}"
    ),
)

check(
    "No repeated whitespace remains in sentence_clean",
    not final_repeated_whitespace_mask.any(),
    (
        f"Rows involved: "
        f"{final_repeated_whitespace_mask.sum()}"
    ),
)

check(
    "No leading or trailing whitespace remains in sentence_clean",
    not final_leading_or_trailing_whitespace.any(),
    (
        f"Rows involved: "
        f"{final_leading_or_trailing_whitespace.sum()}"
    ),
)

check(
    "None of the short artifacts remain",
    not remaining_short_artifact_mask.any(),
    (
        f"Rows involved: "
        f"{remaining_short_artifact_mask.sum()}"
    ),
)

print("#--------------------")


# 23. Final dataset summary
print("23. Final dataset summary:")

print(f"Rows:           {len(df_final)}")
print(f"Columns:        {len(df_final.columns)}")
print(
    f"Missing values: "
    f"{df_final.isna().sum().sum()}"
)
print(
    f"Score range:    "
    f"{df_final['avg_score'].min()} to "
    f"{df_final['avg_score'].max()}"
)

print("\nDomain counts:")

print(
    df_final["domain"]
    .value_counts(dropna=False)
    .to_string()
)

print("#--------------------")


# 24. Final validation result
print("24. Final validation result:")

if failures:
    print(
        f"[FAIL] Critical checks failed: "
        f"{len(failures)}"
    )

    for failure in failures:
        print(f"- {failure}")

    raise SystemExit(1)

print("PASS.")