
import re
import pandas as pd

print("=" * 60)
print("DATASET METADATA ANALYSIS")
print("STEP 9.2 - DATES AND MULTI-CATEGORY ANALYSIS")
print("=" * 60)

# 1. Load original dataset
df = pd.read_parquet(
    "train-00000-of-00001.parquet"
).copy()

class_names = {
    0: "Algorithms",
    1: "NLP and Artificial Intelligence",
    2: "Systems and Infrastructure",
    3: "Computer Vision"
}

df["track_name"] = df["label"].map(class_names)

print("\nTotal Papers:", len(df))

# 2. Inspect arXiv ID format
print("\nARXIV ID FORMAT ANALYSIS")

df["arxiv_id_clean"] = (
    df["arxiv_id"].astype(str).str.strip()
)

# Modern arXiv IDs normally contain
# four digits, a dot and four or five digits.
# An optional version suffix may also exist.

valid_id_pattern = (
    r"^\d{4}\.\d{4,5}(?:v\d+)?$"
)

valid_ids = df["arxiv_id_clean"].str.fullmatch(
    valid_id_pattern
)

print("Standard Format IDs:", valid_ids.sum())
print("Non-standard Format IDs:", (~valid_ids).sum())

if (~valid_ids).any():

    print("\nSample Non-standard IDs:")

    print(
        df.loc[
            ~valid_ids,
            "arxiv_id_clean"
        ].head(15).to_string(index=False)
    )

# 3. Extract year and month from arXiv ID
# This represents the identifier assignment
# month, not the formal publication date.

def extract_submission_month(arxiv_id):

    match = re.match(
        r"^(\d{2})(\d{2})\.",
        str(arxiv_id)
    )

    if not match:
        return None

    year = 2000 + int(match.group(1))
    month = int(match.group(2))

    if not 1 <= month <= 12:
        return None

    return f"{year:04d}-{month:02d}"


df["arxiv_submission_month"] = (
    df["arxiv_id_clean"].apply(
        extract_submission_month
    )
)

df["submission_year"] = (
    df["arxiv_submission_month"].str[:4]
)

print("\nARXIV SUBMISSION DATE ANALYSIS")

valid_dates = (
    df["arxiv_submission_month"].dropna()
)

print("Extractable Dates:", len(valid_dates))

print(
    "Unextractable Dates:",
    df["arxiv_submission_month"].isna().sum()
)

if not valid_dates.empty:

    print(
        "Earliest Submission Month:",
        valid_dates.min()
    )

    print(
        "Latest Submission Month:",
        valid_dates.max()
    )

print("\nSUBMISSION YEAR DISTRIBUTION")

print(
    df["submission_year"]
    .value_counts()
    .sort_index()
    .to_string()
)

# 4. Parse multi-category metadata
def parse_categories(value):

    categories = [
        cat.strip()
        for cat in str(value).split("|")
        if cat.strip()
    ]

    # Remove repeated categories
    return list(dict.fromkeys(categories))


df["category_list"] = (
    df["all_cats"].apply(parse_categories)
)

df["category_count"] = (
    df["category_list"].apply(len)
)

df["is_multi_category"] = (
    df["category_count"] > 1
)

single_count = int(
    (df["category_count"] == 1).sum()
)

multi_count = int(
    df["is_multi_category"].sum()
)

empty_count = int(
    (df["category_count"] == 0).sum()
)

print("\nMULTI-CATEGORY ANALYSIS")

print("Single-category Papers:", single_count)

print(
    f"Single-category Percentage: "
    f"{single_count / len(df) * 100:.2f}%"
)

print("Multi-category Papers:", multi_count)

print(
    f"Multi-category Percentage: "
    f"{multi_count / len(df) * 100:.2f}%"
)

print("Empty Category Lists:", empty_count)

print(
    "Maximum Categories per Paper:",
    df["category_count"].max()
)

print("\nCATEGORY COUNT DISTRIBUTION")

print(
    df["category_count"]
    .value_counts()
    .sort_index()
    .to_string()
)

# 5. Verify primary category metadata
df["primary_category_present"] = [
    primary in categories
    for primary, categories in zip(
        df["primary_cat"],
        df["category_list"]
    )
]

print("\nPRIMARY CATEGORY VALIDATION")

print(
    "Primary Category Present in All Categories:",
    df["primary_category_present"].sum()
)

print(
    "Primary Category Missing from All Categories:",
    (~df["primary_category_present"]).sum()
)

# 6. Multi-category distribution by track
track_summary = df.groupby(
    ["label", "track_name"]
).agg(
    total_papers=("arxiv_id", "size"),
    multi_category_papers=(
        "is_multi_category", "sum"
    ),
    average_categories=(
        "category_count", "mean"
    )
).reset_index()

track_summary["multi_category_percentage"] = (
    track_summary["multi_category_papers"]
    / track_summary["total_papers"]
    * 100
)

print("\nMULTI-CATEGORY DISTRIBUTION BY TRACK")

print(
    track_summary.round(4).to_string(
        index=False
    )
)

# 7. Analyse primary category vs assigned label
category_mapping = pd.crosstab(
    df["primary_cat"],
    df["label"]
)

category_mapping = category_mapping.reindex(
    columns=[0, 1, 2, 3],
    fill_value=0
)

category_mapping.columns = [
    "Algorithms",
    "NLP_AI",
    "Systems",
    "Computer_Vision"
]

category_mapping["total_papers"] = (
    category_mapping.sum(axis=1)
)

category_mapping["number_of_assigned_tracks"] = (
    category_mapping[
        [
            "Algorithms",
            "NLP_AI",
            "Systems",
            "Computer_Vision"
        ]
    ] > 0
).sum(axis=1)

category_mapping = category_mapping.sort_values(
    "total_papers",
    ascending=False
)

print("\nPRIMARY CATEGORY VS ASSIGNED TRACK")

print(
    category_mapping.head(20).to_string()
)

ambiguous_mapping = category_mapping[
    category_mapping[
        "number_of_assigned_tracks"
    ] > 1
]

print(
    "\nPrimary Categories Assigned "
    "to Multiple Tracks:",
    len(ambiguous_mapping)
)

if not ambiguous_mapping.empty:

    print(
        ambiguous_mapping.to_string()
    )

# 8. Inspect exact duplicate text fields
print("\nDUPLICATE TEXT ANALYSIS")

print(
    "Duplicate Titles:",
    df.duplicated(
        subset=["title"]
    ).sum()
)

print(
    "Duplicate Abstracts:",
    df.duplicated(
        subset=["abstract"]
    ).sum()
)

print(
    "Duplicate Title and Abstract Pairs:",
    df.duplicated(
        subset=["title", "abstract"]
    ).sum()
)

print(
    "Duplicate Title, Abstract and Label:",
    df.duplicated(
        subset=["title", "abstract", "label"]
    ).sum()
)

# 9. Save audit results
track_summary.to_csv(
    "dataset_multicategory_summary.csv",
    index=False
)

category_mapping.to_csv(
    "dataset_category_label_mapping.csv"
)

date_distribution = (
    df["arxiv_submission_month"]
    .value_counts()
    .sort_index()
    .rename_axis("submission_month")
    .reset_index(name="paper_count")
)

date_distribution.to_csv(
    "dataset_submission_date_distribution.csv",
    index=False
)

metadata_columns = [
    "arxiv_id",
    "title",
    "primary_cat",
    "all_cats",
    "label",
    "track_name",
    "arxiv_submission_month",
    "submission_year",
    "category_count",
    "is_multi_category",
    "primary_category_present"
]

df[metadata_columns].to_csv(
    "dataset_metadata_audit.csv",
    index=False
)

print("\n" + "=" * 60)
print("METADATA ANALYSIS COMPLETED")
print("=" * 60)

print("All metadata audit files saved.")
print("Original Dataset Modified: NO")
print("Model Retraining Required: NOT YET")
