
import re
import pandas as pd

print("=" * 60)
print("PAPER IDENTITY AND PREPRINT VERSION AUDIT")
print("STEP 9.3")
print("=" * 60)

# 1. Load datasets
df = pd.read_parquet(
    "train-00000-of-00001.parquet"
).copy()

train_df = pd.read_csv(
    "specter2_training_aligned.csv"
)

test_df = pd.read_csv(
    "specter2_testing_aligned.csv"
)

print("\nDATASET INFORMATION")
print("Original Papers:", len(df))
print("Training Papers:", len(train_df))
print("Testing Papers:", len(test_df))

# 2. Clean arXiv IDs
df["clean_arxiv_id"] = (
    df["arxiv_id"].astype(str).str.strip()
)

# 3. Detect explicit version suffixes
df["has_version_suffix"] = (
    df["clean_arxiv_id"]
    .str.contains(r"v\d+$", regex=True)
)

print("\nPREPRINT VERSION ANALYSIS")

print(
    "IDs with Version Suffix:",
    df["has_version_suffix"].sum()
)

# 4. Remove explicit version suffix
# Example:
# 2603.08709v1 -> 2603.08709
# 2603.08709v2 -> 2603.08709

df["base_arxiv_id"] = (
    df["clean_arxiv_id"]
    .str.replace(
        r"v\d+$",
        "",
        regex=True
    )
)

print(
    "Unique Base Paper IDs:",
    df["base_arxiv_id"].nunique()
)

print(
    "Duplicate Base Paper IDs:",
    df["base_arxiv_id"].duplicated().sum()
)

version_groups = df[
    df["base_arxiv_id"].duplicated(
        keep=False
    )
].copy()

print(
    "Papers in Repeated Base ID Groups:",
    len(version_groups)
)

# 5. Create candidate canonical IDs
# Modern IDs from 2015 onwards normally
# use five digits after the decimal point.
# Padding is provisional, not verified.

def candidate_canonical_id(value):

    value = str(value).strip()

    match = re.fullmatch(
        r"(\d{4})\.(\d{1,5})",
        value
    )

    if not match:
        return value

    prefix = match.group(1)
    sequence = match.group(2)

    year = 2000 + int(prefix[:2])
    month = int(prefix[2:])

    if year >= 2015 and 1 <= month <= 12:
        sequence = sequence.ljust(5, "0")

    return prefix + "." + sequence


df["candidate_canonical_id"] = (
    df["base_arxiv_id"]
    .apply(candidate_canonical_id)
)

df["candidate_id_changed"] = (
    df["base_arxiv_id"]
    != df["candidate_canonical_id"]
)

print("\nCANDIDATE ID NORMALIZATION")

print(
    "Potentially Truncated IDs:",
    df["candidate_id_changed"].sum()
)

print(
    "Unique Candidate Canonical IDs:",
    df["candidate_canonical_id"].nunique()
)

print(
    "Duplicate Candidate Canonical IDs:",
    df["candidate_canonical_id"]
    .duplicated().sum()
)

id_issues = df[
    df["candidate_id_changed"]
].copy()

print("\nSample Candidate ID Corrections:")

print(
    id_issues[
        [
            "arxiv_id",
            "candidate_canonical_id"
        ]
    ].head(15).to_string(index=False)
)

# 6. Detect candidate ID collisions
id_collisions = df[
    df["candidate_canonical_id"]
    .duplicated(keep=False)
].copy()

print(
    "\nPapers in Candidate ID Collision Groups:",
    len(id_collisions)
)

# 7. Normalize text for duplicate checking
def normalize_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    return text


df["normalized_title"] = (
    df["title"].apply(normalize_text)
)

df["normalized_abstract"] = (
    df["abstract"].apply(normalize_text)
)

print("\nNORMALIZED DUPLICATE ANALYSIS")

print(
    "Duplicate Normalized Titles:",
    df["normalized_title"]
    .duplicated().sum()
)

print(
    "Duplicate Normalized Abstracts:",
    df["normalized_abstract"]
    .duplicated().sum()
)

print(
    "Duplicate Normalized Title and Abstract:",
    df.duplicated(
        subset=[
            "normalized_title",
            "normalized_abstract"
        ]
    ).sum()
)

# 8. Identify duplicate text groups
duplicate_mask = (
    df["normalized_title"]
    .duplicated(keep=False)
    |
    df["normalized_abstract"]
    .duplicated(keep=False)
)

duplicate_papers = df[
    duplicate_mask
].copy()

print(
    "Papers in Duplicate Text Groups:",
    len(duplicate_papers)
)

if not duplicate_papers.empty:

    print("\nDUPLICATE PAPER DETAILS")

    print(
        duplicate_papers[
            [
                "arxiv_id",
                "title",
                "primary_cat",
                "label"
            ]
        ].to_string(index=False)
    )

# 9. Match existing splits to original metadata
# Retain all matching IDs when original
# title, abstract and label are duplicated.

match_columns = [
    "title",
    "abstract",
    "label"
]

metadata_lookup = df[
    match_columns + [
        "arxiv_id",
        "base_arxiv_id",
        "candidate_canonical_id",
        "normalized_title",
        "normalized_abstract",
        "primary_cat",
        "all_cats"
    ]
].copy()


def attach_metadata(split_df, split_name):

    selected = split_df[
        match_columns
    ].copy()

    selected["split_row"] = range(
        len(selected)
    )

    matched = selected.merge(
        metadata_lookup,
        on=match_columns,
        how="left",
        sort=False,
        indicator=True
    )

    unmatched = matched.loc[
        matched["_merge"] != "both",
        "split_row"
    ].nunique()

    match_counts = matched.groupby(
        "split_row"
    )["arxiv_id"].count()

    multiple_matches = (
        match_counts > 1
    ).sum()

    print(f"\n{split_name.upper()} METADATA MATCHING")
    print("Original Split Rows:", len(selected))
    print("Matched Rows:", len(selected) - unmatched)
    print("Unmatched Rows:", unmatched)
    print("Multiple ID Matches:", multiple_matches)

    matched["split"] = split_name

    return matched


train_metadata = attach_metadata(
    train_df,
    "training"
)

test_metadata = attach_metadata(
    test_df,
    "testing"
)

# 10. Check train-test overlap
def check_overlap(column, description):

    train_values = set(
        train_metadata[column].dropna()
    )

    test_values = set(
        test_metadata[column].dropna()
    )

    overlap = train_values.intersection(
        test_values
    )

    print(f"{description}: {len(overlap)}")

    if overlap:

        print(
            "Sample Overlapping Values:",
            list(sorted(overlap))[:5]
        )

    return overlap


print("\nTRAIN-TEST OVERLAP ANALYSIS")

base_overlap = check_overlap(
    "base_arxiv_id",
    "Base Paper ID Overlap"
)

candidate_overlap = check_overlap(
    "candidate_canonical_id",
    "Candidate Canonical ID Overlap"
)

title_overlap = check_overlap(
    "normalized_title",
    "Normalized Title Overlap"
)

abstract_overlap = check_overlap(
    "normalized_abstract",
    "Normalized Abstract Overlap"
)

# 11. Save audit files
id_issues[
    [
        "arxiv_id",
        "base_arxiv_id",
        "candidate_canonical_id",
        "title",
        "label"
    ]
].to_csv(
    "dataset_candidate_id_issues.csv",
    index=False
)

version_groups.to_csv(
    "dataset_preprint_version_groups.csv",
    index=False
)

id_collisions.to_csv(
    "dataset_candidate_id_collisions.csv",
    index=False
)

duplicate_papers.to_csv(
    "dataset_duplicate_text_groups.csv",
    index=False
)

train_metadata.to_csv(
    "dataset_training_metadata.csv",
    index=False
)

test_metadata.to_csv(
    "dataset_testing_metadata.csv",
    index=False
)

# 12. Final summary
print("\n" + "=" * 60)
print("PAPER IDENTITY AUDIT SUMMARY")
print("=" * 60)

print("Original Dataset Modified: NO")
print("Existing Models Modified: NO")
print("Near-Duplicate Detection: NOT YET")

print("\nAll paper identity audit files saved.")
print("PAPER IDENTITY AUDIT COMPLETED.")
