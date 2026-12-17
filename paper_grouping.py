
import re
import pandas as pd
from collections import defaultdict

print("=" * 60)
print("PAPER IDENTITY GROUPING")
print("STEP 9.5")
print("=" * 60)

# 1. Load datasets and previous audit results

df = pd.read_parquet(
    "train-00000-of-00001.parquet"
).reset_index(drop=True)

pairs = pd.read_csv(
    "dataset_near_duplicate_pairs.csv",
    dtype={
        "arxiv_id_a": str,
        "arxiv_id_b": str
    }
)

train_metadata = pd.read_csv(
    "dataset_training_metadata.csv",
    dtype={"arxiv_id": str}
)

test_metadata = pd.read_csv(
    "dataset_testing_metadata.csv",
    dtype={"arxiv_id": str}
)

print("\nDATASET INFORMATION")
print("Original Papers:", len(df))
print("Near-Duplicate Candidate Pairs:", len(pairs))

# 2. Normalize identifiers and text

df["arxiv_id"] = (
    df["arxiv_id"].astype(str).str.strip()
)

df["base_arxiv_id"] = (
    df["arxiv_id"]
    .str.replace(r"v\d+$", "", regex=True)
)


def candidate_canonical_id(value):

    match = re.fullmatch(
        r"(\d{4})\.(\d{1,5})",
        value
    )

    if not match:
        return value

    prefix, sequence = match.groups()

    if (
        int(prefix[:2]) >= 15
        and 1 <= int(prefix[2:]) <= 12
    ):
        sequence = sequence.ljust(5, "0")

    return prefix + "." + sequence


df["candidate_canonical_id"] = (
    df["base_arxiv_id"]
    .apply(candidate_canonical_id)
)


def normalize_text(text):

    text = str(text).lower()

    text = re.sub(
        r"[^a-z0-9\s]",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


df["normalized_title"] = (
    df["title"].apply(normalize_text)
)

df["normalized_abstract"] = (
    df["abstract"].apply(normalize_text)
)

# 3. Initialize Union-Find

parent = list(range(len(df)))
rank = [0] * len(df)


def find(x):

    while parent[x] != x:

        parent[x] = parent[parent[x]]
        x = parent[x]

    return x


def union(a, b):

    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return False

    if rank[root_a] < rank[root_b]:

        parent[root_a] = root_b

    elif rank[root_a] > rank[root_b]:

        parent[root_b] = root_a

    else:

        parent[root_b] = root_a
        rank[root_a] += 1

    return True


# 4. Group records with matching metadata

def group_by_column(column):

    first_seen = {}
    merged = 0

    for i, value in enumerate(df[column]):

        if pd.isna(value) or not value:
            continue

        if value in first_seen:

            merged += int(
                union(i, first_seen[value])
            )

        else:

            first_seen[value] = i

    return merged


print("\nGROUPING EXACT MATCHES")

for column in [
    "base_arxiv_id",
    "candidate_canonical_id",
    "normalized_title",
    "normalized_abstract"
]:

    merged = group_by_column(column)

    print(f"{column}: {merged} new merges")

# 5. Group candidate near-duplicates
# Verify row indices and IDs before grouping.

near_duplicate_merges = 0

for pair in pairs.itertuples(index=False):

    a = int(pair.row_a)
    b = int(pair.row_b)

    assert 0 <= a < len(df)
    assert 0 <= b < len(df)

    assert (
        df.at[a, "arxiv_id"]
        == str(pair.arxiv_id_a).strip()
    )

    assert (
        df.at[b, "arxiv_id"]
        == str(pair.arxiv_id_b).strip()
    )

    near_duplicate_merges += int(
        union(a, b)
    )

print(
    "Near-Duplicate New Merges:",
    near_duplicate_merges
)

# 6. Generate stable group identifiers

members = defaultdict(list)

for i in range(len(df)):
    members[find(i)].append(i)

group_lookup = {}

for group_members in members.values():

    group_id = f"G{min(group_members):05d}"

    for i in group_members:
        group_lookup[i] = group_id

df["paper_group_id"] = [
    group_lookup[i]
    for i in range(len(df))
]

group_sizes = (
    df.groupby("paper_group_id").size()
)

df["group_size"] = (
    df["paper_group_id"].map(group_sizes)
)

print("\nPAPER GROUPING RESULTS")

print(
    "Total Unique Groups:",
    len(group_sizes)
)

print(
    "Singleton Groups:",
    (group_sizes == 1).sum()
)

print(
    "Multi-Paper Groups:",
    (group_sizes > 1).sum()
)

print(
    "Papers in Multi-Paper Groups:",
    (df["group_size"] > 1).sum()
)

print(
    "Largest Group Size:",
    group_sizes.max()
)

# 7. Identify dataset membership

train_ids = set(
    train_metadata["arxiv_id"]
    .dropna()
    .str.strip()
)

test_ids = set(
    test_metadata["arxiv_id"]
    .dropna()
    .str.strip()
)


def identify_split(arxiv_id):

    if (
        arxiv_id in train_ids
        and arxiv_id in test_ids
    ):
        return "both"

    if arxiv_id in train_ids:
        return "training"

    if arxiv_id in test_ids:
        return "testing"

    return "unused"


df["split"] = df["arxiv_id"].apply(
    identify_split
)

# 8. Validate group-level leakage

train_groups = set(
    df.loc[
        df["split"].isin(["training", "both"]),
        "paper_group_id"
    ]
)

test_groups = set(
    df.loc[
        df["split"].isin(["testing", "both"]),
        "paper_group_id"
    ]
)

unused_groups = set(
    df.loc[
        df["split"] == "unused",
        "paper_group_id"
    ]
)

train_test_overlap = (
    train_groups & test_groups
)

train_unused_overlap = (
    train_groups & unused_groups
)

test_unused_overlap = (
    test_groups & unused_groups
)

print("\nGROUP-LEVEL LEAKAGE VALIDATION")

print(
    "Training-Testing Group Overlap:",
    len(train_test_overlap)
)

print(
    "Training-Unused Group Overlap:",
    len(train_unused_overlap)
)

print(
    "Testing-Unused Group Overlap:",
    len(test_unused_overlap)
)

# 9. Check groups containing different labels

group_label_counts = (
    df.groupby("paper_group_id")["label"]
    .nunique()
)

mixed_label_groups = set(
    group_label_counts[
        group_label_counts > 1
    ].index
)

print(
    "Groups with Different Labels:",
    len(mixed_label_groups)
)

# 10. Identify fresh evaluation candidates
# Exclude every group previously used
# in training or testing.

used_groups = train_groups | test_groups

fresh_pool = df[
    (df["split"] == "unused")
    &
    (~df["paper_group_id"].isin(used_groups))
].copy()

excluded_unused = df[
    (df["split"] == "unused")
    &
    (df["paper_group_id"].isin(used_groups))
].copy()

print("\nFRESH EVALUATION POOL")

print(
    "Original Unused Records:",
    (df["split"] == "unused").sum()
)

print(
    "Excluded Related Records:",
    len(excluded_unused)
)

print(
    "Eligible Unused Records:",
    len(fresh_pool)
)

print("\nEligible Records by Label:")

print(
    fresh_pool["label"]
    .value_counts()
    .sort_index()
)

# 11. Save grouping results

output_columns = [
    "arxiv_id",
    "title",
    "abstract",
    "primary_cat",
    "all_cats",
    "label",
    "paper_group_id",
    "group_size",
    "split"
]

df[output_columns].to_csv(
    "dataset_paper_groups.csv",
    index=False
)

df.loc[
    df["group_size"] > 1,
    output_columns
].sort_values(
    "paper_group_id"
).to_csv(
    "dataset_multi_paper_groups.csv",
    index=False
)

df.loc[
    df["paper_group_id"].isin(
        train_test_overlap
    ),
    output_columns
].to_csv(
    "dataset_group_leakage.csv",
    index=False
)

fresh_pool[output_columns].to_csv(
    "dataset_fresh_evaluation_pool.csv",
    index=False
)

excluded_unused[output_columns].to_csv(
    "dataset_excluded_related_papers.csv",
    index=False
)

# 12. Save audit summary

summary = pd.DataFrame([{
    "total_papers": len(df),
    "total_groups": len(group_sizes),
    "singleton_groups": int(
        (group_sizes == 1).sum()
    ),
    "multi_paper_groups": int(
        (group_sizes > 1).sum()
    ),
    "largest_group_size": int(
        group_sizes.max()
    ),
    "train_test_group_overlap": len(
        train_test_overlap
    ),
    "train_unused_group_overlap": len(
        train_unused_overlap
    ),
    "test_unused_group_overlap": len(
        test_unused_overlap
    ),
    "mixed_label_groups": len(
        mixed_label_groups
    ),
    "excluded_unused_records": len(
        excluded_unused
    ),
    "fresh_evaluation_pool_size": len(
        fresh_pool
    )
}])

summary.to_csv(
    "dataset_grouping_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL GROUPING VALIDATION")
print("=" * 60)

if not train_test_overlap:

    print("Existing Split Group Overlap: PASS")

else:

    print("Existing Split Group Overlap: FAIL")

print("Original Dataset Modified: NO")
print("Existing Models Modified: NO")
print("Fresh Test Set Created: NOT YET")
print("All grouping audit files saved.")

print("\nPAPER GROUPING COMPLETED.")
