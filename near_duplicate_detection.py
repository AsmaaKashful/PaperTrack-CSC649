
import re
import time
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

print("=" * 60)
print("NEAR-DUPLICATE DETECTION")
print("STEP 9.4")
print("=" * 60)

start_time = time.perf_counter()

# 1. Configuration
SIMILARITY_THRESHOLD = 0.85
BATCH_SIZE = 100

# 2. Load original dataset
df = pd.read_parquet(
    "train-00000-of-00001.parquet"
).reset_index(drop=True)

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
print("Similarity Threshold:", SIMILARITY_THRESHOLD)
print("Batch Size:", BATCH_SIZE)

# 3. Identify existing dataset membership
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

df["arxiv_id"] = (
    df["arxiv_id"].astype(str).str.strip()
)


def identify_split(arxiv_id):

    in_train = arxiv_id in train_ids
    in_test = arxiv_id in test_ids

    if in_train and in_test:
        return "both"

    if in_train:
        return "training"

    if in_test:
        return "testing"

    return "unused"


df["split"] = df["arxiv_id"].apply(
    identify_split
)

print("\nDATASET MEMBERSHIP")

print(
    df["split"].value_counts().to_string()
)

# 4. Normalize abstracts for audit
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


df["normalized_abstract"] = (
    df["abstract"].apply(normalize_text)
)

# 5. Generate character-level TF-IDF
# This vectorizer is for duplicate auditing only.
# It is NOT used to train the classifier.

print("\nGENERATING AUDIT FEATURES...")

vectorizer = TfidfVectorizer(
    analyzer="char",
    ngram_range=(3, 5),
    min_df=2,
    max_features=50000,
    dtype=np.float32,
    norm="l2"
)

feature_start = time.perf_counter()

X = vectorizer.fit_transform(
    df["normalized_abstract"]
).tocsr()

feature_time = (
    time.perf_counter() - feature_start
)

print("Feature Matrix Shape:", X.shape)

print(
    f"Feature Extraction Time: "
    f"{feature_time:.2f} seconds"
)

# 6. Prepare transpose for similarity
X_transpose = X.T.tocsc()

# 7. Search candidate near-duplicate pairs
# Since TF-IDF rows are L2-normalized,
# their dot product equals cosine similarity.
# Process in batches to limit memory usage.

print("\nSEARCHING NEAR-DUPLICATE PAIRS...")

records = []

search_start = time.perf_counter()

for start in tqdm(
    range(0, len(df), BATCH_SIZE),
    desc="Similarity Search"
):

    end = min(
        start + BATCH_SIZE,
        len(df)
    )

    similarities = (
        X[start:end] @ X_transpose
    ).tocoo()

    # Retain only scores above threshold
    mask = (
        similarities.data
        >= SIMILARITY_THRESHOLD
    )

    rows = similarities.row[mask] + start
    cols = similarities.col[mask]
    scores = similarities.data[mask]

    for i, j, score in zip(
        rows, cols, scores
    ):

        # Skip self-comparison and
        # repeated symmetric pairs
        if i >= j:
            continue

        paper_a = df.iloc[i]
        paper_b = df.iloc[j]

        split_a = paper_a["split"]
        split_b = paper_b["split"]

        cross_split = (
            (
                split_a in ["training", "both"]
                and
                split_b in ["testing", "both"]
            )
            or
            (
                split_b in ["training", "both"]
                and
                split_a in ["testing", "both"]
            )
        )

        records.append({
            "row_a": int(i),
            "row_b": int(j),
            "arxiv_id_a": paper_a["arxiv_id"],
            "arxiv_id_b": paper_b["arxiv_id"],
            "title_a": paper_a["title"],
            "title_b": paper_b["title"],
            "label_a": int(paper_a["label"]),
            "label_b": int(paper_b["label"]),
            "split_a": split_a,
            "split_b": split_b,
            "cosine_similarity": float(
                np.clip(score, 0, 1)
            ),
            "same_label": (
                paper_a["label"]
                == paper_b["label"]
            ),
            "cross_train_test": cross_split
        })

search_time = (
    time.perf_counter() - search_start
)

# 8. Build result dataframe
columns = [
    "row_a",
    "row_b",
    "arxiv_id_a",
    "arxiv_id_b",
    "title_a",
    "title_b",
    "label_a",
    "label_b",
    "split_a",
    "split_b",
    "cosine_similarity",
    "same_label",
    "cross_train_test"
]

results = pd.DataFrame(
    records,
    columns=columns
)

results = results.sort_values(
    "cosine_similarity",
    ascending=False
).reset_index(drop=True)

# 9. Identify cross-split candidates
cross_split_results = results[
    results["cross_train_test"] == True
].copy()

different_label_results = results[
    results["same_label"] == False
].copy()

# 10. Similarity distribution
print("\nNEAR-DUPLICATE ANALYSIS")

print(
    "Total Candidate Pairs:",
    len(results)
)

print(
    "Similarity >= 0.95:",
    (results["cosine_similarity"] >= 0.95).sum()
)

print(
    "Similarity 0.90 - 0.95:",
    (
        (results["cosine_similarity"] >= 0.90)
        &
        (results["cosine_similarity"] < 0.95)
    ).sum()
)

print(
    "Similarity 0.85 - 0.90:",
    (
        (results["cosine_similarity"] >= 0.85)
        &
        (results["cosine_similarity"] < 0.90)
    ).sum()
)

print(
    "Pairs with Different Labels:",
    len(different_label_results)
)

print(
    "Cross Train-Test Candidate Pairs:",
    len(cross_split_results)
)

# 11. Display highest similarity pairs
if not results.empty:

    print("\nTOP 15 CANDIDATE PAIRS")

    print(
        results[
            [
                "arxiv_id_a",
                "arxiv_id_b",
                "cosine_similarity",
                "split_a",
                "split_b",
                "same_label"
            ]
        ].head(15).to_string(index=False)
    )

# 12. Display possible train-test leakage
if not cross_split_results.empty:

    print("\nPOTENTIAL TRAIN-TEST LEAKAGE")

    print(
        cross_split_results[
            [
                "title_a",
                "title_b",
                "cosine_similarity",
                "label_a",
                "label_b"
            ]
        ].to_string(index=False)
    )

else:

    print(
        "\nNo cross train-test pairs detected "
        "at the selected similarity threshold."
    )

# 13. Save results
results.to_csv(
    "dataset_near_duplicate_pairs.csv",
    index=False
)

cross_split_results.to_csv(
    "dataset_cross_split_near_duplicates.csv",
    index=False
)

different_label_results.to_csv(
    "dataset_near_duplicates_different_labels.csv",
    index=False
)

# 14. Save audit summary
total_time = (
    time.perf_counter() - start_time
)

summary = pd.DataFrame([{
    "total_papers": len(df),
    "similarity_threshold": SIMILARITY_THRESHOLD,
    "candidate_pairs": len(results),
    "cross_train_test_pairs": len(cross_split_results),
    "different_label_pairs": len(different_label_results),
    "feature_dimensions": X.shape[1],
    "feature_extraction_seconds": feature_time,
    "similarity_search_seconds": search_time,
    "total_execution_seconds": total_time
}])

summary.to_csv(
    "dataset_near_duplicate_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("NEAR-DUPLICATE DETECTION SUMMARY")
print("=" * 60)

print(
    f"Similarity Search Time: "
    f"{search_time:.2f} seconds"
)

print(
    f"Total Execution Time: "
    f"{total_time:.2f} seconds"
)

print("Original Dataset Modified: NO")
print("Existing Models Modified: NO")
print("Candidate Pairs Require Review: YES")

print("\nAll near-duplicate audit files saved.")
print("NEAR-DUPLICATE DETECTION COMPLETED.")
