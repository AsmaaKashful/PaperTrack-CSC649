
import re
import json
import hashlib
import pandas as pd

from pathlib import Path

print("=" * 60)
print("FRESH GROUP-AWARE TESTING DATASET")
print("STEP 12.1")
print("=" * 60)

# 1. Configuration

RANDOM_STATE = 42
SAMPLES_PER_CLASS = 200

TRACK_NAMES = {
    0: "Algorithms",
    1: "NLP and Artificial Intelligence",
    2: "Systems and Infrastructure",
    3: "Computer Vision"
}

# Prevent accidental replacement of
# the locked final testing dataset.

output_files = [
    "final_testing_data.csv",
    "final_testing_aligned.csv",
    "final_testing_metadata.csv",
    "final_testing_dataset_summary.csv",
    "final_experiment_config.json"
]

for filename in output_files:

    if Path(filename).exists():

        raise FileExistsError(
            f"{filename} already exists. "
            "Do not resample the final test set."
        )

# 2. Load existing datasets

group_df = pd.read_csv(
    "dataset_paper_groups.csv",
    dtype={"arxiv_id": str}
)

fresh_pool = pd.read_csv(
    "dataset_fresh_evaluation_pool.csv",
    dtype={"arxiv_id": str}
)

train_df = pd.read_csv(
    "training_data.csv"
)

old_test_df = pd.read_csv(
    "testing_data.csv"
)

aligned_train = pd.read_csv(
    "specter2_training_aligned.csv"
)

with open(
    "hybrid_best_configuration_v2.json",
    "r"
) as file:

    best_configs = json.load(file)

print("\nDATASET INFORMATION")
print("Original Records:", len(group_df))
print("Training Samples:", len(train_df))
print("Original Testing Samples:", len(old_test_df))
print("Fresh Evaluation Pool:", len(fresh_pool))

assert len(group_df) == 20000
assert len(train_df) == 3200
assert len(old_test_df) == 800
assert len(fresh_pool) == 15996

assert aligned_train["text"].equals(
    train_df["text"]
)

assert aligned_train["label"].equals(
    train_df["label"]
)

# 3. Validate fresh evaluation pool

required_columns = [
    "arxiv_id",
    "title",
    "abstract",
    "label",
    "paper_group_id",
    "split"
]

assert not fresh_pool[
    required_columns
].isna().any().any()

assert fresh_pool["arxiv_id"].is_unique

assert fresh_pool["split"].eq(
    "unused"
).all()

assert set(fresh_pool["label"]) == {
    0, 1, 2, 3
}

# Check pool metadata against master grouping file.

check_columns = [
    "arxiv_id",
    "title",
    "abstract",
    "label",
    "paper_group_id",
    "split"
]

pool_check = fresh_pool[
    check_columns
].merge(
    group_df[check_columns],
    on=check_columns,
    how="left",
    indicator=True,
    validate="one_to_one"
)

assert pool_check["_merge"].eq(
    "both"
).all()

print("Fresh Pool Validation: PASS")

# 4. Identify previously used groups

train_groups = set(
    group_df.loc[
        group_df["split"].isin(
            ["training", "both"]
        ),
        "paper_group_id"
    ]
)

old_test_groups = set(
    group_df.loc[
        group_df["split"].isin(
            ["testing", "both"]
        ),
        "paper_group_id"
    ]
)

used_groups = (
    train_groups | old_test_groups
)

pool_groups = set(
    fresh_pool["paper_group_id"]
)

assert not (
    pool_groups & used_groups
)

print("Previously Used Groups:", len(used_groups))
print("Fresh Pool Group Overlap: 0")

# 5. Exclude groups with conflicting labels

group_label_counts = (
    group_df.groupby(
        "paper_group_id"
    )["label"].nunique()
)

mixed_groups = set(
    group_label_counts[
        group_label_counts > 1
    ].index
)

eligible = fresh_pool[
    ~fresh_pool["paper_group_id"].isin(
        mixed_groups
    )
].copy()

print(
    "Conflicting Label Groups:",
    len(mixed_groups)
)

# 6. Select one representative per group
# Random selection is reproducible.

eligible = eligible.sample(
    frac=1,
    random_state=RANDOM_STATE
)

unique_pool = eligible.drop_duplicates(
    subset="paper_group_id",
    keep="first"
).copy()

assert unique_pool[
    "paper_group_id"
].is_unique

print("\nGROUP-AWARE SAMPLING")
print("Eligible Records:", len(eligible))
print("Unique Eligible Groups:", len(unique_pool))

print("\nAvailable Groups by Label:")

print(
    unique_pool["label"]
    .value_counts()
    .sort_index()
)

# 7. Select 200 papers per class

selected_parts = []

for label in TRACK_NAMES:

    class_pool = unique_pool[
        unique_pool["label"] == label
    ]

    assert len(class_pool) >= SAMPLES_PER_CLASS

    selected = class_pool.sample(
        n=SAMPLES_PER_CLASS,
        random_state=RANDOM_STATE
    )

    selected_parts.append(selected)

final_test = pd.concat(
    selected_parts,
    ignore_index=True
)

# Shuffle final testing row order.

final_test = final_test.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

assert len(final_test) == 800

assert final_test[
    "paper_group_id"
].is_unique

assert final_test[
    "arxiv_id"
].is_unique

print("\nFINAL TESTING DISTRIBUTION")

for label, name in TRACK_NAMES.items():

    count = (
        final_test["label"] == label
    ).sum()

    assert count == SAMPLES_PER_CLASS

    print(f"{name}: {count}")

# 8. Apply existing text preprocessing

def preprocess_text(text):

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


final_test["text"] = (
    final_test["title"]
    + " "
    + final_test["abstract"]
).apply(preprocess_text)

assert final_test["text"].str.len().gt(0).all()

assert final_test["text"].is_unique

print("\nText Preprocessing: PASS")

# 9. Final leakage validation

final_groups = set(
    final_test["paper_group_id"]
)

train_group_overlap = (
    final_groups & train_groups
)

old_test_group_overlap = (
    final_groups & old_test_groups
)

train_text_overlap = (
    set(final_test["text"])
    & set(train_df["text"])
)

old_test_text_overlap = (
    set(final_test["text"])
    & set(old_test_df["text"])
)

print("\nFINAL LEAKAGE VALIDATION")

print(
    "Training Group Overlap:",
    len(train_group_overlap)
)

print(
    "Original Testing Group Overlap:",
    len(old_test_group_overlap)
)

print(
    "Training Text Overlap:",
    len(train_text_overlap)
)

print(
    "Original Testing Text Overlap:",
    len(old_test_text_overlap)
)

assert not train_group_overlap
assert not old_test_group_overlap
assert not train_text_overlap
assert not old_test_text_overlap

print("Final Testing Leakage Validation: PASS")

# 10. Save final testing datasets

final_test[
    ["text", "label"]
].to_csv(
    "final_testing_data.csv",
    index=False
)

final_test[
    ["text", "label", "title", "abstract"]
].to_csv(
    "final_testing_aligned.csv",
    index=False
)

final_test[
    [
        "arxiv_id",
        "title",
        "abstract",
        "primary_cat",
        "all_cats",
        "label",
        "paper_group_id",
        "group_size"
    ]
].to_csv(
    "final_testing_metadata.csv",
    index=False
)

# 11. Save dataset summary

summary_records = []

for label, name in TRACK_NAMES.items():

    summary_records.append({
        "label": label,
        "track_name": name,
        "training_samples": int(
            (train_df["label"] == label).sum()
        ),
        "fresh_testing_samples": int(
            (final_test["label"] == label).sum()
        ),
        "random_state": RANDOM_STATE
    })

pd.DataFrame(
    summary_records
).to_csv(
    "final_testing_dataset_summary.csv",
    index=False
)

# 12. Generate dataset fingerprints

def file_sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


# 13. Lock final experimental configuration
# All model parameters are selected before
# evaluating the fresh testing dataset.

experiment_config = {
    "random_state": RANDOM_STATE,
    "training_samples": len(train_df),
    "testing_samples": len(final_test),
    "testing_samples_per_class": SAMPLES_PER_CLASS,
    "input_configuration": "Title + Abstract",
    "tfidf": {
        "max_features": 5000,
        "stop_words": "english",
        "dtype": "float32",
        "norm": "l2"
    },
    "specter2": {
        "base_model": "allenai/specter2_base",
        "adapter": "allenai/specter2_classification",
        "embedding_dimensions": 768,
        "max_length": 512
    },
    "models": {
        "naive_bayes": {
            "alpha": 1.0
        },
        "logistic_regression": {
            "C": 1.0,
            "max_iter": 1000,
            "random_state": RANDOM_STATE
        },
        "tfidf_svm":
            best_configs["best_lexical"],
        "specter2_svm":
            best_configs["best_semantic"],
        "hybrid_svm":
            best_configs["best_hybrid"]
    },
    "svm_max_iter": 20000,
    "normalization": "Separate L2 and final L2",
    "primary_evaluation_metric": "Macro F1",
    "training_data_sha256":
        file_sha256("training_data.csv"),
    "final_testing_data_sha256":
        file_sha256("final_testing_data.csv"),
    "final_testing_aligned_sha256":
        file_sha256("final_testing_aligned.csv"),
    "final_testing_metadata_sha256":
        file_sha256("final_testing_metadata.csv")
}

with open(
    "final_experiment_config.json",
    "w"
) as file:

    json.dump(
        experiment_config,
        file,
        indent=4
    )

# 14. Display locked configurations

print("\nLOCKED MODEL CONFIGURATIONS")

for name, config in experiment_config[
    "models"
].items():

    print(f"\n{name}")

    print(
        json.dumps(
            config,
            indent=4
        )
    )

# 15. Final summary

print("\n" + "=" * 60)
print("FRESH TESTING DATASET SUMMARY")
print("=" * 60)

print("Final Training Samples:", len(train_df))
print("Fresh Testing Samples:", len(final_test))
print("Unique Testing Groups:", len(final_groups))
print("Testing Samples per Class:", SAMPLES_PER_CLASS)
print("Random State:", RANDOM_STATE)
print("Detected Group Leakage: NONE")
print("Detected Exact Text Leakage: NONE")
print("Final Experiment Configuration: LOCKED")
print("Existing Dataset Files Modified: NO")
print("Existing Models Modified: NO")
print("Final Model Evaluation: NOT YET")

print("\nAll fresh testing dataset files saved.")
print("FRESH TESTING DATASET COMPLETED.")
