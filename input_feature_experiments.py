
import re
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

print("=" * 60)
print("INPUT FEATURE COMPARISON EXPERIMENTS")
print("STEP 10")
print("=" * 60)

start_time = time.perf_counter()

# 1. Load existing development dataset

train_df = pd.read_csv(
    "specter2_training_aligned.csv"
)

original_train = pd.read_csv(
    "training_data.csv"
)

group_df = pd.read_csv(
    "dataset_paper_groups.csv",
    dtype={"arxiv_id": str}
)

print("\nDATASET INFORMATION")
print("Training Samples:", len(train_df))
print("Original Paper Records:", len(group_df))

# 2. Validate original training alignment

assert len(train_df) == 3200

assert train_df["text"].equals(
    original_train["text"]
)

assert train_df["label"].equals(
    original_train["label"]
)

print("Training Alignment: PASS")

# 3. Attach paper group identifiers

match_columns = [
    "title",
    "abstract",
    "label"
]

group_lookup = group_df[
    match_columns + ["paper_group_id"]
].drop_duplicates()

# Ensure each matching paper belongs
# to only one paper group

assert not group_lookup.duplicated(
    subset=match_columns
).any(), "Conflicting paper group identifiers."

data = train_df.merge(
    group_lookup,
    on=match_columns,
    how="left",
    sort=False,
    validate="many_to_one"
)

assert len(data) == len(train_df)

assert data["paper_group_id"].notna().all()

assert data["text"].equals(
    train_df["text"]
)

assert data["label"].equals(
    train_df["label"]
)

print("Paper Group Matching: PASS")
print(
    "Unique Training Groups:",
    data["paper_group_id"].nunique()
)

# 4. Preprocess input fields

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


data["title_only"] = (
    data["title"].apply(preprocess_text)
)

data["abstract_only"] = (
    data["abstract"].apply(preprocess_text)
)

data["combined"] = (
    data["title"] + " " + data["abstract"]
).apply(preprocess_text)

assert data["combined"].equals(
    data["text"]
), "Combined preprocessing mismatch."

print("Text Preprocessing: PASS")

print("\nCLASS DISTRIBUTION")

print(
    data["label"]
    .value_counts()
    .sort_index()
)

# 5. Define experimental configurations

experiments = {
    "Title Only": "title_only",
    "Abstract Only": "abstract_only",
    "Title + Abstract": "combined"
}

y = data["label"].to_numpy()

groups = data[
    "paper_group_id"
].to_numpy()

# 6. Create identical group-aware folds

cv = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

folds = list(
    cv.split(
        data,
        y,
        groups=groups
    )
)

print("\nCROSS-VALIDATION FOLD VALIDATION")

fold_records = []

for fold_number, (train_idx, val_idx) in enumerate(
    folds,
    start=1
):

    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])

    overlap = train_groups & val_groups

    assert len(overlap) == 0

    assert len(set(y[train_idx])) == 4
    assert len(set(y[val_idx])) == 4

    print(
        f"Fold {fold_number}: "
        f"Train={len(train_idx)}, "
        f"Validation={len(val_idx)}, "
        f"Group Overlap={len(overlap)}"
    )

    for idx in val_idx:

        fold_records.append({
            "sample_index": int(idx),
            "paper_group_id": groups[idx],
            "label": int(y[idx]),
            "validation_fold": fold_number
        })

fold_assignments = pd.DataFrame(
    fold_records
)

assert len(fold_assignments) == len(data)

assert fold_assignments[
    "sample_index"
].is_unique

fold_assignments.to_csv(
    "input_experiment_fold_assignments.csv",
    index=False
)

# 7. Run experiments

results = []

for experiment_name, column in experiments.items():

    print("\n" + "=" * 60)
    print("EXPERIMENT:", experiment_name)
    print("=" * 60)

    X = data[column].to_numpy()

    for fold_number, (train_idx, val_idx) in enumerate(
        folds,
        start=1
    ):

        X_train = X[train_idx]
        X_val = X[val_idx]

        y_train = y[train_idx]
        y_val = y[val_idx]

        # TF-IDF is fitted only on
        # the current training fold.

        model = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=5000,
                    stop_words="english"
                )
            ),
            (
                "svm",
                LinearSVC(
                    C=1.0,
                    random_state=42,
                    max_iter=10000
                )
            )
        ])

        training_start = time.perf_counter()

        model.fit(
            X_train,
            y_train
        )

        training_time = (
            time.perf_counter()
            - training_start
        )

        prediction_start = time.perf_counter()

        predictions = model.predict(
            X_val
        )

        prediction_time = (
            time.perf_counter()
            - prediction_start
        )

        accuracy = accuracy_score(
            y_val,
            predictions
        )

        precision = precision_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        macro_f1 = f1_score(
            y_val,
            predictions,
            average="macro",
            zero_division=0
        )

        feature_dimensions = len(
            model.named_steps[
                "tfidf"
            ].vocabulary_
        )

        results.append({
            "experiment": experiment_name,
            "fold": fold_number,
            "training_samples": len(train_idx),
            "validation_samples": len(val_idx),
            "feature_dimensions": feature_dimensions,
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": macro_f1,
            "training_time_seconds": training_time,
            "prediction_time_seconds": prediction_time
        })

        print(
            f"Fold {fold_number} | "
            f"Accuracy: {accuracy * 100:.2f}% | "
            f"Macro F1: {macro_f1 * 100:.2f}% | "
            f"Training: {training_time:.4f}s"
        )

# 8. Save individual fold results

results_df = pd.DataFrame(results)

results_df.to_csv(
    "input_feature_fold_results.csv",
    index=False
)

# 9. Calculate experiment summary

summary = results_df.groupby(
    "experiment",
    sort=False
).agg(
    mean_accuracy=("accuracy", "mean"),
    std_accuracy=("accuracy", "std"),
    mean_macro_precision=("macro_precision", "mean"),
    mean_macro_recall=("macro_recall", "mean"),
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", "std"),
    mean_feature_dimensions=("feature_dimensions", "mean"),
    mean_training_time=("training_time_seconds", "mean"),
    mean_prediction_time=("prediction_time_seconds", "mean")
).reset_index()

summary.to_csv(
    "input_feature_experiment_summary.csv",
    index=False
)

# 10. Display final comparison

print("\n" + "=" * 60)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 60)

for row in summary.itertuples(index=False):

    print(f"\nInput Configuration: {row.experiment}")

    print(
        f"Mean Accuracy: "
        f"{row.mean_accuracy * 100:.2f}%"
    )

    print(
        f"Mean Macro Precision: "
        f"{row.mean_macro_precision * 100:.2f}%"
    )

    print(
        f"Mean Macro Recall: "
        f"{row.mean_macro_recall * 100:.2f}%"
    )

    print(
        f"Mean Macro F1: "
        f"{row.mean_macro_f1 * 100:.2f}%"
    )

    print(
        f"Macro F1 Std Dev: "
        f"{row.std_macro_f1:.4f}"
    )

    print(
        f"Mean Feature Dimensions: "
        f"{row.mean_feature_dimensions:.0f}"
    )

    print(
        f"Mean Training Time: "
        f"{row.mean_training_time:.4f}s"
    )

    print(
        f"Mean Prediction Time: "
        f"{row.mean_prediction_time:.4f}s"
    )

# 11. Identify best input configuration

best = summary.loc[
    summary["mean_macro_f1"].idxmax()
]

print("\nBEST INPUT CONFIGURATION")

print("Configuration:", best["experiment"])

print(
    f"Mean Macro F1: "
    f"{best['mean_macro_f1'] * 100:.2f}%"
)

# 12. Calculate performance differences

scores = summary.set_index(
    "experiment"
)["mean_macro_f1"]

combined_vs_title = (
    scores["Title + Abstract"]
    - scores["Title Only"]
) * 100

combined_vs_abstract = (
    scores["Title + Abstract"]
    - scores["Abstract Only"]
) * 100

print("\nPERFORMANCE DIFFERENCES")

print(
    f"Combined vs Title Only: "
    f"{combined_vs_title:+.2f} percentage points"
)

print(
    f"Combined vs Abstract Only: "
    f"{combined_vs_abstract:+.2f} percentage points"
)

# 13. Generate comparison graph

x = np.arange(len(summary))
width = 0.35

fig, ax = plt.subplots(
    figsize=(10, 6)
)

accuracy_bars = ax.bar(
    x - width / 2,
    summary["mean_accuracy"] * 100,
    width,
    label="Accuracy",
    yerr=summary["std_accuracy"] * 100,
    capsize=4
)

f1_bars = ax.bar(
    x + width / 2,
    summary["mean_macro_f1"] * 100,
    width,
    label="Macro F1",
    yerr=summary["std_macro_f1"] * 100,
    capsize=4
)

ax.bar_label(
    accuracy_bars,
    fmt="%.2f",
    padding=8
)

ax.bar_label(
    f1_bars,
    fmt="%.2f",
    padding=8
)

ax.set_title(
    "Input Feature Comparison Using TF-IDF and Linear SVM"
)

ax.set_xlabel("Input Configuration")
ax.set_ylabel("Mean Performance (%)")

ax.set_xticks(x)

ax.set_xticklabels(
    summary["experiment"]
)

ax.set_ylim(0, 110)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    "input_feature_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 14. Final summary

total_time = (
    time.perf_counter() - start_time
)

print("\n" + "=" * 60)
print("EXPERIMENT SUMMARY")
print("=" * 60)

print("Total Configurations:", len(experiments))
print("Cross-Validation Folds:", len(folds))
print("Total Training Runs:", len(results_df))
print("Group Leakage Across Folds: NONE DETECTED")
print("TF-IDF Fitted Inside Training Folds: YES")
print("Existing Test Set Used: NO")
print("Fresh Evaluation Pool Used: NO")
print("Existing Models Modified: NO")

print(
    f"Total Execution Time: "
    f"{total_time:.2f} seconds"
)

print("\nAll experimental results saved.")
print("INPUT FEATURE EXPERIMENTS COMPLETED.")
