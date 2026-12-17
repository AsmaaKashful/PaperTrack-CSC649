
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.stats import binomtest

print("=" * 60)
print("FINAL COMPARATIVE AND ERROR ANALYSIS")
print("STEP 12.5")
print("=" * 60)

# 1. Verify evaluation file integrity

with open(
    "final_evaluation_manifest.json", "r"
) as file:
    manifest = json.load(file)


def file_sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


for filename, expected_hash in manifest[
    "evaluation_files"
].items():

    assert file_sha256(filename) == expected_hash

    print(f"{filename}: PASS")

assert file_sha256(
    "final_testing_data.csv"
) == manifest["final_testing_data_sha256"]

assert file_sha256(
    "final_experiment_config.json"
) == manifest["final_experiment_config_sha256"]

print("Evaluation Integrity: PASS")

# 2. Load final evaluation results

results = pd.read_csv(
    "final_model_performance.csv"
)

per_track = pd.read_csv(
    "final_per_track_results.csv"
)

predictions = pd.read_csv(
    "final_all_model_predictions.csv",
    dtype={"arxiv_id": str}
)

with open(
    "final_confusion_matrices.json", "r"
) as file:
    confusion_matrices = json.load(file)

assert len(results) == 5
assert len(per_track) == 20
assert len(predictions) == 800

assert predictions[
    "paper_group_id"
].is_unique

TRACK_NAMES = [
    "Algorithms",
    "NLP and Artificial Intelligence",
    "Systems and Infrastructure",
    "Computer Vision"
]

MODEL_ORDER = [
    "naive_bayes",
    "logistic_regression",
    "tfidf_svm",
    "specter2_svm",
    "hybrid_svm"
]

SHORT_NAMES = [
    "Naive Bayes",
    "Logistic Regression",
    "TF-IDF + SVM",
    "SPECTER2 + SVM",
    "Hybrid + SVM"
]

indexed = results.set_index(
    "model_key"
).loc[MODEL_ORDER]

hybrid = indexed.loc["hybrid_svm"]

print("\nFinal Models:", len(results))
print("Testing Papers:", len(predictions))
print("Result Loading: PASS")

# 3. Validate saved predictions

for key in MODEL_ORDER:

    actual = predictions[
        "actual_label"
    ].to_numpy()

    predicted = predictions[
        f"{key}_predicted_label"
    ].to_numpy()

    correct = actual == predicted

    assert correct.sum() == indexed.loc[
        key,
        "correct_predictions"
    ]

    assert np.isclose(
        correct.mean(),
        indexed.loc[key, "accuracy"]
    )

print("Prediction Consistency: PASS")

# 4. Final model performance graph

print("\nGENERATING PERFORMANCE GRAPHS")

metrics = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

metric_names = [
    "Accuracy",
    "Macro Precision",
    "Macro Recall",
    "Macro F1"
]

x = np.arange(len(MODEL_ORDER))

width = 0.19

fig, ax = plt.subplots(
    figsize=(13, 7)
)

for i, metric in enumerate(metrics):

    values = indexed[metric].to_numpy() * 100

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=metric_names[i]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=3,
        fontsize=8,
        rotation=90
    )

ax.set_title(
    "Final Model Performance Comparison"
)

ax.set_ylabel("Performance (%)")

ax.set_xticks(x)

ax.set_xticklabels(
    SHORT_NAMES,
    rotation=15,
    ha="right"
)

ax.set_ylim(0, 110)

ax.legend(
    loc="lower center",
    ncol=4
)

ax.grid(
    axis="y",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(
    "final_performance_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 5. Feature ablation graph

ablation_keys = [
    "tfidf_svm",
    "specter2_svm",
    "hybrid_svm"
]

ablation_names = [
    "Lexical Only\nTF-IDF",
    "Semantic Only\nSPECTER2",
    "Optimized Hybrid\nTF-IDF + SPECTER2"
]

ablation = indexed.loc[
    ablation_keys
]

fig, ax = plt.subplots(
    figsize=(9, 6)
)

bars = ax.bar(
    ablation_names,
    ablation["macro_f1"] * 100,
    color=[
        "#64748b",
        "#3b82f6",
        "#16a34a"
    ],
    width=0.6
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=5
)

ax.set_title(
    "Feature Ablation Study"
)

ax.set_ylabel("Macro F1-score (%)")

ax.set_ylim(0, 105)

ax.grid(
    axis="y",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(
    "final_ablation_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 6. Per-track F1-score comparison

track_pivot = per_track.pivot(
    index="track",
    columns="model_key",
    values="f1_score"
)

track_pivot = track_pivot.loc[
    TRACK_NAMES,
    MODEL_ORDER
]

track_pivot.to_csv(
    "final_per_track_f1_comparison.csv"
)

fig, ax = plt.subplots(
    figsize=(13, 7)
)

x = np.arange(len(TRACK_NAMES))

width = 0.16

for i, key in enumerate(MODEL_ORDER):

    ax.bar(
        x + (i - 2) * width,
        track_pivot[key] * 100,
        width,
        label=SHORT_NAMES[i]
    )

ax.set_xticks(x)

ax.set_xticklabels([
    "Algorithms",
    "NLP and AI",
    "Systems and\nInfrastructure",
    "Computer Vision"
])

ax.set_ylabel("F1-score (%)")

ax.set_title(
    "Per-track F1-score Comparison"
)

ax.set_ylim(0, 105)

ax.legend(
    loc="lower center",
    ncol=3
)

ax.grid(
    axis="y",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(
    "final_per_track_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 7. Improvement and error reduction

print("\n" + "=" * 60)
print("PROPOSED MODEL IMPROVEMENT")
print("=" * 60)

improvement_records = []

for key in MODEL_ORDER[:-1]:

    baseline = indexed.loc[key]

    accuracy_gain = (
        hybrid["accuracy"]
        - baseline["accuracy"]
    ) * 100

    f1_gain = (
        hybrid["macro_f1"]
        - baseline["macro_f1"]
    ) * 100

    errors_removed = int(
        baseline["incorrect_predictions"]
        - hybrid["incorrect_predictions"]
    )

    error_reduction = (
        errors_removed
        / baseline["incorrect_predictions"]
        * 100
    )

    improvement_records.append({
        "baseline": baseline["model"],
        "accuracy_gain_pp": accuracy_gain,
        "macro_f1_gain_pp": f1_gain,
        "net_errors_reduced": errors_removed,
        "relative_error_reduction_percent":
            error_reduction
    })

    print("\nBaseline:", baseline["model"])

    print(
        f"Accuracy Gain: "
        f"{accuracy_gain:+.4f} pp"
    )

    print(
        f"Macro F1 Gain: "
        f"{f1_gain:+.4f} pp"
    )

    print(
        "Net Errors Reduced:",
        errors_removed
    )

    print(
        f"Relative Error Reduction: "
        f"{error_reduction:.2f}%"
    )

pd.DataFrame(
    improvement_records
).to_csv(
    "final_model_improvements.csv",
    index=False
)

# 8. Proposed model error analysis

print("\n" + "=" * 60)
print("PROPOSED MODEL ERROR ANALYSIS")
print("=" * 60)

hybrid_correct = (
    predictions["actual_label"]
    == predictions["hybrid_svm_predicted_label"]
)

errors = predictions[
    ~hybrid_correct
].copy()

assert len(errors) == int(
    hybrid["incorrect_predictions"]
)

errors["category_count"] = (
    errors["all_cats"]
    .fillna("")
    .apply(
        lambda text: len([
            item.strip()
            for item in text.split("|")
            if item.strip()
        ])
    )
)

errors["is_multi_category"] = (
    errors["category_count"] > 1
)

errors["manual_error_reason"] = ""

errors["manual_review_notes"] = ""

errors.to_csv(
    "final_hybrid_misclassified_papers.csv",
    index=False
)

print("Total Misclassified Papers:", len(errors))

print(
    "Multi-category Errors:",
    errors["is_multi_category"].sum()
)

print(
    "Single-category Errors:",
    (~errors["is_multi_category"]).sum()
)

# 9. Confusion pair analysis

cm = np.asarray(
    confusion_matrices["hybrid_svm"]
)

assert cm.shape == (4, 4)
assert cm.sum() == 800

confusion_records = []

for actual_label in range(4):

    for predicted_label in range(4):

        if actual_label == predicted_label:
            continue

        count = int(
            cm[actual_label, predicted_label]
        )

        if count == 0:
            continue

        confusion_records.append({
            "actual_track":
                TRACK_NAMES[actual_label],
            "predicted_track":
                TRACK_NAMES[predicted_label],
            "error_count": count,
            "percentage_of_total_errors":
                count / len(errors) * 100
        })

confusion_df = pd.DataFrame(
    confusion_records
).sort_values(
    "error_count",
    ascending=False
)

assert confusion_df[
    "error_count"
].sum() == len(errors)

confusion_df.to_csv(
    "final_hybrid_confusion_pairs.csv",
    index=False
)

print("\nMOST COMMON CONFUSION PAIRS")

print(
    confusion_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}"
    )
)

# 10. Multi-category error rate analysis

predictions["category_count"] = (
    predictions["all_cats"]
    .fillna("")
    .apply(
        lambda text: len([
            item.strip()
            for item in text.split("|")
            if item.strip()
        ])
    )
)

predictions["is_multi_category"] = (
    predictions["category_count"] > 1
)

predictions["hybrid_error"] = (
    ~hybrid_correct
)

category_summary = (
    predictions.groupby("is_multi_category")
    .agg(
        total_papers=("actual_label", "size"),
        incorrect_predictions=("hybrid_error", "sum")
    )
    .reset_index()
)

category_summary["error_rate_percent"] = (
    category_summary["incorrect_predictions"]
    / category_summary["total_papers"]
    * 100
)

category_summary["category_type"] = (
    category_summary["is_multi_category"]
    .map({
        False: "Single-category",
        True: "Multi-category"
    })
)

category_summary.to_csv(
    "final_multicategory_error_analysis.csv",
    index=False
)

print("\nCATEGORY-BASED ERROR ANALYSIS")

print(
    category_summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# 11. Paired prediction comparison
# Exact McNemar test using discordant pairs.

print("\n" + "=" * 60)
print("PAIRED MODEL COMPARISON")
print("=" * 60)

paired_records = []

for key in MODEL_ORDER[:-1]:

    baseline_correct = (
        predictions["actual_label"]
        == predictions[f"{key}_predicted_label"]
    )

    both_correct = int(
        (baseline_correct & hybrid_correct).sum()
    )

    both_wrong = int(
        (~baseline_correct & ~hybrid_correct).sum()
    )

    hybrid_only_correct = int(
        (~baseline_correct & hybrid_correct).sum()
    )

    baseline_only_correct = int(
        (baseline_correct & ~hybrid_correct).sum()
    )

    discordant = (
        hybrid_only_correct
        + baseline_only_correct
    )

    assert (
        both_correct
        + both_wrong
        + discordant
    ) == 800

    if discordant > 0:

        p_value = binomtest(
            hybrid_only_correct,
            n=discordant,
            p=0.5,
            alternative="two-sided"
        ).pvalue

    else:

        p_value = 1.0

    paired_records.append({
        "baseline": indexed.loc[key, "model"],
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "hybrid_only_correct": hybrid_only_correct,
        "baseline_only_correct": baseline_only_correct,
        "discordant_pairs": discordant,
        "mcnemar_exact_p_value": p_value
    })

paired_df = pd.DataFrame(
    paired_records
)

# Holm correction for four comparisons.

p_values = paired_df[
    "mcnemar_exact_p_value"
].to_numpy()

order = np.argsort(p_values)

adjusted = np.empty(
    len(p_values),
    dtype=float
)

running_max = 0.0

for rank, idx in enumerate(order):

    corrected = (
        len(p_values) - rank
    ) * p_values[idx]

    running_max = max(
        running_max,
        corrected
    )

    adjusted[idx] = min(
        running_max,
        1.0
    )

paired_df["holm_adjusted_p_value"] = adjusted

paired_df["significant_at_0_05"] = (
    adjusted < 0.05
)

paired_df.to_csv(
    "final_paired_model_comparison.csv",
    index=False
)

print(
    paired_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    )
)

# 12. Computational efficiency graph

fig, ax = plt.subplots(
    figsize=(10, 6)
)

times = indexed[
    "estimated_seconds_per_paper"
].to_numpy()

bars = ax.barh(
    SHORT_NAMES,
    times,
    color=[
        "#64748b",
        "#64748b",
        "#3b82f6",
        "#8b5cf6",
        "#16a34a"
    ]
)

ax.set_xscale("log")

ax.set_xlabel(
    "Estimated seconds per paper (log scale)"
)

ax.set_title(
    "Estimated Processing Efficiency"
)

ax.bar_label(
    bars,
    labels=[
        f"{value:.6f}s"
        for value in times
    ],
    padding=4
)

ax.set_xlim(
    times.min() / 2,
    times.max() * 5
)

ax.invert_yaxis()

ax.grid(
    axis="x",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(
    "final_efficiency_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 13. Prepare manual review samples
# Select up to two papers from each
# observed confusion direction.

review_samples = (
    errors.sort_values("arxiv_id")
    .groupby(
        [
            "actual_label",
            "hybrid_svm_predicted_label"
        ],
        group_keys=False
    )
    .head(2)
    .copy()
)

review_samples[
    [
        "arxiv_id",
        "title",
        "abstract",
        "primary_cat",
        "all_cats",
        "actual_track",
        "hybrid_svm_predicted_track",
        "manual_error_reason",
        "manual_review_notes"
    ]
].to_csv(
    "final_manual_error_review.csv",
    index=False
)

print("\nMANUAL ERROR REVIEW SAMPLES")

print(
    review_samples[
        [
            "title",
            "actual_track",
            "hybrid_svm_predicted_track"
        ]
    ].to_string(index=False)
)

print(
    "\nManual Review Samples:",
    len(review_samples)
)

# 14. Final summary

print("\n" + "=" * 60)
print("FINAL COMPARATIVE ANALYSIS SUMMARY")
print("=" * 60)

print("Models Compared:", len(results))

print("Fresh Testing Samples:", len(predictions))

print("Best Observed Model:",
      results.iloc[0]["model"])

print(
    f"Proposed Accuracy: "
    f"{hybrid['accuracy'] * 100:.2f}%"
)

print(
    f"Proposed Macro F1: "
    f"{hybrid['macro_f1'] * 100:.2f}%"
)

print(
    "Correct Predictions:",
    int(hybrid["correct_predictions"])
)

print(
    "Incorrect Predictions:",
    len(errors)
)

print("Performance Graphs Generated: 4")

print("Feature Ablation Analysis: COMPLETED")

print("Per-track Analysis: COMPLETED")

print("Error Analysis Files: GENERATED")

print("Paired Statistical Comparison: COMPLETED")

print("Manual Error Interpretation: PENDING")

print("Models Retrained: NO")

print("Hyperparameters Modified: NO")

print("Testing Dataset Modified: NO")

print("\nFINAL COMPARATIVE ANALYSIS COMPLETED.")
