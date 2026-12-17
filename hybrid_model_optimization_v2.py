
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score

print("=" * 60)
print("SIMPLIFIED HYBRID MODEL OPTIMIZATION")
print("STEP 11")
print("=" * 60)

start_time = time.perf_counter()

# 1. Load development dataset

train_df = pd.read_csv(
    "training_data.csv"
)

aligned_df = pd.read_csv(
    "specter2_training_aligned.csv"
)

fold_assignments = pd.read_csv(
    "input_experiment_fold_assignments.csv"
)

X_specter = np.load(
    "X_train_specter2.npy"
)

y = train_df["label"].to_numpy()

texts = train_df["text"].to_numpy()

print("\nDATASET INFORMATION")
print("Training Samples:", len(train_df))
print("SPECTER2 Shape:", X_specter.shape)

# 2. Validate dataset alignment

assert len(train_df) == 3200

assert X_specter.shape == (3200, 768)

assert np.isfinite(X_specter).all()

assert aligned_df["text"].equals(
    train_df["text"]
)

assert aligned_df["label"].equals(
    train_df["label"]
)

print("SPECTER2 Alignment: PASS")

# 3. Validate existing fold assignments

fold_assignments = (
    fold_assignments
    .sort_values("sample_index")
    .reset_index(drop=True)
)

assert len(fold_assignments) == len(train_df)

assert np.array_equal(
    fold_assignments["sample_index"].to_numpy(),
    np.arange(len(train_df))
)

assert np.array_equal(
    fold_assignments["label"].to_numpy(),
    y
)

assert set(
    fold_assignments["validation_fold"]
) == {1, 2, 3, 4, 5}

assert (
    fold_assignments
    .groupby("paper_group_id")["validation_fold"]
    .nunique()
    .max()
    == 1
)

groups = fold_assignments[
    "paper_group_id"
].to_numpy()

fold_numbers = fold_assignments[
    "validation_fold"
].to_numpy()

print("Fold Assignment Validation: PASS")
print("Unique Paper Groups:", len(set(groups)))

# 4. Normalize SPECTER2 features

X_specter = normalize(
    X_specter.astype(np.float32),
    norm="l2"
)

print("SPECTER2 Normalization: PASS")

# 5. Define optimization configurations

weight_configs = [
    ("Lexical Only", 1.0, 0.0),
    ("Lexical Dominant", 1.0, 0.5),
    ("Equal Weighting", 1.0, 1.0),
    ("Semantic Dominant", 0.5, 1.0),
    ("Semantic Only", 0.0, 1.0)
]

c_values = [
    0.1,
    1.0,
    10.0
]

n_folds = 5

total_runs = (
    len(weight_configs)
    * len(c_values)
    * n_folds
)

print("\nOPTIMIZATION CONFIGURATION")
print("Weight Configurations:", len(weight_configs))
print("C Values:", c_values)
print("Cross-Validation Folds:", n_folds)
print("Total Training Runs:", total_runs)

# 6. Define hybrid fusion function

def fuse_features(
    X_tfidf,
    X_semantic,
    tfidf_weight,
    semantic_weight
):

    blocks = []

    if tfidf_weight > 0:

        blocks.append(
            X_tfidf * tfidf_weight
        )

    if semantic_weight > 0:

        blocks.append(
            csr_matrix(
                X_semantic * semantic_weight
            )
        )

    X_combined = hstack(
        blocks,
        format="csr",
        dtype=np.float32
    )

    X_combined.eliminate_zeros()

    # Final normalization ensures
    # consistent overall feature scale.

    X_combined = normalize(
        X_combined,
        norm="l2",
        copy=False
    )

    assert np.isfinite(
        X_combined.data
    ).all()

    return X_combined


# 7. Run group-aware optimization

records = []

completed_runs = 0

for fold in range(1, n_folds + 1):

    print("\n" + "=" * 60)
    print(f"CROSS-VALIDATION FOLD {fold}")
    print("=" * 60)

    train_idx = np.where(
        fold_numbers != fold
    )[0]

    val_idx = np.where(
        fold_numbers == fold
    )[0]

    # Check group-level separation

    train_groups = set(
        groups[train_idx]
    )

    val_groups = set(
        groups[val_idx]
    )

    assert not (
        train_groups & val_groups
    )

    y_train = y[train_idx]
    y_val = y[val_idx]

    assert len(set(y_train)) == 4
    assert len(set(y_val)) == 4

    print("Training Samples:", len(train_idx))
    print("Validation Samples:", len(val_idx))
    print("Group Overlap: 0")

    # Fit TF-IDF on training fold only

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        dtype=np.float32
    )

    X_train_tfidf = vectorizer.fit_transform(
        texts[train_idx]
    )

    X_val_tfidf = vectorizer.transform(
        texts[val_idx]
    )

    X_train_tfidf = normalize(
        X_train_tfidf,
        norm="l2"
    )

    X_val_tfidf = normalize(
        X_val_tfidf,
        norm="l2"
    )

    X_train_semantic = X_specter[
        train_idx
    ]

    X_val_semantic = X_specter[
        val_idx
    ]

    print("TF-IDF Shape:", X_train_tfidf.shape)
    print("SPECTER2 Shape:", X_train_semantic.shape)

    # Test feature weight configurations

    for config_name, w_tfidf, w_semantic in weight_configs:

        X_train_fused = fuse_features(
            X_train_tfidf,
            X_train_semantic,
            w_tfidf,
            w_semantic
        )

        X_val_fused = fuse_features(
            X_val_tfidf,
            X_val_semantic,
            w_tfidf,
            w_semantic
        )

        assert (
            X_train_fused.shape[1]
            == X_val_fused.shape[1]
        )

        # Test regularization values

        for c in c_values:

            model = LinearSVC(
                C=c,
                random_state=42,
                max_iter=20000
            )

            training_start = time.perf_counter()

            model.fit(
                X_train_fused,
                y_train
            )

            training_time = (
                time.perf_counter()
                - training_start
            )

            prediction_start = time.perf_counter()

            predictions = model.predict(
                X_val_fused
            )

            prediction_time = (
                time.perf_counter()
                - prediction_start
            )

            accuracy = accuracy_score(
                y_val,
                predictions
            )

            macro_f1 = f1_score(
                y_val,
                predictions,
                average="macro",
                zero_division=0
            )

            records.append({
                "fold": fold,
                "configuration": config_name,
                "tfidf_weight": w_tfidf,
                "specter2_weight": w_semantic,
                "C": c,
                "feature_dimensions":
                    X_train_fused.shape[1],
                "accuracy": accuracy,
                "macro_f1": macro_f1,
                "training_time_seconds":
                    training_time,
                "prediction_time_seconds":
                    prediction_time
            })

            completed_runs += 1

            print(
                f"[{completed_runs}/{total_runs}] "
                f"{config_name} | "
                f"C={c} | "
                f"Accuracy={accuracy * 100:.2f}% | "
                f"F1={macro_f1 * 100:.2f}% | "
                f"Time={training_time:.4f}s"
            )

# 8. Save individual fold results

results = pd.DataFrame(records)

assert len(results) == total_runs

results.to_csv(
    "hybrid_optimization_v2_fold_results.csv",
    index=False
)

# 9. Aggregate cross-validation results

summary = results.groupby(
    [
        "configuration",
        "tfidf_weight",
        "specter2_weight",
        "C"
    ],
    as_index=False
).agg(
    mean_accuracy=("accuracy", "mean"),
    std_accuracy=("accuracy", "std"),
    mean_macro_f1=("macro_f1", "mean"),
    std_macro_f1=("macro_f1", "std"),
    mean_training_time=(
        "training_time_seconds",
        "mean"
    ),
    mean_prediction_time=(
        "prediction_time_seconds",
        "mean"
    )
)

summary = summary.sort_values(
    [
        "mean_macro_f1",
        "std_macro_f1",
        "C",
        "configuration"
    ],
    ascending=[
        False,
        True,
        True,
        True
    ]
).reset_index(drop=True)

summary.insert(
    0,
    "rank",
    np.arange(1, len(summary) + 1)
)

summary.to_csv(
    "hybrid_optimization_v2_summary.csv",
    index=False
)

# 10. Display optimization ranking

print("\n" + "=" * 60)
print("FINAL OPTIMIZATION RANKING")
print("=" * 60)

display = summary[
    [
        "rank",
        "configuration",
        "C",
        "mean_accuracy",
        "mean_macro_f1",
        "std_macro_f1"
    ]
].copy()

display["mean_accuracy"] *= 100
display["mean_macro_f1"] *= 100

print(
    display.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# 11. Identify best configurations

best_overall = summary.iloc[0]

best_hybrid = summary[
    (summary["tfidf_weight"] > 0)
    &
    (summary["specter2_weight"] > 0)
].iloc[0]

best_lexical = summary[
    summary["configuration"] == "Lexical Only"
].iloc[0]

best_semantic = summary[
    summary["configuration"] == "Semantic Only"
].iloc[0]


def display_best(title, row):

    print("\n" + title)

    print(
        "Configuration:",
        row["configuration"]
    )

    print(
        "TF-IDF Weight:",
        row["tfidf_weight"]
    )

    print(
        "SPECTER2 Weight:",
        row["specter2_weight"]
    )

    print("C:", row["C"])

    print(
        f"Mean CV Accuracy: "
        f"{row['mean_accuracy'] * 100:.2f}%"
    )

    print(
        f"Mean CV Macro F1: "
        f"{row['mean_macro_f1'] * 100:.2f}%"
    )

    print(
        f"Macro F1 Std Dev: "
        f"{row['std_macro_f1']:.4f}"
    )


display_best(
    "BEST OVERALL CONFIGURATION",
    best_overall
)

display_best(
    "BEST HYBRID CONFIGURATION",
    best_hybrid
)

display_best(
    "BEST LEXICAL CONFIGURATION",
    best_lexical
)

display_best(
    "BEST SEMANTIC CONFIGURATION",
    best_semantic
)

# 12. Save selected parameters

def export_config(row):

    return {
        "configuration":
            str(row["configuration"]),
        "tfidf_weight":
            float(row["tfidf_weight"]),
        "specter2_weight":
            float(row["specter2_weight"]),
        "C":
            float(row["C"]),
        "mean_cv_accuracy":
            float(row["mean_accuracy"]),
        "mean_cv_macro_f1":
            float(row["mean_macro_f1"]),
        "std_cv_macro_f1":
            float(row["std_macro_f1"])
    }


best_configs = {
    "best_overall":
        export_config(best_overall),
    "best_hybrid":
        export_config(best_hybrid),
    "best_lexical":
        export_config(best_lexical),
    "best_semantic":
        export_config(best_semantic),
    "normalization":
        "Separate L2 and final L2",
    "selection_metric":
        "Mean CV Macro F1",
    "cross_validation":
        "Existing group-aware 5-fold assignments"
}

with open(
    "hybrid_best_configuration_v2.json",
    "w"
) as file:

    json.dump(
        best_configs,
        file,
        indent=4
    )

# 13. Generate optimization heatmap

config_order = [
    config[0]
    for config in weight_configs
]

heatmap_data = summary.pivot(
    index="configuration",
    columns="C",
    values="mean_macro_f1"
).reindex(
    index=config_order,
    columns=c_values
) * 100

fig, ax = plt.subplots(
    figsize=(9, 6)
)

image = ax.imshow(
    heatmap_data.to_numpy(),
    cmap="Blues",
    aspect="auto"
)

ax.set_xticks(
    np.arange(len(c_values))
)

ax.set_xticklabels(
    c_values
)

ax.set_yticks(
    np.arange(len(config_order))
)

ax.set_yticklabels(
    config_order
)

for i in range(len(config_order)):

    for j in range(len(c_values)):

        value = heatmap_data.iloc[i, j]

        midpoint = (
            heatmap_data.to_numpy().min()
            +
            heatmap_data.to_numpy().max()
        ) / 2

        text_color = (
            "white"
            if value > midpoint
            else "black"
        )

        ax.text(
            j,
            i,
            f"{value:.2f}%",
            ha="center",
            va="center",
            color=text_color
        )

ax.set_title(
    "Hybrid Model Hyperparameter Optimization"
)

ax.set_xlabel("SVM C Parameter")

ax.set_ylabel(
    "Feature Weight Configuration"
)

fig.colorbar(
    image,
    ax=ax,
    label="Mean Macro F1 (%)"
)

fig.tight_layout()

fig.savefig(
    "hybrid_optimization_v2_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 14. Calculate hybrid improvements

hybrid_vs_lexical = (
    best_hybrid["mean_macro_f1"]
    - best_lexical["mean_macro_f1"]
) * 100

hybrid_vs_semantic = (
    best_hybrid["mean_macro_f1"]
    - best_semantic["mean_macro_f1"]
) * 100

print("\nPERFORMANCE DIFFERENCES")

print(
    f"Best Hybrid vs Best Lexical: "
    f"{hybrid_vs_lexical:+.2f} percentage points"
)

print(
    f"Best Hybrid vs Best Semantic: "
    f"{hybrid_vs_semantic:+.2f} percentage points"
)

# 15. Final summary

total_time = (
    time.perf_counter() - start_time
)

print("\n" + "=" * 60)
print("OPTIMIZATION SUMMARY")
print("=" * 60)

print("Total Configurations:", len(summary))
print("Total Training Runs:", len(results))
print("Group Leakage Across Folds: NONE DETECTED")
print("TF-IDF Fitted Inside Training Folds: YES")
print("Final L2 Normalization: YES")
print("SPECTER2 Re-extraction Required: NO")
print("Existing Test Set Used: NO")
print("Fresh Evaluation Pool Used: NO")
print("Existing Models Modified: NO")
print("Final Model Trained: NOT YET")

print(
    f"Total Execution Time: "
    f"{total_time:.2f} seconds"
)

print("\nAll optimization results saved.")
print("HYBRID MODEL OPTIMIZATION COMPLETED.")
