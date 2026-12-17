
import json
import time
import hashlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from scipy.sparse import load_npz, csr_matrix
from sklearn.preprocessing import normalize

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

print("=" * 60)
print("FINAL MODEL EVALUATION")
print("STEP 12.4")
print("=" * 60)

start_time = time.perf_counter()

TRACK_NAMES = [
    "Algorithms",
    "NLP and Artificial Intelligence",
    "Systems and Infrastructure",
    "Computer Vision"
]

SHORT_NAMES = [
    "Algorithms",
    "NLP & AI",
    "Systems",
    "Computer Vision"
]

LABELS = [0, 1, 2, 3]

# 1. Load locked configuration and manifests

with open(
    "final_experiment_config.json", "r"
) as file:
    config = json.load(file)

with open(
    "final_feature_manifest.json", "r"
) as file:
    feature_manifest = json.load(file)

with open(
    "final_model_manifest.json", "r"
) as file:
    model_manifest = json.load(file)


def file_sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


# 2. Verify file integrity

print("\nFILE INTEGRITY VALIDATION")

assert file_sha256(
    "final_experiment_config.json"
) == model_manifest[
    "final_experiment_config_sha256"
]

assert file_sha256(
    "final_experiment_config.json"
) == feature_manifest[
    "final_experiment_config_sha256"
]

assert file_sha256(
    "final_feature_manifest.json"
) == model_manifest[
    "final_feature_manifest_sha256"
]

assert file_sha256(
    "final_model_training_results.csv"
) == model_manifest[
    "training_results_sha256"
]

assert file_sha256(
    "training_data.csv"
) == config[
    "training_data_sha256"
]

dataset_files = {
    "final_testing_data.csv":
        "final_testing_data_sha256",

    "final_testing_aligned.csv":
        "final_testing_aligned_sha256",

    "final_testing_metadata.csv":
        "final_testing_metadata_sha256"
}

for filename, key in dataset_files.items():

    assert file_sha256(filename) == config[key]

    print(f"{filename}: PASS")

for filename, expected_hash in feature_manifest[
    "feature_files"
].items():

    assert file_sha256(filename) == expected_hash

    print(f"{filename}: PASS")

for filename, expected_hash in model_manifest[
    "model_files"
].items():

    assert file_sha256(filename) == expected_hash

    print(f"{filename}: PASS")

print("Locked Experiment Integrity: PASS")

# 3. Load fresh testing dataset

test_df = pd.read_csv(
    "final_testing_data.csv"
)

aligned_test = pd.read_csv(
    "final_testing_aligned.csv"
)

metadata = pd.read_csv(
    "final_testing_metadata.csv",
    dtype={"arxiv_id": str}
)

y_test = test_df["label"].to_numpy()

assert len(test_df) == 800

assert aligned_test["text"].equals(
    test_df["text"]
)

assert aligned_test["label"].equals(
    test_df["label"]
)

for column in ["title", "abstract", "label"]:

    assert aligned_test[column].equals(
        metadata[column]
    )

assert metadata["paper_group_id"].is_unique

assert set(y_test) == set(LABELS)

for label in LABELS:

    assert (y_test == label).sum() == 200

print("\nFRESH TESTING DATASET")

print("Testing Samples:", len(y_test))

print("Unique Paper Groups:",
      metadata["paper_group_id"].nunique())

print("Testing Alignment: PASS")

print("\nClass Distribution:")

for label, name in enumerate(TRACK_NAMES):

    print(
        f"{name}: "
        f"{(y_test == label).sum()}"
    )

# 4. Load final testing features

X_tfidf = load_npz(
    "X_final_test_tfidf.npz"
)

X_specter = np.load(
    "X_final_test_specter2.npy"
)

X_hybrid = load_npz(
    "X_final_test_hybrid.npz"
)

assert X_tfidf.shape == (800, 5000)

assert X_specter.shape == (800, 768)

assert X_hybrid.shape == (800, 5768)

assert np.isfinite(X_tfidf.data).all()

assert np.isfinite(X_specter).all()

assert np.isfinite(X_hybrid.data).all()

assert (X_tfidf.data >= 0).all()

print("\nTESTING FEATURE VALIDATION")

print("TF-IDF Shape:", X_tfidf.shape)

print("SPECTER2 Shape:", X_specter.shape)

print("Hybrid Shape:", X_hybrid.shape)

# 5. Prepare standalone SVM features
# Match final training normalization.

prep_start = time.perf_counter()

X_tfidf_svm = normalize(
    X_tfidf.astype(np.float32),
    norm="l2"
)

X_tfidf_svm = normalize(
    X_tfidf_svm,
    norm="l2"
)

tfidf_preparation_time = (
    time.perf_counter() - prep_start
)

prep_start = time.perf_counter()

X_specter_svm = normalize(
    X_specter.astype(np.float32),
    norm="l2"
)

X_specter_svm = csr_matrix(
    X_specter_svm
)

X_specter_svm = normalize(
    X_specter_svm,
    norm="l2"
)

specter_preparation_time = (
    time.perf_counter() - prep_start
)

hybrid_norms = np.sqrt(
    np.asarray(
        X_hybrid.multiply(
            X_hybrid
        ).sum(axis=1)
    ).ravel()
)

assert np.allclose(
    hybrid_norms,
    1.0,
    atol=1e-5
)

print("Feature Normalization: PASS")

# 6. Load efficiency records

training_results = pd.read_csv(
    "final_model_training_results.csv"
).set_index("model_key")

feature_results = pd.read_csv(
    "final_feature_extraction_results.csv"
).set_index("feature_method")

tfidf_extraction_time = float(
    feature_results.loc[
        "TF-IDF",
        "testing_extraction_seconds"
    ]
)

specter_extraction_time = float(
    feature_results.loc[
        "SPECTER2",
        "testing_extraction_seconds"
    ]
)

hybrid_fusion_time = float(
    feature_results.loc[
        "Optimized Hybrid",
        "testing_extraction_seconds"
    ]
)

hybrid_extraction_time = (
    tfidf_extraction_time
    + specter_extraction_time
    + hybrid_fusion_time
)

# 7. Define evaluation models

models = [
    {
        "name": "TF-IDF + Naive Bayes",
        "key": "naive_bayes",
        "filename":
            "final_naive_bayes_model.pkl",
        "features": X_tfidf,
        "extraction_time":
            tfidf_extraction_time
    },
    {
        "name": "TF-IDF + Logistic Regression",
        "key": "logistic_regression",
        "filename":
            "final_logistic_regression_model.pkl",
        "features": X_tfidf,
        "extraction_time":
            tfidf_extraction_time
    },
    {
        "name": "TF-IDF + Linear SVM",
        "key": "tfidf_svm",
        "filename":
            "final_tfidf_svm_model.pkl",
        "features": X_tfidf_svm,
        "extraction_time":
            tfidf_extraction_time
            + tfidf_preparation_time
    },
    {
        "name": "SPECTER2 + Linear SVM",
        "key": "specter2_svm",
        "filename":
            "final_specter2_svm_model.pkl",
        "features": X_specter_svm,
        "extraction_time":
            specter_extraction_time
            + specter_preparation_time
    },
    {
        "name": "Optimized Hybrid + Linear SVM",
        "key": "hybrid_svm",
        "filename":
            "final_hybrid_svm_model.pkl",
        "features": X_hybrid,
        "extraction_time":
            hybrid_extraction_time
    }
]

# 8. Prepare result containers

performance_records = []

per_track_records = []

confusion_matrices = {}

all_predictions = metadata[
    [
        "arxiv_id",
        "paper_group_id",
        "title",
        "abstract",
        "primary_cat",
        "all_cats",
        "label"
    ]
].copy()

all_predictions = all_predictions.rename(
    columns={"label": "actual_label"}
)

all_predictions["actual_track"] = (
    all_predictions["actual_label"]
    .map(dict(enumerate(TRACK_NAMES)))
)

# 9. Evaluate all five final models

for index, item in enumerate(models, start=1):

    print("\n" + "=" * 60)

    print(
        f"EVALUATING MODEL {index}/{len(models)}"
    )

    print("=" * 60)

    name = item["name"]

    key = item["key"]

    X_test = item["features"]

    model = joblib.load(
        item["filename"]
    )

    assert model.n_features_in_ == (
        X_test.shape[1]
    )

    assert np.array_equal(
        model.classes_,
        np.array(LABELS)
    )

    # Prediction only. No model fitting.

    prediction_start = time.perf_counter()

    predictions = model.predict(
        X_test
    )

    prediction_time = (
        time.perf_counter()
        - prediction_start
    )

    assert len(predictions) == len(y_test)

    assert set(predictions).issubset(
        set(LABELS)
    )

    # Calculate evaluation metrics.

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    precision = precision_score(
        y_test,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        labels=LABELS,
        average="macro",
        zero_division=0
    )

    correct = int(
        (predictions == y_test).sum()
    )

    incorrect = int(
        (predictions != y_test).sum()
    )

    # Calculate processing cost.

    extraction_time = item[
        "extraction_time"
    ]

    estimated_total_time = (
        extraction_time
        + prediction_time
    )

    # Save overall performance.

    performance_records.append({
        "model": name,
        "model_key": key,
        "testing_samples": len(y_test),
        "feature_dimensions": X_test.shape[1],
        "accuracy": accuracy,
        "macro_precision": precision,
        "macro_recall": recall,
        "macro_f1": macro_f1,
        "correct_predictions": correct,
        "incorrect_predictions": incorrect,
        "training_time_seconds":
            float(training_results.loc[
                key,
                "training_time_seconds"
            ]),
        "prediction_time_seconds":
            prediction_time,
        "feature_extraction_seconds":
            extraction_time,
        "estimated_total_processing_seconds":
            estimated_total_time,
        "estimated_seconds_per_paper":
            estimated_total_time / len(y_test),
        "classifier_size_kb":
            float(training_results.loc[
                key,
                "model_size_kb"
            ])
    })

    print("Model:", name)

    print("Testing Shape:", X_test.shape)

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(
        f"Macro Precision: "
        f"{precision * 100:.2f}%"
    )

    print(
        f"Macro Recall: "
        f"{recall * 100:.2f}%"
    )

    print(
        f"Macro F1-score: "
        f"{macro_f1 * 100:.2f}%"
    )

    print("Correct Predictions:", correct)

    print("Incorrect Predictions:", incorrect)

    print(
        f"Prediction Time: "
        f"{prediction_time:.4f}s"
    )

    print(
        f"Estimated Total Processing Time: "
        f"{estimated_total_time:.4f}s"
    )

    # 10. Per-track classification report

    report = classification_report(
        y_test,
        predictions,
        labels=LABELS,
        target_names=TRACK_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y_test,
            predictions,
            labels=LABELS,
            target_names=TRACK_NAMES,
            digits=4,
            zero_division=0
        )
    )

    for label, track in enumerate(TRACK_NAMES):

        track_report = report[track]

        per_track_records.append({
            "model": name,
            "model_key": key,
            "label": label,
            "track": track,
            "precision":
                track_report["precision"],
            "recall":
                track_report["recall"],
            "f1_score":
                track_report["f1-score"],
            "support":
                int(track_report["support"])
        })

    # 11. Confusion matrix

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=LABELS
    )

    assert cm.sum() == 800

    assert np.trace(cm) == correct

    confusion_matrices[key] = cm.tolist()

    print("CONFUSION MATRIX")

    print(cm)

    pd.DataFrame(
        cm,
        index=TRACK_NAMES,
        columns=TRACK_NAMES
    ).to_csv(
        f"final_{key}_confusion_matrix.csv",
        index_label="actual_track"
    )

    fig, ax = plt.subplots(
        figsize=(8, 6)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=SHORT_NAMES
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    ax.set_title(
        f"Confusion Matrix\n{name}"
    )

    plt.xticks(
        rotation=20,
        ha="right"
    )

    fig.tight_layout()

    fig.savefig(
        f"final_{key}_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    # 12. Save individual predictions

    all_predictions[
        f"{key}_predicted_label"
    ] = predictions

    all_predictions[
        f"{key}_predicted_track"
    ] = pd.Series(
        predictions
    ).map(
        dict(enumerate(TRACK_NAMES))
    )

    all_predictions[
        f"{key}_correct"
    ] = predictions == y_test

# 13. Save overall evaluation results

results = pd.DataFrame(
    performance_records
)

assert len(results) == 5

results = results.sort_values(
    ["macro_f1", "accuracy"],
    ascending=[False, False]
).reset_index(drop=True)

results.insert(
    0,
    "rank",
    results["macro_f1"].rank(
        method="min",
        ascending=False
    ).astype(int)
)

results.to_csv(
    "final_model_performance.csv",
    index=False
)

# 14. Save per-track results

per_track_results = pd.DataFrame(
    per_track_records
)

assert len(per_track_results) == 20

per_track_results.to_csv(
    "final_per_track_results.csv",
    index=False
)

all_predictions.to_csv(
    "final_all_model_predictions.csv",
    index=False
)

with open(
    "final_confusion_matrices.json",
    "w"
) as file:

    json.dump(
        confusion_matrices,
        file,
        indent=4
    )

# 15. Display final performance ranking

print("\n" + "=" * 60)
print("FINAL MODEL PERFORMANCE RANKING")
print("=" * 60)

display = results[
    [
        "rank",
        "model",
        "accuracy",
        "macro_precision",
        "macro_recall",
        "macro_f1",
        "correct_predictions",
        "incorrect_predictions"
    ]
].copy()

metric_columns = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1"
]

display[metric_columns] *= 100

print(
    display.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# 16. Feature ablation comparison

ablation = results[
    results["model_key"].isin(
        [
            "tfidf_svm",
            "specter2_svm",
            "hybrid_svm"
        ]
    )
].copy()

ablation.to_csv(
    "final_feature_ablation_results.csv",
    index=False
)

indexed = results.set_index(
    "model_key"
)

hybrid_f1 = indexed.loc[
    "hybrid_svm",
    "macro_f1"
]

lexical_f1 = indexed.loc[
    "tfidf_svm",
    "macro_f1"
]

semantic_f1 = indexed.loc[
    "specter2_svm",
    "macro_f1"
]

print("\nFEATURE ABLATION COMPARISON")

print(
    f"TF-IDF + SVM Macro F1: "
    f"{lexical_f1 * 100:.2f}%"
)

print(
    f"SPECTER2 + SVM Macro F1: "
    f"{semantic_f1 * 100:.2f}%"
)

print(
    f"Optimized Hybrid Macro F1: "
    f"{hybrid_f1 * 100:.2f}%"
)

print(
    f"Hybrid vs TF-IDF: "
    f"{(hybrid_f1 - lexical_f1) * 100:+.2f} pp"
)

print(
    f"Hybrid vs SPECTER2: "
    f"{(hybrid_f1 - semantic_f1) * 100:+.2f} pp"
)

# 17. Display efficiency comparison

print("\n" + "=" * 60)
print("FINAL EFFICIENCY COMPARISON")
print("=" * 60)

efficiency_columns = [
    "model",
    "training_time_seconds",
    "prediction_time_seconds",
    "feature_extraction_seconds",
    "estimated_total_processing_seconds",
    "classifier_size_kb"
]

efficiency = results[
    efficiency_columns
].copy()

efficiency.to_csv(
    "final_efficiency_results.csv",
    index=False
)

print(
    efficiency.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# 18. Identify highest observed performance

best = results.iloc[0]

print("\nBEST OBSERVED FINAL PERFORMANCE")

print("Model:", best["model"])

print(
    f"Accuracy: "
    f"{best['accuracy'] * 100:.2f}%"
)

print(
    f"Macro F1: "
    f"{best['macro_f1'] * 100:.2f}%"
)

# 19. Save evaluation manifest

evaluation_files = [
    "final_model_performance.csv",
    "final_per_track_results.csv",
    "final_all_model_predictions.csv",
    "final_confusion_matrices.json",
    "final_feature_ablation_results.csv",
    "final_efficiency_results.csv"
]

evaluation_manifest = {
    "final_testing_data_sha256":
        file_sha256(
            "final_testing_data.csv"
        ),
    "final_experiment_config_sha256":
        file_sha256(
            "final_experiment_config.json"
        ),
    "final_model_manifest_sha256":
        file_sha256(
            "final_model_manifest.json"
        ),
    "evaluation_files": {
        filename: file_sha256(filename)
        for filename in evaluation_files
    }
}

with open(
    "final_evaluation_manifest.json",
    "w"
) as file:

    json.dump(
        evaluation_manifest,
        file,
        indent=4
    )

# 20. Final summary

total_time = (
    time.perf_counter() - start_time
)

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION SUMMARY")
print("=" * 60)

print("Total Models Evaluated:", len(results))

print("Fresh Testing Samples:", len(y_test))

print("Identical Testing Dataset: YES")

print("Dataset Fingerprints: PASS")

print("Feature Fingerprints: PASS")

print("Model Fingerprints: PASS")

print("Locked Configurations Preserved: YES")

print("Models Retrained: NO")

print("Hyperparameters Modified: NO")

print("Confusion Matrices Generated: 5")

print("Per-track Evaluation Records: 20")

print("Individual Predictions Saved: YES")

print(
    f"Total Execution Time: "
    f"{total_time:.2f} seconds"
)

print("\nAll final evaluation results saved.")

print("FINAL MODEL EVALUATION COMPLETED.")
