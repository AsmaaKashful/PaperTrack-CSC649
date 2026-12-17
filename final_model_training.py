
import json
import time
import hashlib
import joblib
import warnings
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import load_npz, csr_matrix
from sklearn.preprocessing import normalize
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.exceptions import ConvergenceWarning

print("=" * 60)
print("FINAL MODEL TRAINING")
print("STEP 12.3")
print("=" * 60)

start_time = time.perf_counter()

# 1. Load locked experiment configuration

with open(
    "final_experiment_config.json", "r"
) as file:
    config = json.load(file)

with open(
    "final_feature_manifest.json", "r"
) as file:
    manifest = json.load(file)

model_configs = config["models"]

RANDOM_STATE = config["random_state"]

SVM_MAX_ITER = config["svm_max_iter"]

# 2. Verify file fingerprints

def file_sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


print("\nFILE INTEGRITY VALIDATION")

assert file_sha256(
    "final_experiment_config.json"
) == manifest["final_experiment_config_sha256"]

assert file_sha256(
    "training_data.csv"
) == config["training_data_sha256"]

assert file_sha256(
    "training_data.csv"
) == manifest["training_data_sha256"]

print("Locked Configuration: PASS")
print("Training Dataset: PASS")

for filename, expected_hash in manifest[
    "feature_files"
].items():

    assert file_sha256(filename) == expected_hash, (
        f"Feature fingerprint mismatch: {filename}"
    )

    print(f"{filename}: PASS")

# 3. Load training data only

train_df = pd.read_csv(
    "training_data.csv"
)

aligned_train = pd.read_csv(
    "specter2_training_aligned.csv"
)

y_train = train_df["label"].to_numpy()

assert len(train_df) == config["training_samples"]

assert aligned_train["text"].equals(
    train_df["text"]
)

assert aligned_train["label"].equals(
    train_df["label"]
)

assert set(y_train) == {0, 1, 2, 3}

print("\nTRAINING DATASET")

print("Training Samples:", len(train_df))

print("Training Alignment: PASS")

print("\nClass Distribution:")

print(
    train_df["label"]
    .value_counts()
    .sort_index()
)

# 4. Load final training features

X_tfidf = load_npz(
    "X_final_train_tfidf.npz"
)

X_specter = np.load(
    "X_train_specter2.npy"
)

X_hybrid = load_npz(
    "X_final_train_hybrid.npz"
)

assert X_tfidf.shape == (3200, 5000)

assert X_specter.shape == (3200, 768)

assert X_hybrid.shape == (3200, 5768)

assert np.isfinite(X_tfidf.data).all()

assert np.isfinite(X_specter).all()

assert np.isfinite(X_hybrid.data).all()

assert (X_tfidf.data >= 0).all()

print("\nFEATURE VALIDATION")

print("TF-IDF Shape:", X_tfidf.shape)

print("SPECTER2 Shape:", X_specter.shape)

print("Hybrid Shape:", X_hybrid.shape)

print("Feature Values: PASS")

print("Naive Bayes Non-negative Features: PASS")

# 5. Prepare standalone SVM features
# Match the normalization used in STEP 11.

preparation_start = time.perf_counter()

X_tfidf_svm = normalize(
    X_tfidf.astype(np.float32),
    norm="l2"
)

X_tfidf_svm = normalize(
    X_tfidf_svm,
    norm="l2"
)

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

preparation_time = (
    time.perf_counter() - preparation_start
)

# Validate hybrid normalization.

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

print("Standalone SVM Normalization: PASS")

print("Hybrid Final Normalization: PASS")

# 6. Define final models

models = [
    {
        "name": "TF-IDF + Naive Bayes",
        "key": "naive_bayes",
        "features": X_tfidf,
        "model": MultinomialNB(
            alpha=model_configs[
                "naive_bayes"
            ]["alpha"]
        ),
        "filename": "final_naive_bayes_model.pkl"
    },
    {
        "name": "TF-IDF + Logistic Regression",
        "key": "logistic_regression",
        "features": X_tfidf,
        "model": LogisticRegression(
            C=model_configs[
                "logistic_regression"
            ]["C"],
            max_iter=model_configs[
                "logistic_regression"
            ]["max_iter"],
            random_state=model_configs[
                "logistic_regression"
            ]["random_state"]
        ),
        "filename":
            "final_logistic_regression_model.pkl"
    },
    {
        "name": "TF-IDF + Linear SVM",
        "key": "tfidf_svm",
        "features": X_tfidf_svm,
        "model": LinearSVC(
            C=model_configs["tfidf_svm"]["C"],
            random_state=RANDOM_STATE,
            max_iter=SVM_MAX_ITER
        ),
        "filename": "final_tfidf_svm_model.pkl"
    },
    {
        "name": "SPECTER2 + Linear SVM",
        "key": "specter2_svm",
        "features": X_specter_svm,
        "model": LinearSVC(
            C=model_configs["specter2_svm"]["C"],
            random_state=RANDOM_STATE,
            max_iter=SVM_MAX_ITER
        ),
        "filename": "final_specter2_svm_model.pkl"
    },
    {
        "name": "Optimized Hybrid + Linear SVM",
        "key": "hybrid_svm",
        "features": X_hybrid,
        "model": LinearSVC(
            C=model_configs["hybrid_svm"]["C"],
            random_state=RANDOM_STATE,
            max_iter=SVM_MAX_ITER
        ),
        "filename": "final_hybrid_svm_model.pkl"
    }
]

# 7. Train final models

records = []

trained_model_files = {}

for index, item in enumerate(models, start=1):

    print("\n" + "=" * 60)

    print(
        f"TRAINING MODEL {index}/{len(models)}"
    )

    print("=" * 60)

    name = item["name"]

    model = item["model"]

    X_train = item["features"]

    filename = item["filename"]

    assert X_train.shape[0] == len(y_train)

    print("Model:", name)

    print("Training Shape:", X_train.shape)

    print("Parameters:")

    print(
        json.dumps(
            model_configs[item["key"]],
            indent=4
        )
    )

    # Capture convergence warnings.

    with warnings.catch_warnings(
        record=True
    ) as caught_warnings:

        warnings.simplefilter("always")

        training_start = time.perf_counter()

        model.fit(
            X_train,
            y_train
        )

        training_time = (
            time.perf_counter()
            - training_start
        )

    convergence_warnings = [
        warning
        for warning in caught_warnings
        if issubclass(
            warning.category,
            ConvergenceWarning
        )
    ]

    for warning in caught_warnings:

        print(
            "WARNING:",
            warning.message
        )

    if convergence_warnings:

        raise RuntimeError(
            f"{name} did not converge. "
            "Resolve convergence before "
            "final evaluation."
        )

    assert np.array_equal(
        model.classes_,
        np.array([0, 1, 2, 3])
    )

    assert model.n_features_in_ == (
        X_train.shape[1]
    )

    # Verify fitted model parameters.

    if hasattr(model, "coef_"):

        assert np.isfinite(
            model.coef_
        ).all()

    if hasattr(model, "feature_log_prob_"):

        assert np.isfinite(
            model.feature_log_prob_
        ).all()

    joblib.dump(
        model,
        filename
    )

    # Verify saved model can be loaded.

    saved_model = joblib.load(
        filename
    )

    assert np.array_equal(
        saved_model.classes_,
        model.classes_
    )

    assert saved_model.n_features_in_ == (
        model.n_features_in_
    )

    model_size_bytes = Path(
        filename
    ).stat().st_size

    iterations = getattr(
        model,
        "n_iter_",
        None
    )

    if iterations is not None:

        iterations = int(
            np.max(iterations)
        )

    print(
        f"Training Time: "
        f"{training_time:.4f}s"
    )

    print(
        f"Model Size: "
        f"{model_size_bytes / 1024:.2f} KB"
    )

    print(
        "Training Iterations:",
        iterations
        if iterations is not None
        else "Not applicable"
    )

    print("Convergence Warning: NONE")

    print("Model Validation: PASS")

    print("Saved Model:", filename)

    records.append({
        "model": name,
        "model_key": item["key"],
        "training_samples": len(y_train),
        "feature_dimensions": X_train.shape[1],
        "training_time_seconds": training_time,
        "training_iterations": iterations,
        "model_size_bytes": model_size_bytes,
        "model_size_kb": model_size_bytes / 1024,
        "convergence_warning": False,
        "model_filename": filename
    })

    trained_model_files[filename] = (
        file_sha256(filename)
    )

# 8. Save final training results

results = pd.DataFrame(records)

assert len(results) == 5

results.to_csv(
    "final_model_training_results.csv",
    index=False
)

# 9. Save model integrity manifest

model_manifest = {
    "training_samples": len(y_train),
    "training_data_sha256":
        file_sha256("training_data.csv"),
    "final_experiment_config_sha256":
        file_sha256(
            "final_experiment_config.json"
        ),
    "final_feature_manifest_sha256":
        file_sha256(
            "final_feature_manifest.json"
        ),
    "training_results_sha256":
        file_sha256(
            "final_model_training_results.csv"
        ),
    "feature_preparation_seconds":
        preparation_time,
    "model_files": trained_model_files
}

with open(
    "final_model_manifest.json", "w"
) as file:

    json.dump(
        model_manifest,
        file,
        indent=4
    )

# 10. Display final training comparison

print("\n" + "=" * 60)
print("FINAL MODEL TRAINING COMPARISON")
print("=" * 60)

display = results[
    [
        "model",
        "feature_dimensions",
        "training_time_seconds",
        "model_size_kb"
    ]
]

print(
    display.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# 11. Final summary

total_time = (
    time.perf_counter() - start_time
)

print("\n" + "=" * 60)
print("FINAL MODEL TRAINING SUMMARY")
print("=" * 60)

print("Total Models Trained:", len(results))

print("Training Samples:", len(y_train))

print("Dataset Fingerprints: PASS")

print("Feature Fingerprints: PASS")

print("Locked Configurations Used: YES")

print("Convergence Warnings: NONE")

print("Model Validation: PASS")

print("Original Models Modified: NO")

print("Fresh Testing Features Loaded: NO")

print("Fresh Testing Predictions: NOT GENERATED")

print("Final Model Evaluation: NOT YET")

print(
    f"Total Classifier Training Time: "
    f"{results['training_time_seconds'].sum():.4f}s"
)

print(
    f"Total Execution Time: "
    f"{total_time:.2f} seconds"
)

print("\nAll final models saved.")

print("FINAL MODEL TRAINING COMPLETED.")
