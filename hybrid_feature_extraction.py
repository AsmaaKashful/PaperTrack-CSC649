
import time
import joblib
import numpy as np
import pandas as pd

from scipy.sparse import (
    load_npz,
    save_npz,
    csr_matrix,
    hstack
)

from sklearn.preprocessing import normalize

print("=" * 60)
print("HYBRID FEATURE EXTRACTION")
print("TF-IDF + SPECTER2")
print("=" * 60)

# 1. Load original datasets
train_df = pd.read_csv("training_data.csv")
test_df = pd.read_csv("testing_data.csv")

# 2. Load existing TF-IDF features
X_train_tfidf = load_npz("X_train_tfidf.npz")
X_test_tfidf = load_npz("X_test_tfidf.npz")

# 3. Load existing SPECTER2 features
X_train_specter2 = np.load("X_train_specter2.npy")
X_test_specter2 = np.load("X_test_specter2.npy")

print("\nORIGINAL FEATURE DIMENSIONS")

print("Training TF-IDF:", X_train_tfidf.shape)
print("Testing TF-IDF:", X_test_tfidf.shape)

print("Training SPECTER2:", X_train_specter2.shape)
print("Testing SPECTER2:", X_test_specter2.shape)

# 4. Validate dataset alignment
train_aligned = pd.read_csv(
    "specter2_training_aligned.csv"
)

test_aligned = pd.read_csv(
    "specter2_testing_aligned.csv"
)

assert train_aligned[["text", "label"]].equals(
    train_df[["text", "label"]]
)

assert test_aligned[["text", "label"]].equals(
    test_df[["text", "label"]]
)

assert X_train_tfidf.shape[0] == len(train_df)
assert X_train_specter2.shape[0] == len(train_df)

assert X_test_tfidf.shape[0] == len(test_df)
assert X_test_specter2.shape[0] == len(test_df)

print("\nDataset Alignment: PASSED")

# 5. Verify TF-IDF row order
# Reproduce TF-IDF features using saved vectorizer

vectorizer = joblib.load("tfidf_vectorizer.pkl")

def verify_tfidf(data, saved_features):

    reproduced = vectorizer.transform(data["text"])

    assert reproduced.shape == saved_features.shape

    difference = (
        reproduced - saved_features
    ).tocsr()

    if difference.nnz > 0:
        max_difference = np.max(
            np.abs(difference.data)
        )
    else:
        max_difference = 0.0

    if max_difference > 1e-6:
        raise ValueError(
            "TF-IDF feature alignment mismatch."
        )

    return max_difference


train_difference = verify_tfidf(
    train_df,
    X_train_tfidf
)

test_difference = verify_tfidf(
    test_df,
    X_test_tfidf
)

print("TF-IDF Row Order Verification: PASSED")
print("Training Maximum Difference:", train_difference)
print("Testing Maximum Difference:", test_difference)

# 6. Validate numerical values
assert np.isfinite(X_train_tfidf.data).all()
assert np.isfinite(X_test_tfidf.data).all()

assert np.isfinite(X_train_specter2).all()
assert np.isfinite(X_test_specter2).all()

print("Feature Values Validation: PASSED")

# 7. Start hybrid feature extraction
start_time = time.perf_counter()

# Normalize TF-IDF feature blocks
print("\nNormalizing TF-IDF features...")

X_train_tfidf_norm = normalize(
    X_train_tfidf,
    norm="l2",
    axis=1
)

X_test_tfidf_norm = normalize(
    X_test_tfidf,
    norm="l2",
    axis=1
)

# Normalize SPECTER2 feature blocks
print("Normalizing SPECTER2 features...")

X_train_specter2_norm = normalize(
    X_train_specter2,
    norm="l2",
    axis=1
)

X_test_specter2_norm = normalize(
    X_test_specter2,
    norm="l2",
    axis=1
)

# 8. Convert SPECTER2 features to sparse format
X_train_specter2_sparse = csr_matrix(
    X_train_specter2_norm
)

X_test_specter2_sparse = csr_matrix(
    X_test_specter2_norm
)

# 9. Feature-level fusion
print("\nCombining TF-IDF and SPECTER2 features...")

X_train_hybrid = hstack(
    [
        X_train_tfidf_norm,
        X_train_specter2_sparse
    ],
    format="csr",
    dtype=np.float32
)

X_test_hybrid = hstack(
    [
        X_test_tfidf_norm,
        X_test_specter2_sparse
    ],
    format="csr",
    dtype=np.float32
)

fusion_time = time.perf_counter() - start_time

# 10. Validate hybrid feature dimensions
expected_features = (
    X_train_tfidf.shape[1] +
    X_train_specter2.shape[1]
)

assert X_train_hybrid.shape == (
    len(train_df),
    expected_features
)

assert X_test_hybrid.shape == (
    len(test_df),
    expected_features
)

assert np.isfinite(X_train_hybrid.data).all()
assert np.isfinite(X_test_hybrid.data).all()

# 11. Verify feature blocks
assert np.allclose(
    X_train_hybrid[0, :5000].toarray(),
    X_train_tfidf_norm[0].toarray(),
    atol=1e-6
)

assert np.allclose(
    X_train_hybrid[0, 5000:].toarray().ravel(),
    X_train_specter2_norm[0],
    atol=1e-6
)

print("Feature Block Verification: PASSED")

# 12. Save hybrid feature matrices
save_npz(
    "X_train_hybrid.npz",
    X_train_hybrid
)

save_npz(
    "X_test_hybrid.npz",
    X_test_hybrid
)

# 13. Calculate matrix density
train_density = (
    X_train_hybrid.nnz /
    (
        X_train_hybrid.shape[0] *
        X_train_hybrid.shape[1]
    )
) * 100

test_density = (
    X_test_hybrid.nnz /
    (
        X_test_hybrid.shape[0] *
        X_test_hybrid.shape[1]
    )
) * 100

# 14. Save feature extraction results
results = pd.DataFrame([{
    "feature_method": "TF-IDF + SPECTER2",
    "tfidf_dimensions": X_train_tfidf.shape[1],
    "specter2_dimensions": X_train_specter2.shape[1],
    "hybrid_dimensions": expected_features,
    "training_samples": len(train_df),
    "testing_samples": len(test_df),
    "normalization": "Separate L2 normalization",
    "fusion_method": "Feature concatenation",
    "tfidf_weight": 1.0,
    "specter2_weight": 1.0,
    "fusion_time_seconds": fusion_time,
    "training_density_percent": train_density,
    "testing_density_percent": test_density
}])

results.to_csv(
    "hybrid_feature_results.csv",
    index=False
)

# 15. Display final results
print("\n" + "=" * 60)
print("HYBRID FEATURE EXTRACTION RESULTS")
print("=" * 60)

print("TF-IDF Dimensions:", X_train_tfidf.shape[1])

print(
    "SPECTER2 Dimensions:",
    X_train_specter2.shape[1]
)

print("Total Hybrid Dimensions:", expected_features)

print("Training Hybrid Shape:", X_train_hybrid.shape)
print("Testing Hybrid Shape:", X_test_hybrid.shape)

print("Training Data Type:", X_train_hybrid.dtype)
print("Testing Data Type:", X_test_hybrid.dtype)

print(
    "Training Values Valid:",
    np.isfinite(X_train_hybrid.data).all()
)

print(
    "Testing Values Valid:",
    np.isfinite(X_test_hybrid.data).all()
)

print(f"Training Matrix Density: {train_density:.2f}%")
print(f"Testing Matrix Density: {test_density:.2f}%")

print(f"Feature Fusion Time: {fusion_time:.4f} seconds")

print("\nAll hybrid feature files successfully saved.")
print("HYBRID FEATURE EXTRACTION COMPLETED.")
