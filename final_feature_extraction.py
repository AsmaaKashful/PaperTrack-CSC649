
import json
import time
import hashlib
import joblib
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

from scipy.sparse import (
    csr_matrix,
    hstack,
    save_npz
)

from sklearn.feature_extraction.text import (
    TfidfVectorizer
)

from sklearn.preprocessing import normalize

print("=" * 60)
print("FINAL FEATURE EXTRACTION")
print("STEP 12.2")
print("=" * 60)

start_time = time.perf_counter()

# 1. Load locked experiment configuration

with open(
    "final_experiment_config.json",
    "r"
) as file:

    config = json.load(file)

hybrid_config = config["models"]["hybrid_svm"]

TFIDF_WEIGHT = hybrid_config["tfidf_weight"]

SPECTER2_WEIGHT = hybrid_config["specter2_weight"]

MAX_LENGTH = config["specter2"]["max_length"]

BATCH_SIZE = 2

torch.set_num_threads(6)

device = torch.device("cpu")

print("\nEXTRACTION CONFIGURATION")

print("Device:", device)
print("CPU Threads:", torch.get_num_threads())
print("Batch Size:", BATCH_SIZE)
print("Maximum Token Length:", MAX_LENGTH)
print("TF-IDF Weight:", TFIDF_WEIGHT)
print("SPECTER2 Weight:", SPECTER2_WEIGHT)

# 2. Verify dataset fingerprints

def file_sha256(filename):

    return hashlib.sha256(
        Path(filename).read_bytes()
    ).hexdigest()


fingerprints = {
    "training_data.csv":
        "training_data_sha256",

    "final_testing_data.csv":
        "final_testing_data_sha256",

    "final_testing_aligned.csv":
        "final_testing_aligned_sha256",

    "final_testing_metadata.csv":
        "final_testing_metadata_sha256"
}

for filename, key in fingerprints.items():

    assert file_sha256(filename) == config[key], (
        f"Dataset fingerprint mismatch: {filename}"
    )

    print(f"Fingerprint {filename}: PASS")

# 3. Load datasets

train_df = pd.read_csv(
    "training_data.csv"
)

test_df = pd.read_csv(
    "final_testing_data.csv"
)

aligned_train = pd.read_csv(
    "specter2_training_aligned.csv"
)

aligned_test = pd.read_csv(
    "final_testing_aligned.csv"
)

test_metadata = pd.read_csv(
    "final_testing_metadata.csv",
    dtype={"arxiv_id": str}
)

assert len(train_df) == 3200
assert len(test_df) == 800

assert aligned_train["text"].equals(
    train_df["text"]
)

assert aligned_train["label"].equals(
    train_df["label"]
)

assert aligned_test["text"].equals(
    test_df["text"]
)

assert aligned_test["label"].equals(
    test_df["label"]
)

for column in ["title", "abstract", "label"]:

    assert aligned_test[column].equals(
        test_metadata[column]
    )

assert test_metadata[
    "paper_group_id"
].is_unique

assert not (
    set(train_df["text"])
    & set(test_df["text"])
)

print("\nDATASET VALIDATION")

print("Training Samples:", len(train_df))
print("Fresh Testing Samples:", len(test_df))
print("Training Alignment: PASS")
print("Testing Alignment: PASS")
print("Metadata Alignment: PASS")
print("Exact Text Overlap: 0")

# 4. Final TF-IDF feature extraction

print("\n" + "=" * 60)
print("TF-IDF FEATURE EXTRACTION")
print("=" * 60)

tfidf_start = time.perf_counter()

vectorizer = TfidfVectorizer(
    max_features=config["tfidf"]["max_features"],
    stop_words=config["tfidf"]["stop_words"],
    dtype=np.float32,
    norm="l2"
)

# Fit exclusively on training data.

X_train_tfidf = vectorizer.fit_transform(
    train_df["text"]
)

tfidf_training_time = (
    time.perf_counter() - tfidf_start
)

tfidf_test_start = time.perf_counter()

# Transform only, no fitting on test data.

X_test_tfidf = vectorizer.transform(
    test_df["text"]
)

tfidf_testing_time = (
    time.perf_counter() - tfidf_test_start
)

assert X_train_tfidf.shape == (3200, 5000)
assert X_test_tfidf.shape == (800, 5000)

assert np.isfinite(
    X_train_tfidf.data
).all()

assert np.isfinite(
    X_test_tfidf.data
).all()

print("Training Shape:", X_train_tfidf.shape)
print("Testing Shape:", X_test_tfidf.shape)

print(
    f"Training Extraction Time: "
    f"{tfidf_training_time:.4f}s"
)

print(
    f"Testing Extraction Time: "
    f"{tfidf_testing_time:.4f}s"
)

print("TF-IDF Fitted on Training Only: YES")

# 5. Load existing training SPECTER2 embeddings

print("\n" + "=" * 60)
print("SPECTER2 TRAINING FEATURES")
print("=" * 60)

X_train_specter = np.load(
    "X_train_specter2.npy"
)

assert X_train_specter.shape == (3200, 768)

assert np.isfinite(
    X_train_specter
).all()

print(
    "Existing Training Embeddings:",
    X_train_specter.shape
)

print("Training Embedding Validation: PASS")
print("Training Re-extraction Required: NO")

# 6. Load pretrained SPECTER2 model

print("\n" + "=" * 60)
print("LOADING SPECTER2 MODEL")
print("=" * 60)

loading_start = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(
    config["specter2"]["base_model"]
)

model = AutoAdapterModel.from_pretrained(
    config["specter2"]["base_model"]
)

model.load_adapter(
    config["specter2"]["adapter"],
    source="hf",
    load_as="classification",
    set_active=True
)

model.set_active_adapters(
    "classification"
)

model.to(device)

model.eval()

assert "classification" in (
    model.active_adapters.flatten()
)

model_loading_time = (
    time.perf_counter() - loading_start
)

print("Active Adapters:", model.active_adapters)
print("Model Loaded Successfully")

print(
    f"Model Loading Time: "
    f"{model_loading_time:.4f}s"
)

# 7. Extract fresh testing SPECTER2 embeddings

print("\n" + "=" * 60)
print("FRESH TESTING SPECTER2 EXTRACTION")
print("=" * 60)

# Preserve original title and abstract
# for the pretrained transformer.

test_texts = [
    str(title)
    + tokenizer.sep_token
    + str(abstract)

    for title, abstract in zip(
        aligned_test["title"],
        aligned_test["abstract"]
    )
]

embedding_batches = []

specter_test_start = time.perf_counter()

with torch.inference_mode():

    for start in tqdm(
        range(0, len(test_texts), BATCH_SIZE),
        desc="Fresh Testing Embeddings",
        unit="batch"
    ):

        batch = test_texts[
            start:start + BATCH_SIZE
        ]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)

            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        embeddings = (
            outputs.last_hidden_state[:, 0, :]
            .cpu()
            .numpy()
        )

        embedding_batches.append(
            embeddings
        )

X_test_specter = np.concatenate(
    embedding_batches,
    axis=0
).astype(np.float32)

specter_testing_time = (
    time.perf_counter() - specter_test_start
)

assert X_test_specter.shape == (800, 768)

assert np.isfinite(
    X_test_specter
).all()

print("\nFresh Testing Shape:", X_test_specter.shape)

print(
    f"Testing Extraction Time: "
    f"{specter_testing_time:.4f}s"
)

print(
    f"Average Time per Paper: "
    f"{specter_testing_time / len(test_df):.4f}s"
)

print("Testing Embedding Validation: PASS")

# Save raw testing embeddings immediately.

np.save(
    "X_final_test_specter2.npy",
    X_test_specter
)

# 8. Optimized hybrid feature fusion

print("\n" + "=" * 60)
print("OPTIMIZED HYBRID FEATURE FUSION")
print("=" * 60)

def fuse_features(
    X_tfidf,
    X_semantic
):

    X_tfidf_norm = normalize(
        X_tfidf.astype(np.float32),
        norm="l2"
    )

    X_semantic_norm = normalize(
        X_semantic.astype(np.float32),
        norm="l2"
    )

    X_combined = hstack(
        [
            X_tfidf_norm * TFIDF_WEIGHT,

            csr_matrix(
                X_semantic_norm * SPECTER2_WEIGHT
            )
        ],
        format="csr",
        dtype=np.float32
    )

    X_combined.eliminate_zeros()

    # Same final normalization as STEP 11.

    X_combined = normalize(
        X_combined,
        norm="l2",
        copy=False
    )

    return X_combined


fusion_train_start = time.perf_counter()

X_train_hybrid = fuse_features(
    X_train_tfidf,
    X_train_specter
)

fusion_training_time = (
    time.perf_counter() - fusion_train_start
)

fusion_test_start = time.perf_counter()

X_test_hybrid = fuse_features(
    X_test_tfidf,
    X_test_specter
)

fusion_testing_time = (
    time.perf_counter() - fusion_test_start
)

assert X_train_hybrid.shape == (3200, 5768)

assert X_test_hybrid.shape == (800, 5768)

assert np.isfinite(
    X_train_hybrid.data
).all()

assert np.isfinite(
    X_test_hybrid.data
).all()

# 9. Verify final L2 normalization

train_norms = np.sqrt(
    np.asarray(
        X_train_hybrid.multiply(
            X_train_hybrid
        ).sum(axis=1)
    ).ravel()
)

test_norms = np.sqrt(
    np.asarray(
        X_test_hybrid.multiply(
            X_test_hybrid
        ).sum(axis=1)
    ).ravel()
)

assert np.allclose(
    train_norms,
    1.0,
    atol=1e-5
)

assert np.allclose(
    test_norms,
    1.0,
    atol=1e-5
)

print("Training Shape:", X_train_hybrid.shape)
print("Testing Shape:", X_test_hybrid.shape)
print("TF-IDF Weight:", TFIDF_WEIGHT)
print("SPECTER2 Weight:", SPECTER2_WEIGHT)
print("Separate L2 Normalization: PASS")
print("Final L2 Normalization: PASS")

print(
    f"Training Fusion Time: "
    f"{fusion_training_time:.4f}s"
)

print(
    f"Testing Fusion Time: "
    f"{fusion_testing_time:.4f}s"
)

# 10. Save final feature files

joblib.dump(
    vectorizer,
    "final_tfidf_vectorizer.pkl"
)

save_npz(
    "X_final_train_tfidf.npz",
    X_train_tfidf
)

save_npz(
    "X_final_test_tfidf.npz",
    X_test_tfidf
)

save_npz(
    "X_final_train_hybrid.npz",
    X_train_hybrid
)

save_npz(
    "X_final_test_hybrid.npz",
    X_test_hybrid
)

# 11. Save feature extraction results

results = pd.DataFrame([
    {
        "feature_method": "TF-IDF",
        "training_samples": 3200,
        "testing_samples": 800,
        "feature_dimensions": 5000,
        "training_extraction_seconds":
            tfidf_training_time,
        "testing_extraction_seconds":
            tfidf_testing_time,
        "timing_scope":
            "TF-IDF fit-transform and transform"
    },
    {
        "feature_method": "SPECTER2",
        "training_samples": 3200,
        "testing_samples": 800,
        "feature_dimensions": 768,
        "training_extraction_seconds":
            np.nan,
        "testing_extraction_seconds":
            specter_testing_time,
        "timing_scope":
            "Training embeddings reused; "
            "testing extraction excludes model loading"
    },
    {
        "feature_method": "Optimized Hybrid",
        "training_samples": 3200,
        "testing_samples": 800,
        "feature_dimensions": 5768,
        "training_extraction_seconds":
            fusion_training_time,
        "testing_extraction_seconds":
            fusion_testing_time,
        "timing_scope":
            "Normalization and fusion only; "
            "excludes component extraction"
    }
])

results.to_csv(
    "final_feature_extraction_results.csv",
    index=False
)

# 12. Save feature fingerprints
# for final model training and evaluation.

feature_files = [
    "final_tfidf_vectorizer.pkl",
    "X_final_train_tfidf.npz",
    "X_final_test_tfidf.npz",
    "X_train_specter2.npy",
    "X_final_test_specter2.npy",
    "X_final_train_hybrid.npz",
    "X_final_test_hybrid.npz"
]

feature_manifest = {
    "training_data_sha256":
        file_sha256("training_data.csv"),

    "final_testing_data_sha256":
        file_sha256("final_testing_data.csv"),

    "final_testing_aligned_sha256":
        file_sha256("final_testing_aligned.csv"),

    "final_experiment_config_sha256":
        file_sha256("final_experiment_config.json"),

    "model_loading_seconds":
        model_loading_time,

    "feature_files": {
        filename: file_sha256(filename)

        for filename in feature_files
    }
}

with open(
    "final_feature_manifest.json",
    "w"
) as file:

    json.dump(
        feature_manifest,
        file,
        indent=4
    )

# 13. Final summary

total_time = (
    time.perf_counter() - start_time
)

print("\n" + "=" * 60)
print("FINAL FEATURE EXTRACTION SUMMARY")
print("=" * 60)

print("Training Samples:", len(train_df))
print("Fresh Testing Samples:", len(test_df))

print("TF-IDF Training:", X_train_tfidf.shape)
print("TF-IDF Testing:", X_test_tfidf.shape)

print("SPECTER2 Training:", X_train_specter.shape)
print("SPECTER2 Testing:", X_test_specter.shape)

print("Hybrid Training:", X_train_hybrid.shape)
print("Hybrid Testing:", X_test_hybrid.shape)

print("Dataset Fingerprints: PASS")
print("Feature Alignment: PASS")
print("Feature Values Valid: YES")
print("Final L2 Normalization: PASS")
print("Training SPECTER2 Embeddings Reused: YES")
print("TF-IDF Fitted on Testing Data: NO")
print("Existing Models Modified: NO")
print("Final Model Evaluation: NOT YET")

print(
    f"Total Execution Time: "
    f"{total_time:.2f} seconds"
)

print(
    f"Total Execution Time: "
    f"{total_time / 60:.2f} minutes"
)

print("\nAll final feature files saved.")
print("FINAL FEATURE EXTRACTION COMPLETED.")
