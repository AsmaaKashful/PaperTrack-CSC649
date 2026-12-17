
import re
import time
import numpy as np
import pandas as pd
import torch

from tqdm import tqdm
from scipy.sparse import load_npz
from transformers import AutoTokenizer
from adapters import AutoAdapterModel

print("=" * 60)
print("FULL SPECTER2 FEATURE EXTRACTION")
print("=" * 60)

# 1. Configure device
device = torch.device("cpu")
torch.set_num_threads(6)

batch_size = 2

print("Device:", device)
print("CPU Threads:", torch.get_num_threads())
print("Batch Size:", batch_size)

# 2. Load original and split datasets
df = pd.read_csv("research_papers_4000.csv")
train_df = pd.read_csv("training_data.csv")
test_df = pd.read_csv("testing_data.csv")

print("\nOriginal Dataset:", df.shape)
print("Training Dataset:", train_df.shape)
print("Testing Dataset:", test_df.shape)

# 3. Reproduce original preprocessing
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text



df["text"] = (
    df["title"].fillna("") + " " +
    df["abstract"].fillna("")
).apply(preprocess_text)

# 4. Validate unique matching keys
if df.duplicated(subset=["text", "label"]).any():
    raise ValueError(
        "Duplicate matching keys detected. "
        "Dataset alignment requires investigation."
    )

# 5. Match original title and abstract
# Preserve exact training and testing row order
def align_original_data(split_df):

    aligned = split_df[["text", "label"]].merge(
        df[["text", "label", "title", "abstract"]],
        on=["text", "label"],
        how="left",
        sort=False,
        validate="many_to_one",
        indicator=True
    )

    if not aligned["_merge"].eq("both").all():
        raise ValueError(
            "Some records could not be matched."
        )

    if len(aligned) != len(split_df):
        raise ValueError("Dataset length mismatch.")

    if not np.array_equal(
        aligned["text"].to_numpy(),
        split_df["text"].to_numpy()
    ):
        raise ValueError("Text order mismatch.")

    if not np.array_equal(
        aligned["label"].to_numpy(),
        split_df["label"].to_numpy()
    ):
        raise ValueError("Label order mismatch.")

    return aligned.drop(columns="_merge")


train_aligned = align_original_data(train_df)
test_aligned = align_original_data(test_df)

print("\nDATA ALIGNMENT VERIFICATION")
print("Training Alignment: PASSED")
print("Testing Alignment: PASSED")

# Check for overlapping text across splits
overlap = set(train_df["text"]).intersection(
    set(test_df["text"])
)

if overlap:
    raise ValueError(
        f"Data leakage risk: {len(overlap)} "
        "overlapping texts detected."
    )

print("Train-Test Text Overlap:", len(overlap))

# 6. Check existing TF-IDF dimensions
X_train_tfidf = load_npz("X_train_tfidf.npz")
X_test_tfidf = load_npz("X_test_tfidf.npz")

assert X_train_tfidf.shape[0] == len(train_aligned)
assert X_test_tfidf.shape[0] == len(test_aligned)

print("\nExisting TF-IDF Features")
print("Training:", X_train_tfidf.shape)
print("Testing:", X_test_tfidf.shape)

# 7. Load pretrained SPECTER2
print("\nLoading SPECTER2...")

tokenizer = AutoTokenizer.from_pretrained(
    "allenai/specter2_base"
)

model = AutoAdapterModel.from_pretrained(
    "allenai/specter2_base"
)

model.load_adapter(
    "allenai/specter2_classification",
    source="hf",
    load_as="classification",
    set_active=True
)

model.set_active_adapters("classification")
model.to(device)
model.eval()

assert model.active_adapters is not None
assert "classification" in model.active_adapters.flatten()

print("Active Adapters:", model.active_adapters)
print("SPECTER2 Successfully Loaded")

# 8. Define feature extraction function
def extract_embeddings(data, dataset_name):

    documents = [
        str(title) + tokenizer.sep_token + str(abstract)
        for title, abstract in zip(
            data["title"],
            data["abstract"]
        )
    ]

    all_embeddings = []
    start_time = time.perf_counter()

    print(f"\nExtracting {dataset_name} embeddings...")

    for start in tqdm(
        range(0, len(documents), batch_size),
        desc=dataset_name,
        unit="batch"
    ):

        batch = documents[start:start + batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)

        with torch.inference_mode():
            outputs = model(**inputs)

        embeddings = outputs.last_hidden_state[:, 0, :]

        all_embeddings.append(
            embeddings.cpu().numpy()
        )

    embeddings = np.concatenate(
        all_embeddings,
        axis=0
    ).astype(np.float32)

    elapsed_time = time.perf_counter() - start_time

    if embeddings.shape != (len(data), 768):
        raise ValueError("Unexpected embedding shape.")

    if not np.isfinite(embeddings).all():
        raise ValueError("Invalid embedding values.")

    print(f"\n{dataset_name} Extraction Completed")
    print("Embedding Shape:", embeddings.shape)
    print(f"Processing Time: {elapsed_time:.4f} seconds")
    print("Contains NaN:", np.isnan(embeddings).any())

    return embeddings, elapsed_time


# 9. Extract training embeddings
X_train_specter2, train_time = extract_embeddings(
    train_aligned,
    "Training"
)

# Save immediately after training extraction
np.save(
    "X_train_specter2.npy",
    X_train_specter2
)

print("Training embeddings saved.")

# 10. Extract testing embeddings
X_test_specter2, test_time = extract_embeddings(
    test_aligned,
    "Testing"
)

np.save(
    "X_test_specter2.npy",
    X_test_specter2
)

print("Testing embeddings saved.")

# 11. Save aligned datasets
train_aligned.to_csv(
    "specter2_training_aligned.csv",
    index=False
)

test_aligned.to_csv(
    "specter2_testing_aligned.csv",
    index=False
)

# 12. Save extraction performance
total_time = train_time + test_time

results = pd.DataFrame([
    {
        "dataset": "Training",
        "documents": len(train_aligned),
        "features": 768,
        "processing_seconds": train_time,
        "seconds_per_document": (
            train_time / len(train_aligned)
        )
    },
    {
        "dataset": "Testing",
        "documents": len(test_aligned),
        "features": 768,
        "processing_seconds": test_time,
        "seconds_per_document": (
            test_time / len(test_aligned)
        )
    }
])

results.to_csv(
    "specter2_extraction_results.csv",
    index=False
)

# 13. Final summary
print("\n" + "=" * 60)
print("FINAL FEATURE EXTRACTION SUMMARY")
print("=" * 60)

print("Training Features:", X_train_specter2.shape)
print("Testing Features:", X_test_specter2.shape)

print("Training Labels:", len(train_aligned))
print("Testing Labels:", len(test_aligned))

print(f"Total Time: {total_time:.4f} seconds")
print(f"Total Time: {total_time / 60:.2f} minutes")

print(
    "Average Time per Paper:",
    round(total_time / len(df), 4),
    "seconds"
)

print("Training Values Valid:",
      np.isfinite(X_train_specter2).all())

print("Testing Values Valid:",
      np.isfinite(X_test_specter2).all())

print("\nAll files successfully saved.")
print("SPECTER2 FEATURE EXTRACTION COMPLETED.")
