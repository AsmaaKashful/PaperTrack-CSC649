
import time
import numpy as np
import pandas as pd
import torch

from transformers import AutoTokenizer
from adapters import AutoAdapterModel

print("=" * 60)
print("SPECTER2 PILOT TESTING")
print("=" * 60)

# 1. Configure processing device
device = torch.device("cpu")
torch.set_num_threads(6)

print("Selected Device:", device)
print("CPU Threads:", torch.get_num_threads())

# 2. Load dataset
df = pd.read_csv("research_papers_4000.csv")
train_df = pd.read_csv("training_data.csv")

print("\nDataset Columns:", df.columns.tolist())
print("Training Columns:", train_df.columns.tolist())

# 3. Select training samples
# Match the original title and abstract using the
# same preprocessing applied to the baseline dataset.

import re

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["cleaned_text"] = (
    df["title"].fillna("") + " " +
    df["abstract"].fillna("")
).apply(preprocess_text)

if "text" in train_df.columns:
    text_column = "text"
elif "cleaned_text" in train_df.columns:
    text_column = "cleaned_text"
elif "processed_text" in train_df.columns:
    text_column = "processed_text"
else:
    raise ValueError(
        "Training text column not identified. "
        "Please check the printed column names."
    )

train_texts = set(train_df[text_column].astype(str))

available = df[
    df["cleaned_text"].isin(train_texts)
]

if available["label"].value_counts().reindex(
    [0, 1, 2, 3], fill_value=0
).min() < 2:
    raise ValueError(
        "Unable to match enough training records. "
        "Check the original preprocessing method."
    )

samples = (
    available.groupby("label")
    .sample(n=2, random_state=42)
    .reset_index(drop=True)
)

print("\nNumber of Pilot Samples:", len(samples))
print(samples["label"].value_counts().sort_index())

# 4. Load pretrained SPECTER2
print("\nLoading SPECTER2 tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    "allenai/specter2_base"
)

print("Loading SPECTER2 base model...")

model = AutoAdapterModel.from_pretrained(
    "allenai/specter2_base"
)

print("Loading classification adapter...")

model.load_adapter(
    "allenai/specter2_classification",
    source="hf",
    load_as="classification",
    set_active=True
)


# Explicitly activate the classification adapter
model.set_active_adapters("classification")

model.to(device)
model.eval()

print("\n" + "=" * 60)
print("ADAPTER VERIFICATION")
print("=" * 60)

print("Active Adapters:", model.active_adapters)

if (
    model.active_adapters is None
    or "classification" not in model.active_adapters.flatten()
):
    raise RuntimeError(
        "Classification adapter is not active."
    )

print("Classification Adapter: ACTIVE")
print("SPECTER2 successfully loaded.")


# 5. Prepare title and abstract
documents = [
    str(title) + tokenizer.sep_token + str(abstract)
    for title, abstract in zip(
        samples["title"],
        samples["abstract"]
    )
]

# 6. Extract document embeddings
print("\nStarting feature extraction...")

start_time = time.perf_counter()

batch_size = 2
all_embeddings = []

for start in range(0, len(documents), batch_size):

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

    print(
        f"Processed "
        f"{min(start + batch_size, len(documents))}"
        f"/{len(documents)} papers"
    )

embeddings = np.concatenate(
    all_embeddings, axis=0
)

end_time = time.perf_counter()

# 7. Calculate processing time
total_time = end_time - start_time
average_time = total_time / len(documents)

estimated_minutes = (
    average_time * 4000
) / 60

# 8. Display results
print("\n" + "=" * 60)
print("PILOT TEST RESULTS")
print("=" * 60)

print("Number of Documents:", len(documents))
print("Embedding Shape:", embeddings.shape)
print("Features per Document:", embeddings.shape[1])

print(f"Total Processing Time: {total_time:.4f} seconds")

print(
    f"Average Time per Paper: "
    f"{average_time:.4f} seconds"
)

print(
    f"Estimated Time for 4000 Papers: "
    f"{estimated_minutes:.2f} minutes"
)

print("Contains NaN:", np.isnan(embeddings).any())
print("All Values Finite:", np.isfinite(embeddings).all())

print("\nFirst 10 Embedding Values:")
print(embeddings[0][:10])

# 9. Save pilot results
np.save(
    "specter2_pilot_embeddings.npy",
    embeddings
)

samples.to_csv(
    "specter2_pilot_samples.csv",
    index=False
)

results = pd.DataFrame([{
    "model": "SPECTER2",
    "device": str(device),
    "batch_size": batch_size,
    "number_of_documents": len(documents),
    "embedding_dimension": embeddings.shape[1],
    "total_processing_seconds": total_time,
    "average_seconds_per_paper": average_time,
    "estimated_minutes_4000": estimated_minutes
}])

results.to_csv(
    "specter2_pilot_results.csv",
    index=False
)

print("\nPilot results successfully saved.")
print("SPECTER2 pilot testing completed.")
