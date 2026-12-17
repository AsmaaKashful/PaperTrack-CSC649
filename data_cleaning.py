
import pandas as pd

# Load original dataset
df = pd.read_parquet("train-00000-of-00001.parquet")

print("Original dataset size:", len(df))

# Select required columns
df = df[["title", "abstract", "label"]].copy()

# Remove missing values
df = df.dropna()

# Remove unnecessary spaces
df["title"] = df["title"].str.strip()
df["abstract"] = df["abstract"].str.strip()

# Remove empty text
df = df[(df["title"] != "") & (df["abstract"] != "")]

# Remove duplicate papers
df = df.drop_duplicates(subset=["title", "abstract"])

print("Dataset after cleaning:", len(df))

# Select 1000 papers from each category
df_sample = df.groupby("label").sample(
    n=1000,
    random_state=42
)

# Shuffle dataset
df_sample = df_sample.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# Display final dataset size
print("\nFinal dataset size:", df_sample.shape)

# Display category distribution
print("\nCategory distribution:")
print(df_sample["label"].value_counts().sort_index())

# Save dataset as CSV
df_sample.to_csv("research_papers_4000.csv", index=False)

print("\nDataset successfully saved!")
