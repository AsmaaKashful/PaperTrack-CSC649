
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("research_papers_4000.csv")

# Combine title and abstract
df["text"] = df["title"] + " " + df["abstract"]

# Convert text to lowercase
df["text"] = df["text"].str.lower()

# Remove special characters
df["text"] = df["text"].str.replace(
    r"[^a-z0-9\s]", " ", regex=True
)

# Remove extra spaces
df["text"] = df["text"].str.replace(
    r"\s+", " ", regex=True
).str.strip()

# Display original and processed text
print("Before preprocessing:")
print(df["title"].iloc[0] + " " + df["abstract"].iloc[0])

print("\nAfter preprocessing:")
print(df["text"].iloc[0])

# Save preprocessed dataset
df[["text", "label"]].to_csv(
    "preprocessed_data.csv", index=False
)

print("\nFinal dataset size:", df[["text", "label"]].shape)

print("\nText preprocessing completed!")
