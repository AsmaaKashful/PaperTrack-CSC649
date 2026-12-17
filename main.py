

import pandas as pd

# Load dataset
df = pd.read_parquet("train-00000-of-00001.parquet")

# Display first 5 rows
print("First 5 rows:")
print(df.head())

# Check dataset size
print("\nDataset size:")
print(df.shape)

# Check column names
print("\nColumn names:")
print(df.columns.tolist())

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Check duplicate papers
print("\nDuplicate papers:")
print(df.duplicated(subset=["title", "abstract"]).sum())

# Check category distribution
print("\nCategory distribution:")
print(df["label"].value_counts())
