
import pandas as pd

print("=" * 60)
print("DATASET AUDIT AND VALIDATION")
print("STEP 9.1 - ORIGINAL DATASET INSPECTION")
print("=" * 60)

# 1. Load original dataset
df = pd.read_parquet(
    "train-00000-of-00001.parquet"
)

# 2. Dataset overview
print("\nDATASET OVERVIEW")
print("Total Rows:", len(df))
print("Total Columns:", len(df.columns))

print("\nCOLUMN NAMES")
for column in df.columns:
    print("-", column)

# 3. Column data types
print("\nDATA TYPES")
print(df.dtypes)

# 4. Missing values
print("\nMISSING VALUES")
print(df.isnull().sum())

# 5. Exact duplicates
print("\nDUPLICATE ANALYSIS")
print("Exact Duplicate Rows:", df.duplicated().sum())

# 6. Inspect sample records
print("\nSAMPLE RECORDS")

for column in df.columns:
    print(f"\nColumn: {column}")

    for value in df[column].head(3):
        print(str(value)[:300])

# 7. Label distribution
if "label" in df.columns:
    print("\nLABEL DISTRIBUTION")
    print(df["label"].value_counts().sort_index())

# 8. Primary category distribution
if "primary_cat" in df.columns:
    print("\nPRIMARY CATEGORY DISTRIBUTION")
    print(df["primary_cat"].value_counts())

# 9. Paper identity checking
if "arxiv_id" in df.columns:
    print("\nPAPER IDENTITY ANALYSIS")
    print("Total Paper IDs:", len(df["arxiv_id"]))

    print(
        "Unique Paper IDs:",
        df["arxiv_id"].nunique()
    )

    print(
        "Duplicate Paper IDs:",
        df["arxiv_id"].duplicated().sum()
    )

    print("\nSample Paper IDs:")
    print(df["arxiv_id"].head(10).to_string(index=False))

# 10. Publication date metadata checking
date_columns = [
    col for col in df.columns
    if any(
        keyword in col.lower()
        for keyword in [
            "date",
            "year",
            "published",
            "updated",
            "created",
            "submitted",
            "timestamp"
        ]
    )
]

print("\nPUBLICATION DATE METADATA")

if date_columns:
    print("Date-related columns:", date_columns)

    for column in date_columns:
        print(f"\nColumn: {column}")
        print(df[column].head(5))
else:
    print("No explicit publication date column found.")

# 11. Multi-category metadata checking
print("\nMULTI-CATEGORY METADATA")

if "all_cats" in df.columns:
    print("Category metadata available: YES")
    print("\nSample category values:")
    print(df["all_cats"].head(10).to_string(index=False))

    print("\nCategory value type:")
    print(type(df["all_cats"].iloc[0]))
else:
    print("Category metadata available: NO")

print("\n" + "=" * 60)
print("ORIGINAL DATASET INSPECTION COMPLETED")
print("=" * 60)
