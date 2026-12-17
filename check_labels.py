
import pandas as pd

# Load original dataset
df = pd.read_parquet("train-00000-of-00001.parquet")

# Display top 5 categories for each label
for label in sorted(df["label"].unique()):

    print("\nLabel:", label)

    category = df[df["label"] == label]

    print(category["primary_cat"].value_counts().head(5))

    print("-" * 35)
