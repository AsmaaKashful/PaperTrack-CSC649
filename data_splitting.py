
import pandas as pd
from sklearn.model_selection import train_test_split

# Load preprocessed dataset
df = pd.read_csv("preprocessed_data.csv")

# Separate input and output
X = df["text"]
y = df["label"]

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset size
print("Total dataset:", len(df))
print("Training dataset:", len(X_train))
print("Testing dataset:", len(X_test))

# Display category distribution
print("\nTraining category distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting category distribution:")
print(y_test.value_counts().sort_index())

# Save training dataset
train_data = pd.DataFrame({
    "text": X_train,
    "label": y_train
})

train_data.to_csv("training_data.csv", index=False)

# Save testing dataset
test_data = pd.DataFrame({
    "text": X_test,
    "label": y_test
})

test_data.to_csv("testing_data.csv", index=False)

print("\nDataset splitting completed!")
