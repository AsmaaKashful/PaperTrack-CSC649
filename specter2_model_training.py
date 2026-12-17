
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.svm import LinearSVC
from sklearn.preprocessing import Normalizer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

print("=" * 60)
print("SPECTER2 + SVM MODEL DEVELOPMENT")
print("=" * 60)

# 1. Load SPECTER2 embeddings
X_train = np.load("X_train_specter2.npy")
X_test = np.load("X_test_specter2.npy")

# 2. Load original labels
train_df = pd.read_csv("training_data.csv")
test_df = pd.read_csv("testing_data.csv")

y_train = train_df["label"].to_numpy()
y_test = test_df["label"].to_numpy()

print("\nDATASET INFORMATION")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Labels:", y_train.shape)
print("Testing Labels:", y_test.shape)

# 3. Validate feature dimensions
assert X_train.shape == (len(y_train), 768)
assert X_test.shape == (len(y_test), 768)

assert np.isfinite(X_train).all()
assert np.isfinite(X_test).all()

# Verify aligned datasets against original splits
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

print("Feature and Label Validation: PASSED")

# 4. Define research track names
class_names = [
    "Algorithms",
    "NLP and Artificial Intelligence",
    "Systems and Infrastructure",
    "Computer Vision"
]

labels = [0, 1, 2, 3]

# 5. Build classification pipeline
# L2 normalization controls embedding magnitude
# before linear SVM classification.

model = Pipeline([
    ("normalizer", Normalizer(norm="l2")),
    ("svm", LinearSVC(
        C=1.0,
        random_state=42,
        max_iter=10000
    ))
])

print("\nMODEL CONFIGURATION")
print("Feature Extraction: SPECTER2")
print("Feature Dimensions: 768")
print("Normalization: L2")
print("Classifier: Linear SVM")
print("C Value: 1.0")

# 6. Train model
print("\nTraining SPECTER2 + SVM model...")

start_time = time.perf_counter()

model.fit(X_train, y_train)

training_time = time.perf_counter() - start_time

print("Model Training Completed")
print(f"Training Time: {training_time:.4f} seconds")

# 7. Generate predictions
start_time = time.perf_counter()

y_pred = model.predict(X_test)

prediction_time = time.perf_counter() - start_time

# 8. Evaluate classification performance
accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

correct = int(np.sum(y_test == y_pred))
incorrect = int(np.sum(y_test != y_pred))

print("\n" + "=" * 60)
print("MODEL EVALUATION RESULTS")
print("=" * 60)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Macro Precision: {precision * 100:.2f}%")
print(f"Macro Recall: {recall * 100:.2f}%")
print(f"Macro F1-Score: {f1 * 100:.2f}%")

print(f"Training Time: {training_time:.4f} seconds")
print(f"Prediction Time: {prediction_time:.4f} seconds")

print("Correct Predictions:", correct)
print("Incorrect Predictions:", incorrect)

# 9. Classification report
print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=class_names,
    digits=4,
    zero_division=0
))

# 10. Generate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

print("\nCONFUSION MATRIX")
print(cm)

short_names = [
    "Algorithms",
    "NLP & AI",
    "Systems",
    "Computer Vision"
]

fig, ax = plt.subplots(figsize=(9, 7))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=short_names
)

display.plot(
    cmap="Blues",
    ax=ax,
    values_format="d"
)

plt.title("SPECTER2 + SVM Confusion Matrix")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()

plt.savefig(
    "specter2_svm_confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# 11. Save trained model pipeline
joblib.dump(
    model,
    "specter2_svm_model.pkl"
)

# 12. Save evaluation results
results = pd.DataFrame([{
    "model": "SPECTER2 + SVM",
    "feature_dimension": X_train.shape[1],
    "accuracy": accuracy,
    "macro_precision": precision,
    "macro_recall": recall,
    "macro_f1_score": f1,
    "training_time_seconds": training_time,
    "prediction_time_seconds": prediction_time,
    "correct_predictions": correct,
    "incorrect_predictions": incorrect
}])

results.to_csv(
    "specter2_svm_results.csv",
    index=False
)

# 13. Save individual predictions
predictions = pd.DataFrame({
    "title": test_aligned["title"],
    "actual_label": y_test,
    "predicted_label": y_pred,
    "correct": y_test == y_pred
})

predictions.to_csv(
    "specter2_svm_predictions.csv",
    index=False
)

# 14. Save detailed classification report
report = classification_report(
    y_test,
    y_pred,
    labels=labels,
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    "specter2_svm_classification_report.csv"
)

print("\nAll model and evaluation files saved.")
print("SPECTER2 + SVM DEVELOPMENT COMPLETED.")
