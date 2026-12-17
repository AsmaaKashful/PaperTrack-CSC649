
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load testing data
X_test = load_npz("X_test_tfidf.npz")

test_data = pd.read_csv("testing_data.csv")
y_test = test_data["label"]

# Load trained models
models = {
    "Naive Bayes": joblib.load("naive_bayes_model.pkl"),
    "SVM": joblib.load("svm_model.pkl"),
    "Logistic Regression": joblib.load(
        "logistic_regression_model.pkl"
    )
}

# Research track names
categories = [
    "Algorithms",
    "NLP and AI",
    "Systems and Infrastructure",
    "Computer Vision"
]

results = []

# Evaluate each model
for name, model in models.items():

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test, y_pred, average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, average="macro",
        zero_division=0
    )

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1-score : {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(
        y_test, y_pred,
        labels=[0, 1, 2, 3],
        target_names=categories,
        zero_division=0
    ))

    # Store evaluation results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1
    })

    # Generate confusion matrix
    cm = confusion_matrix(
        y_test, y_pred,
        labels=[0, 1, 2, 3]
    )

    plt.figure(figsize=(9, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=categories,
        yticklabels=categories
    )

    plt.title(name + " Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.xticks(rotation=25, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        filename + "_confusion_matrix.png",
        dpi=300
    )

    plt.close()

# Compare model performance
results_df = pd.DataFrame(results)

print("\nModel Performance Comparison:")
print(results_df.round(4).to_string(index=False))

# Save evaluation results
results_df.to_csv(
    "model_performance.csv", index=False
)

print("\nModel evaluation completed!")
