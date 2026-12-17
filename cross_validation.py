
import pandas as pd

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

# Load training dataset only
df = pd.read_csv("training_data.csv")

X = df["text"]
y = df["label"]

# Initialize models
models = {
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(random_state=42),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

# Initialize 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

for name, model in models.items():

    # TF-IDF and model pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            stop_words="english"
        )),
        ("model", model)
    ])

    # Perform cross-validation
    scores = cross_val_score(
        pipeline,
        X,
        y,
        cv=cv,
        scoring="f1_macro"
    )

    print("\nModel:", name)
    print("Fold scores:", scores.round(4))
    print("Mean F1-score:", round(scores.mean(), 4))
    print("Standard deviation:", round(scores.std(), 4))

    results.append({
        "Model": name,
        "Mean F1-score": scores.mean(),
        "Standard Deviation": scores.std()
    })

# Compare results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "Mean F1-score",
    ascending=False
)

print("\nCross-Validation Results:")
print(results_df.round(4).to_string(index=False))

print("\nBest model:", results_df.iloc[0]["Model"])

# Save results
results_df.to_csv(
    "cross_validation_results.csv",
    index=False
)

print("\nCross-validation completed!")
