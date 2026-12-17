
import pandas as pd
import joblib
import time

from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression

# Load TF-IDF training data
X_train = load_npz("X_train_tfidf.npz")

# Load training labels
train_data = pd.read_csv("training_data.csv")
y_train = train_data["label"]

# Initialize machine learning models
models = {
    "Naive Bayes": MultinomialNB(),
    "SVM": LinearSVC(random_state=42),
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    )
}

# Model filenames
filenames = {
    "Naive Bayes": "naive_bayes_model.pkl",
    "SVM": "svm_model.pkl",
    "Logistic Regression": "logistic_regression_model.pkl"
}

# Train each model
for name, model in models.items():

    print("\nTraining", name)

    start_time = time.time()

    model.fit(X_train, y_train)

    end_time = time.time()

    # Save trained model
    joblib.dump(model, filenames[name])

    print("Training completed!")
    print("Training time:",
          round(end_time - start_time, 4), "seconds")
    print("Model saved:", filenames[name])

print("\nAll models successfully trained!")
