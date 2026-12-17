
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz

# Load training and testing datasets
train_data = pd.read_csv("training_data.csv")
test_data = pd.read_csv("testing_data.csv")

# Extract input text
X_train = train_data["text"]
X_test = test_data["text"]

# Initialize TF-IDF Vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)

# Fit and transform training data
X_train_tfidf = tfidf.fit_transform(X_train)

# Transform testing data
X_test_tfidf = tfidf.transform(X_test)

# Display matrix dimensions
print("Training TF-IDF shape:", X_train_tfidf.shape)
print("Testing TF-IDF shape:", X_test_tfidf.shape)

# Display number of features
print("\nTotal features:", len(tfidf.get_feature_names_out()))

# Display example features
print("\nExample features:")
print(tfidf.get_feature_names_out()[:20])

# Save TF-IDF vectorizer
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

# Save transformed datasets
save_npz("X_train_tfidf.npz", X_train_tfidf)
save_npz("X_test_tfidf.npz", X_test_tfidf)

print("\nTF-IDF feature extraction completed!")
