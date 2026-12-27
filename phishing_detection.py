
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset
data = pd.read_csv("email_dataset.csv")

data = data.dropna(subset=["text", "label"])
data["text"] = data["text"].astype(str)

# Convert labels into numbers
data["label"] = data["label"].astype(str).str.lower().str.strip()

data["label"] = data["label"].map({
    "safe": 0,
    "legitimate": 0,
    "ham": 0,
    "0": 0,
    "phishing": 1,
    "spam": 1,
    "1": 1
})

data = data.dropna(subset=["label"])
data["label"] = data["label"].astype(int)

# 2. Extract Additional Email Features
def extract_features(emails):
    features = []

    for email in emails:
        email = str(email).lower()

        urls = len(re.findall(r'https?://|www\.', email))
        keywords = sum(email.count(word) for word in [
            "urgent", "verify", "password", "bank",
            "account", "click", "login", "suspended",
            "prize", "free", "confirm"
        ])

        length = len(email)
        exclamations = email.count("!")
        numbers = sum(char.isdigit() for char in email)

        features.append([
            urls, keywords, length,
            exclamations, numbers
        ])

    return np.array(features)


# 3. Prepare Input and Output
X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create Machine Learning Model
model = Pipeline([
    ("features", FeatureUnion([
        ("text", TfidfVectorizer(
            stop_words="english",
            max_features=5000,
            ngram_range=(1, 2)
        )),
        ("extra", Pipeline([
            ("extract", FunctionTransformer(
                extract_features, validate=False
            )),
            ("scale", StandardScaler(with_mean=False))
        ]))
    ])),
    ("classifier", MultinomialNB())
])

# 5. Train Model
print("Training Phishing Detection Model...")

model.fit(X_train, y_train)

# 6. Test Model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test, y_pred,
    target_names=["Safe", "Phishing"],
    zero_division=0
))

# 7. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Safe", "Phishing"],
    yticklabels=["Safe", "Phishing"]
)

plt.title("Phishing Email Detection - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()

# 8. Test a New Email
def check_email(email):
    prediction = model.predict([email])[0]

    if prediction == 1:
        print("\nResult: PHISHING EMAIL")
    else:
        print("\nResult: SAFE EMAIL")

sample_email = """
URGENT! Your bank account is suspended.
Click here to verify your password immediately:
http://example.com/login
"""

check_email(sample_email)

# 9. Save Trained Model
joblib.dump(model, "phishing_model.pkl")

print("\nModel saved successfully!")
print("Project Completed!")
