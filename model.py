import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Training dataset (built-in)
data = {
    "text": [
        "Verify your bank account now",
        "Update your password immediately",
        "Click here to claim your free prize",
        "Your package has been shipped",
        "Meeting scheduled for tomorrow",
        "Urgent security alert",
        "Confirm your payment details",
        "Happy birthday wishes",
        "Lunch meeting today",
        "Account suspended, verify now"
    ],
    "label": [
        1, 1, 1, 0, 0,
        1, 1, 0, 0, 1
    ]  # 1 = Phishing, 0 = Safe
}

df = pd.DataFrame(data)

# Vectorization
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["text"])
y = df["label"]

# Train model
model = LogisticRegression()
model.fit(X, y)

# Save model and vectorizer
joblib.dump(model, "phishing_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("Phishing AI Model and Vectorizer saved successfully!")


