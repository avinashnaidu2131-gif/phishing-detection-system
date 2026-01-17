import os
import joblib
from flask import Flask, render_template, request
from datetime import datetime

app = Flask(__name__)

# Load model files safely
MODEL_PATH = os.getenv("MODEL_PATH", "phishing_model.pkl")
VECTORIZER_PATH = os.getenv("VECTORIZER_PATH", "vectorizer.pkl")

model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

scan_logs = []

@app.route("/", methods=["GET", "POST"])
def dashboard():
    prediction = None
    confidence = None
    threat = None

    if request.method == "POST":
        text = request.form["text"]

        vect_text = vectorizer.transform([text])
        result = model.predict(vect_text)[0]
        prob = model.predict_proba(vect_text)[0]

        confidence = round(max(prob) * 100, 2)

        if result == 1:
            prediction = "Phishing Detected"
            threat = "High"
        else:
            prediction = "Safe Content"
            threat = "Low"

        scan_logs.insert(0, {
            "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "input": text[:40] + "...",
            "status": prediction,
            "confidence": f"{confidence}%"
        })

    return render_template(
        "dashboard.html",
        prediction=prediction,
        confidence=confidence,
        threat=threat,
        logs=scan_logs[:10]
    )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))



