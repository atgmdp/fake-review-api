from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__)
CORS(app)

model = joblib.load("fake_review_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    review = data["review"]

    review_vector = vectorizer.transform([review])
    prediction = model.predict(review_vector)[0]

    # Confidence (safe handling)
    if hasattr(model, "predict_proba"):
        confidence = max(model.predict_proba(review_vector)[0]) * 100
    else:
        confidence = None

    result = "Fake Review" if prediction == 0 else "Genuine Review"

    return jsonify({
        "prediction": result,
        "confidence": round(confidence, 2) if confidence else "N/A"
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

