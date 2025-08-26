from flask import Flask, render_template, request
import pickle
import re
import numpy as np

# --- Load saved model & vectorizer ---
with open("best_spam_model.pkl", "rb") as f:
    best_model = pickle.load(f)

with open("tfidf_vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

# --- Flask app ---
app = Flask(__name__)

# --- Text cleaning function ---
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "<URL>", text)
    text = re.sub(r"\+?\d{10,13}", "<PHONE>", text)
    text = re.sub(r"\d+", "<NUM>", text)
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# --- Prediction function with confidence ---
def predict_sms(message):
    cleaned = clean_text(message)
    features = tfidf.transform([cleaned])
    
    # Prediction
    prediction = best_model.predict(features)[0]
    
    # Confidence / probability
    if hasattr(best_model, "predict_proba"):
        confidence = best_model.predict_proba(features)[0][prediction]
    else:
        # For SVM with probability=True
        confidence = best_model.decision_function(features)[0]
        confidence = 1 / (1 + np.exp(-confidence))  # sigmoid to convert to probability
    
    label = "Spam" if prediction == 1 else "Ham"
    return label, confidence

# --- Routes ---
@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    confidence = None
    message_text = ""
    
    if request.method == "POST":
        message_text = request.form.get("message", "").strip()
        if message_text:  # only predict if input is not empty
            result, confidence = predict_sms(message_text)
            confidence = round(confidence * 100, 2)  # percentage
    
    return render_template("index.html", result=result, confidence=confidence, message_text=message_text)

if __name__ == "__main__":
    app.run(debug=True)