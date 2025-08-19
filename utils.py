import re
import joblib
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Load model and vectorizer
model = joblib.load("model/spam_classifier_model.pkl")
vectorizer = joblib.load("model/tfidf_vectorizer.pkl")

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = [word for word in text.split() if word not in ENGLISH_STOP_WORDS]
    return ' '.join(words)

def predict_email(text):
    clean_text = preprocess_text(text)
    tfidf = vectorizer.transform([clean_text])
    prediction = model.predict(tfidf)[0]
    proba = model.predict_proba(tfidf)[0]
    return prediction, max(proba) * 100
