import streamlit as st
import joblib
import os
from predict import predict_news
from data_preprocessing import load_vectorizer

# Get base directory (important for Streamlit Cloud)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "logistic_regression.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "tfidf_vectorizer.pkl")

# Load model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = load_vectorizer(VECTORIZER_PATH)

st.title("🇮🇳 Indian Fake News Detector")
st.write("Enter a news headline or article below:")

user_input = st.text_area("News Text")

if st.button("Check News"):
    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:
        result = predict_news(user_input, model, vectorizer)

        if "error" in result:
            st.error(result["error"])
        else:
            st.subheader("Prediction")
            st.success(result["prediction"])

            st.subheader("Confidence")
            st.write(f"{result['confidence']}%")

            st.write("Probability Breakdown:")
            st.write(f"Real: {result['real_prob']}%")
            st.write(f"Fake: {result['fake_prob']}%")
