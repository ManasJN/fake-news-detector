import streamlit as st
import joblib
from predict import predict_news
from data_preprocessing import load_vectorizer

# Load model and vectorizer
MODEL_PATH = "models/logistic_regression.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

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