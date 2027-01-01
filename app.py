
import streamlit as st
import joblib

# Load the trained model
model = joblib.load("sentiment_model.pkl")

# Load the TF-IDF vectorizer
tfidf = joblib.load("tfidf_vectorizer.pkl")

# Application title
st.title("Product Review Sentiment Analyzer")

st.write("Enter your product review below to predict its sentiment.")

# Get review from user
review = st.text_area("Enter Product Review:")

# Predict sentiment
if st.button("Analyze Sentiment"):

    if review.strip() == "":
        st.warning("Please enter a review.")

    else:
        review_vector = tfidf.transform([review])

        prediction = model.predict(review_vector)

        if prediction[0] == "positive":
            st.success("Predicted Sentiment: POSITIVE 😊")

        else:
            st.error("Predicted Sentiment: NEGATIVE 😞")
