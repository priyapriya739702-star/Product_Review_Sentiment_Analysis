import joblib

# Load saved model
model = joblib.load("sentiment_model.pkl")

# Load TF-IDF vectorizer
tfidf = joblib.load("tfidf_vectorizer.pkl")

print("PRODUCT REVIEW SENTIMENT ANALYZER")

while True:

    review = input("\nEnter your product review: ")

    if review.lower() == "exit":
        print("Thank you!")
        break

    # Convert review into numerical values
    review_vector = tfidf.transform([review])

    # Predict sentiment
    prediction = model.predict(review_vector)

    print("\nPredicted Sentiment:", prediction[0])