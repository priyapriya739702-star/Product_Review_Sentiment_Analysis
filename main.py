import pandas as pd
import numpy as np

# Step 1: Load training dataset
train_data = pd.read_csv("train.csv")

# Step 2: Load testing dataset
test_data = pd.read_csv("test.csv")

# Step 3: Display first 5 rows
print("TRAINING DATASET")
print(train_data.head())

print("\nTESTING DATASET")
print(test_data.head())

# Step 4: Check dataset shape
print("\nTraining Dataset Shape:")
print(train_data.shape)

print("\nTesting Dataset Shape:")
print(test_data.shape)

# Step 5: Check column names
print("\nColumn Names:")
print(train_data.columns)

# Step 6: Check missing values
print("\nMissing Values:")
print(train_data.isnull().sum())

# Step 7: Check sentiment labels
print("\nSentiment Distribution:")
print(train_data["label"].value_counts())

# STEP 8: DATA CLEANING

# Remove duplicate rows
train_data = train_data.drop_duplicates()
test_data = test_data.drop_duplicates()

# Remove missing values
train_data = train_data.dropna()
test_data = test_data.dropna()

# Convert text into lowercase
train_data["review_text"] = train_data["review_text"].str.lower()
test_data["review_text"] = test_data["review_text"].str.lower()

# Remove extra spaces
train_data["review_text"] = train_data["review_text"].str.strip()
test_data["review_text"] = test_data["review_text"].str.strip()

# Display cleaned data
print("\nCLEANED TRAINING DATA")
print(train_data.head())

print("\nCLEANED TESTING DATA")
print(test_data.head())

# Check missing values
print("\nMissing Values:")
print(train_data.isnull().sum())

# Check duplicates
print("\nDuplicate Reviews:")
print(train_data.duplicated().sum())

# Final dataset shape
print("\nFinal Training Shape:", train_data.shape)
print("Final Testing Shape:", test_data.shape)

# STEP 9: TF-IDF VECTORIZATION

from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(max_features=5000)

# Convert training reviews into numerical values
X_train = tfidf.fit_transform(train_data["review_text"])

# Convert testing reviews into numerical values
X_test = tfidf.transform(test_data["review_text"])

# Store sentiment labels
y_train = train_data["label"]
y_test = test_data["label"]

# Display vectorized data
print("\nTF-IDF VECTORIZATION")

print("Training Features Shape:", X_train.shape)
print("Testing Features Shape:", X_test.shape)

print("\nTraining Labels Shape:", y_train.shape)
print("Testing Labels Shape:", y_test.shape)

# STEP 10: MODEL TRAINING

from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear"
)

# Train the model
model.fit(X_train, y_train)

print("\nMODEL TRAINING COMPLETED!")

# Predict testing dataset
y_pred = model.predict(X_test)

print("\nMODEL PREDICTION COMPLETED!")

# Display first 10 predictions
print("\nFirst 10 Predictions:")

for i in range(10):
    print("Actual:", y_test.iloc[i],
          "| Predicted:", y_pred[i])

# STEP 11: NEW REVIEW PREDICTION

# Create new customer reviews
new_reviews = [
    "This product is amazing. I love it!",
    "Very bad quality. I am disappointed.",
    "Excellent product. Worth buying.",
    "I hate this product. Very poor quality."
]

# Convert new reviews into numerical values
new_reviews_vector = tfidf.transform(new_reviews)

# Predict sentiment
predictions = model.predict(new_reviews_vector)

# Display results
print("\nNEW REVIEW PREDICTIONS")

for review, sentiment in zip(new_reviews, predictions):
    print("\nReview:", review)
    print("Predicted Sentiment:", sentiment)

    # STEP 12: MODEL EVALUATION

from sklearn.metrics import accuracy_score
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Calculate F1-score
f1 = f1_score(
    y_test,
    y_pred,
    pos_label="positive"
)

# Display results
print("\nMODEL EVALUATION")

print("Accuracy:", round(accuracy * 100, 2), "%")
print("F1-Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    y_pred,
    labels=["negative", "positive"]
))

# STEP 13: SAVE TRAINED MODEL

import joblib

# Save the trained model
joblib.dump(model, "sentiment_model.pkl")

# Save the TF-IDF vectorizer
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")