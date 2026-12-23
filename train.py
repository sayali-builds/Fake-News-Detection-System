
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load Dataset
fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# Step 2: Add Labels
fake["label"] = 0
true["label"] = 1

# Step 3: Combine Datasets
data = pd.concat([fake, true], ignore_index=True)

# Step 4: Prepare News Content
data["content"] = (
    data["title"].fillna("") + " " +
    data["text"].fillna("")
)

# Remove empty news records
data = data[data["content"].str.strip() != ""]

# Step 5: Shuffle Dataset
data = data.sample(frac=1, random_state=42)

# Step 6: Select Input and Output
X = data["content"]
y = data["label"]

# Step 7: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 8: Convert Text into Numbers
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

X_train_vector = vectorizer.fit_transform(X_train)
X_test_vector = vectorizer.transform(X_test)

# Step 9: Train Machine Learning Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vector, y_train)

# Step 10: Test Model
prediction = model.predict(X_test_vector)

accuracy = accuracy_score(y_test, prediction)

print("\n===== MODEL TRAINING RESULTS =====")
print("Model Training Completed!")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        prediction,
        target_names=["Fake News", "Real News"]
    )
)

# Step 11: Save Model and Vectorizer
with open("fake_news_model.pkl", "wb") as file:
    pickle.dump((model, vectorizer), file)

print("\nModel Saved Successfully!")
