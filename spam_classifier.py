import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("spam.csv", sep="\t", names=["label", "message"])

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Features and labels
X = df["message"]
y = df["label"]

# Convert text to numbers (IMPROVED)
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(X)

# Split data (added random_state for consistency)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Accuracy
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy*100:.2f}%")

# User input
user_input = input("Enter message: ")
input_vector = vectorizer.transform([user_input])

prediction = model.predict(input_vector)

# Output
if prediction[0] == 1:
    print("Prediction: SPAM ❌")
else:
    print("Prediction: NOT SPAM ✅")