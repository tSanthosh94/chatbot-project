from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import pickle

training_data = [
    ("update my mobile number to 9876543210", "update_mobile"),
    ("change my phone number to 9123456789", "update_mobile"),
    ("set my mobile as 9988776655", "update_mobile"),
    ("what is my mobile number?", "get_mobile"),
    ("show my contact number", "get_mobile"),
    ("hello", "greeting"),
    ("hi", "greeting"),
    ("bye", "goodbye"),
]

texts, labels = zip(*training_data)

vectorizer = CountVectorizer()
X = vectorizer.fit_transform(texts)
model = MultinomialNB()
model.fit(X, labels)

with open("chat_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model trained and saved!")