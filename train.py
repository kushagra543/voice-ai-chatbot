# train.py
import json
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from preprocess import clean_text
with open("data/intents.json", "r", encoding="utf-8") as f:
    data = json.load(f)



texts = []
labels = []

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        texts.append(clean_text(pattern))
        labels.append(intent["tag"])

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))
pickle.dump(model, open("model/chatbot_model.pkl", "wb"))

print("✅ Model trained successfully")
