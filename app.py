from flask import Flask, request, jsonify, render_template
import pickle, re
from pymongo import MongoClient
import os

MONGO_URI = os.getenv("MONGO_URI")
client = MongoClient(MONGO_URI)
db = client["chatbotdb"]
users = db["users"]

model = pickle.load(open("chat_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

app = Flask(__name__)

users.update_one(
    {"name": "Santhosh"},
    {"$setOnInsert": {"email": "santhosh@mail.com", "mobile": "9876543210"}},
    upsert=True
)

def update_mobile(new_mobile):
    users.update_one({"name": "Santhosh"}, {"$set": {"mobile": new_mobile}})
    return f"✅ Mobile updated to {new_mobile}"

def get_mobile():
    user = users.find_one({"name": "Santhosh"})
    return f"📱 Your mobile is {user['mobile']}" if user else "No user found."

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message")
    X_test = vectorizer.transform([user_input])
    intent = model.predict(X_test)[0]

    if intent == "update_mobile":
        match = re.search(r"\b\d{10}\b", user_input)
        if match:
            return jsonify({"reply": update_mobile(match.group())})
        else:
            return jsonify({"reply": "❌ Please provide a valid 10-digit number."})
    elif intent == "get_mobile":
        return jsonify({"reply": get_mobile()})
    elif intent == "greeting":
        return jsonify({"reply": "🤖 Hello!"})
    elif intent == "goodbye":
        return jsonify({"reply": "👋 Goodbye!"})
    else:
        return jsonify({"reply": "❓ I didn't understand."})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)