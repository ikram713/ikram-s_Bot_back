import json
import joblib
import os
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# -----------------------------
# Preprocessing helper
# -----------------------------
def clean_text(text):
    return text.lower().translate(str.maketrans("", "", string.punctuation))

# -----------------------------
# Load Data
# -----------------------------
with open("mydata.json", "r", encoding="utf-8") as f:
    data = json.load(f)

questions, answers, media_links, labels = [], [], [], []

for item in data:
    for q in item["questions"]:
        questions.append(clean_text(q))
        answers.append(item["answer"])
        media_links.append(item["media"])
        labels.append(item["category"])  # Use category instead of index

# -----------------------------
# Train or Load Model
# -----------------------------
MODEL_PATH = "chatbot_model.pkl"

if os.path.exists(MODEL_PATH):
    clf, vectorizer = joblib.load(MODEL_PATH)
else:
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
    X = vectorizer.fit_transform(questions)  # Convert text → features

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X, labels)

    joblib.dump((clf, vectorizer), MODEL_PATH)

# -----------------------------
# Chat Function
# -----------------------------
def chatbot(query):
    query_clean = clean_text(query)
    query_vec = vectorizer.transform([query_clean])  # Transform user query

    probs = clf.predict_proba(query_vec)[0]
    best_prob = max(probs)
    pred_label = clf.predict(query_vec)[0]

    # If confidence is too low → fallback
    if best_prob < 0.4:
        return {"answer": "❓ Sorry, I’m not sure about that.", "media": None}

    # Pick first matching answer for that category
    for i, lbl in enumerate(labels):
        if lbl == pred_label:
            return {"answer": answers[i], "media": media_links[i]}

    return {"answer": "❓ No answer found.", "media": None}

# -----------------------------
# Test / Chat Loop
# -----------------------------
if __name__ == "__main__":
    print("🤖 Improved IkramBot is ready! Type 'exit' to quit.\n")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break

        result = chatbot(user_input)
        print("\n🤖 IkramBot:")
        print("Answer:", result["answer"])
        if result["media"]:
            print("Media:", result["media"])
        print("-" * 40)
