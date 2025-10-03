from flask import Flask, request, jsonify
from flask_cors import CORS
import json
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

app = Flask(__name__)
CORS(app)

# -----------------------------
# Load Data
# -----------------------------
with open("mydata.json", "r", encoding="utf-8") as f:
    data = json.load(f)

questions = []
answers = []
media_links = []

for item in data:
    for q in item["questions"]:
        questions.append(q)
        answers.append(item["answer"])
        media_links.append(item["media"])

# -----------------------------
# ML Model
# -----------------------------
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(questions)
clf = LogisticRegression()
clf.fit(X, list(range(len(answers))))

# -----------------------------
# Greeting Patterns
# -----------------------------
GREETING_PATTERNS = [
    r'\b(hello|hi|hey|hola|greetings|good morning|good afternoon|good evening)\b',
    r'\b(howdy|what\'s up|sup|yo|hi there|hello there)\b',
    r'\b(namaste|salaam|bonjour|ciao|hallo)\b'
]

GREETING_RESPONSES = [
   "Hello there! 👋 I'm Ikram's personal assistant! What would you like to know about Ikram? You can ask about his skills, projects, or interests!",
    "Hi! 😊 I'm here to tell you all about Ikram! What would you like to know about him? For example: 'What are Ikram's skills?' or 'Tell me about Ikram's projects'",
    "Hey! 🎉 Welcome! I'm Ikram's chatbot. What can I tell you about Ikram today? Feel free to ask about his background, expertise, or achievements!",
    "Greetings! 🌟 I'm Ikram's AI assistant. What would you like to learn about Ikram? You could ask about his education, work experience, or technical skills!"
]

# -----------------------------
# Chat Function with Greeting Detection
# -----------------------------
def is_greeting(message):
    """Check if the message is a greeting"""
    message_lower = message.lower().strip()
    
    # Check for greeting patterns
    for pattern in GREETING_PATTERNS:
        if re.search(pattern, message_lower, re.IGNORECASE):
            return True
    
    # Additional simple checks
    greeting_words = ['hello', 'hi', 'hey', 'hola', 'howdy', 'greetings']
    if any(word in message_lower for word in greeting_words):
        return True
    
    return False

def get_greeting_response():
    """Return a random greeting response"""
    import random
    return random.choice(GREETING_RESPONSES)

def chatbot(query):
    # First check if it's a greeting
    if is_greeting(query):
        return {
            "answer": get_greeting_response(),
            "media": None,
            "type": "greeting"
        }
    
    # Otherwise, use the ML model
    try:
        query_vec = vectorizer.transform([query])
        pred_idx = clf.predict(query_vec)[0]
        
        response = answers[pred_idx]
        media = media_links[pred_idx]
        
        return {
            "answer": response,
            "media": media,
            "type": "standard"
        }
    except Exception as e:
        # Fallback response if ML model fails
        return {
            "answer": "I understand you're saying something, but I'm still learning! Could you try rephrasing that?",
            "media": None,
            "type": "fallback"
        }

# -----------------------------
# API Routes
# -----------------------------
@app.route('/api/chat', methods=['POST'])
def chat_endpoint():
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({
                "status": "error",
                "message": "No message provided"
            }), 400
        
        # Get chatbot response
        result = chatbot(user_message)
        return jsonify({
            "status": "success",
            "answer": result["answer"],
            "media": result["media"],
            "type": result["type"]
        })
        
    except Exception as e:
        return jsonify({
            "status": "error",
            "message": f"Internal server error: {str(e)}"
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "message": "Chatbot API is running",
        "questions_loaded": len(questions),
        "greeting_responses": len(GREETING_RESPONSES)
    })

if __name__ == '__main__':
    print("🤖 IkramBot API Server Starting...")
    print(f"📊 Loaded {len(questions)} training questions")
    print(f"👋 Configured {len(GREETING_RESPONSES)} greeting responses")
    print("🚀 Server running on http://localhost:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)