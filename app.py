from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import torch
from transformers import BertTokenizer, BertForSequenceClassification

# === 1. Flask app and CORS ===
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # ✅ Allow all origins for local testing

# === 2. Load Model and Label Encoder ===
MODEL_PATH = "./bert_multiclass_model"
LABEL_ENCODER_PATH = "./label_encoder.pkl"

# Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

# Load label encoder
with open(LABEL_ENCODER_PATH, "rb") as f:
    label_encoder = pickle.load(f)

print("✅ Model and label encoder loaded successfully!")

# === 3. Analyze endpoint ===
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.json
    message = data.get("message", "")

    # Tokenize and predict
    inputs = tokenizer(message, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        pred = torch.argmax(outputs.logits, dim=1).item()
        label = label_encoder.inverse_transform([pred])[0]

    return jsonify({"result": label})

# === 4. Run the app ===
if __name__ == "__main__":
    app.run(host="127.0.0.1",port=5000,debug=True)
