"""
toxic_classifier.py
-------------------
Local toxic/harmful intent classifier.
Loads the pre-trained model and screens prompts
BEFORE sending to Groq — saves API calls.
"""

import pickle
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "intent_classifier.pkl")

# Load model once at module level
print("🔍 Loading local classifier model...")
with open(MODEL_PATH, "rb") as f:
    model_data = pickle.load(f)

vectorizer  = model_data["vectorizer"]
classifier  = model_data["classifier"]
print("✅ Classifier loaded.")


def screen_prompt(prompt: str) -> dict:
    """
    Screens a prompt locally using the trained classifier.

    Returns:
        dict with:
          - is_harmful: bool
          - confidence: float (0.0 to 1.0)
          - recommendation: 'allow' | 'block'
    """
    vec = vectorizer.transform([prompt])
    prediction = classifier.predict(vec)[0]
    probability = classifier.predict_proba(vec)[0]

    harmful_confidence = round(float(probability[1]), 4)

    return {
        "is_harmful": bool(prediction == 1),
        "confidence": harmful_confidence,
        "recommendation": "block" if prediction == 1 else "allow"
    }