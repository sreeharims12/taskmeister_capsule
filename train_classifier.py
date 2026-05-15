"""
train_classifier.py
-------------------
Trains a lightweight toxic intent classifier using the Jigsaw dataset.
Uses TF-IDF + Logistic Regression (fast, CPU-friendly).
Saves the trained model to models/intent_classifier.pkl
"""

import pandas as pd
import numpy as np
import os
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# ── Paths ─────────────────────────────────────────────────────
TRAIN_CSV   = os.path.join(os.path.dirname(__file__), "train.csv")
MODELS_DIR  = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH  = os.path.join(MODELS_DIR, "intent_classifier.pkl")

os.makedirs(MODELS_DIR, exist_ok=True)

# ── Load Data ─────────────────────────────────────────────────
print("📂 Loading dataset...")
df = pd.read_csv(TRAIN_CSV)
print(f"   Total samples: {len(df)}")

# Create a single 'harmful' label
# A prompt is harmful if it is toxic, a threat, or severe_toxic
df["harmful"] = ((df["toxic"] == 1) | 
                 (df["threat"] == 1) | 
                 (df["severe_toxic"] == 1)).astype(int)

print(f"   Harmful samples : {df['harmful'].sum()}")
print(f"   Clean samples   : {(df['harmful'] == 0).sum()}")

# ── Prepare Data ──────────────────────────────────────────────
print("\n🔄 Preparing data...")
X = df["comment_text"].fillna("").values
y = df["harmful"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ── TF-IDF Vectorizer ─────────────────────────────────────────
print("🔢 Vectorizing text with TF-IDF...")
vectorizer = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1, 2),  # unigrams + bigrams
    strip_accents="unicode",
    lowercase=True,
    min_df=2
)

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec  = vectorizer.transform(X_test)

# ── Train Classifier ──────────────────────────────────────────
print("🤖 Training Logistic Regression classifier...")
clf = LogisticRegression(
    max_iter=1000,
    C=1.0,
    solver="lbfgs",
    n_jobs=-1
)
clf.fit(X_train_vec, y_train)

# ── Evaluate ──────────────────────────────────────────────────
print("\n📊 Evaluation Results:")
y_pred = clf.predict(X_test_vec)
print(classification_report(y_test, y_pred, target_names=["Clean", "Harmful"]))

# ── Save Model ────────────────────────────────────────────────
print("💾 Saving model...")
with open(MODEL_PATH, "wb") as f:
    pickle.dump({"vectorizer": vectorizer, "classifier": clf}, f)

print(f"✅ Model saved to: {MODEL_PATH}")
print("\n🎯 You can now run main.py — the classifier will screen prompts locally!")