import joblib
import os
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "sentiment_model.pkl")

print(f"Loading model from: {MODEL_PATH}")
model = joblib.load(MODEL_PATH)

def normalize_text(s):
    if not isinstance(s, str):
        s = "" if not s else str(s)
    s = s.lower()
    s = re.sub(r"<[^>]+>", " ", s)
    s = re.sub(r"http\S+|www\.\S+", " ", s)
    s = re.sub(r"(.)\1{2,}", r"\1\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# Test các câu tiêu cực
test_cases = [
    "The service was terrible, waited 3 hours for oil change.",
    "Worst car ever, breaks down all the time",
    "Horrible experience, would not recommend",
    "Poor quality, very disappointed",
    "Great car, love it!",
    "Excellent service and quality",
    "It's okay, nothing special"
]

print("\n" + "="*70)
print("KIỂM TRA MODEL SENTIMENT")
print("="*70)

for text in test_cases:
    clean = normalize_text(text)
    pred = model.predict([clean])[0]
    probs = model.predict_proba([clean])[0]
    prob_dict = dict(zip(model.classes_, probs))
    
    print(f"\nText: {text}")
    print(f"➜ Prediction: {pred.upper()}")
    print(f"  Negative: {prob_dict.get('negative', 0):.1%}")
    print(f"  Neutral:  {prob_dict.get('neutral', 0):.1%}")
    print(f"  Positive: {prob_dict.get('positive', 0):.1%}")
