import os
import joblib
from preprocessing import clean_text

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
MODEL_PATH = os.path.join(MODELS_DIR, 'spam_model.pkl')
VECTORIZER_PATH = os.path.join(MODELS_DIR, 'vectorizer.pkl')

class SpamPredictor:
    def __init__(self, model_path=MODEL_PATH, vectorizer_path=VECTORIZER_PATH):
        """Initializes predictor by loading serialized ML artifacts."""
        if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
            raise FileNotFoundError(
                "Model or vectorizer file missing! Please run 'python train.py' first."
            )

        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)

    def predict(self, message: str) -> dict:
        """
        Predicts whether a message is Spam or Not Spam (Ham).
        
        Args:
            message (str): Raw input message text.
            
        Returns:
            dict containing:
            - prediction: 'SPAM' or 'NOT SPAM'
            - is_spam: bool
            - spam_probability: float (0.0 to 100.0)
            - ham_probability: float (0.0 to 100.0)
            - cleaned_text: preprocessed message string
            - keywords: list of extracted keywords present in vectorizer vocabulary
        """
        if not message or not message.strip():
            return {
                "prediction": "NOT SPAM",
                "is_spam": False,
                "spam_probability": 0.0,
                "ham_probability": 100.0,
                "cleaned_text": "",
                "keywords": []
            }

        # Step 1: Preprocess text
        cleaned = clean_text(message)

        if not cleaned:
            return {
                "prediction": "NOT SPAM",
                "is_spam": False,
                "spam_probability": 0.0,
                "ham_probability": 100.0,
                "cleaned_text": "",
                "keywords": []
            }

        # Step 2: Vectorize preprocessed text
        vectorized = self.vectorizer.transform([cleaned]).toarray()

        # Step 3: Predict class and probabilities
        pred = self.model.predict(vectorized)[0]
        probabilities = self.model.predict_proba(vectorized)[0]

        ham_prob = round(float(probabilities[0]) * 100, 2)
        spam_prob = round(float(probabilities[1]) * 100, 2)

        is_spam = bool(pred == 1)

        # Step 4: Extract keywords present in vocab
        feature_names = self.vectorizer.get_feature_names_out()
        words_in_text = cleaned.split()
        keywords = [word for word in words_in_text if word in set(feature_names)]

        return {
            "prediction": "SPAM" if is_spam else "NOT SPAM",
            "is_spam": is_spam,
            "spam_probability": spam_prob,
            "ham_probability": ham_prob,
            "cleaned_text": cleaned,
            "keywords": keywords
        }

    def predict_batch(self, messages: list[str]) -> list[dict]:
        """Predicts spam/ham status for a list of messages."""
        return [self.predict(msg) for msg in messages]

if __name__ == "__main__":
    predictor = SpamPredictor()

    test_messages = [
        "Congratulations! You've won a $1000 gift card. Call 0800-123-456 now to claim your prize!",
        "Hey John, are we meeting at the cafe at 4 PM today?",
        "URGENT: Your account password has expired. Click http://login-verify.com immediately."
    ]

    print("\n--- STANDALONE PREDICTION TEST ---")
    for msg in test_messages:
        res = predictor.predict(msg)
        print(f"\nMessage:    {msg}")
        print(f"Prediction: {res['prediction']} (Spam Prob: {res['spam_probability']}%)")
        print(f"Keywords:   {res['keywords']}")
