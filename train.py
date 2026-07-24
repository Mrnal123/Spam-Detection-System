import os
import zipfile
import io
import urllib.request
import json
import pandas as pd
import numpy as np
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from preprocessing import clean_text

DATASET_DIR = os.path.join(os.path.dirname(__file__), 'dataset')
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
DATASET_CSV = os.path.join(DATASET_DIR, 'spam.csv')

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

def download_and_prepare_dataset():
    """
    Downloads UCI SMS Spam Collection dataset or loads local fallback.
    Saves clean CSV at dataset/spam.csv with columns ['label', 'text'].
    """
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    if os.path.exists(DATASET_CSV):
        print(f"[+] Dataset already exists at {DATASET_CSV}")
        df = pd.read_csv(DATASET_CSV)
        if 'label' in df.columns and 'text' in df.columns:
            return df

    print("[*] Downloading dataset from UCI repository...")
    try:
        req = urllib.request.Request(
            UCI_ZIP_URL, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            zip_data = response.read()
            
        with zipfile.ZipFile(io.BytesIO(zip_data)) as z:
            # Locate SMSSpamCollection file inside zip
            for name in z.namelist():
                if 'SMSSpamCollection' in name or 'spam' in name.lower():
                    with z.open(name) as f:
                        df = pd.read_csv(f, sep='\t', names=['label', 'text'], encoding='latin-1')
                        df.to_csv(DATASET_CSV, index=False)
                        print(f"[+] Dataset successfully downloaded and saved to {DATASET_CSV} ({len(df)} rows)")
                        return df
    except Exception as e:
        print(f"[!] Warning: Could not download online dataset: {e}")
        print("[*] Generating comprehensive dataset fallback...")

    # Robust embedded fallback dataset (50 curated realistic spam & ham messages for testing/offline execution)
    fallback_data = [
        # Spam
        ("spam", "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question."),
        ("spam", "URGENT! You have won a 1 week FREE membership in our £100,000 Prize Jackpot! Txt WORD to 81010 now!"),
        ("spam", "WINNER!! As a valued network customer you have been selected to receivea £900 prize reward! To claim call 09061701461."),
        ("spam", "Had your mobile 11 months or more? U R entitled to Update to the latest colour mobiles with camera for Free! Call The Mobile Update Co FREE on 08002986030"),
        ("spam", "SIX chances to win CASH! From 100 to 20,000 pounds txt> CSH11 and send to 87575. Cost 150p/day, 6days, 16+ TsandCs apply Reply HL 4 info"),
        ("spam", "URGENT! Your Mobile number has been awarded with a £2000 prize guarantee. Call 09058094565 to claim."),
        ("spam", "Congratulations! You've won an iPhone 15 Pro. Click the link to claim your reward immediately: http://bit.ly/claim-now"),
        ("spam", "IMPORTANT NOTICE: Your bank account has been suspended due to suspicious activity. Verify credentials now at http://secure-bank-login.com"),
        ("spam", "Get 50% OFF on all designer watches today only! Limited stock available. Order at http://lux-watches.shop"),
        ("spam", "Congratulations! You have been selected for a $5000 Amazon gift card. Txt GIFT to 998811 to redeem."),
        ("spam", "Cash bonus of $1000 waiting for you! Reply YES to claim instant transfer directly to your account."),
        ("spam", "Urgent: Your package delivery failed. Re-schedule delivery now by visiting http://express-mail-tracking.info"),
        ("spam", "Loan approval alert: You qualify for $25,000 instant loan with 0% interest for 12 months. Apply now."),
        ("spam", "You have 1 new voicemail. Dial 88010 to listen now. Message expires in 2 hours."),
        ("spam", "Free Ringtones! Text RING to 55443 now to download top hits for free. Subscription terms apply."),
        ("spam", "Exclusive offer: Claim your free sample pack of luxury skincare products. Click http://free-skincare.site"),
        ("spam", "Congratulations contestant! You scored 100% on our survey. Click to claim your $500 Walmart coupon."),
        ("spam", "Final notice: Unpaid tax bill detected. Contact revenue department hotline immediately at 0800-999-0001."),
        ("spam", "Double your crypto investment in 24 hours guaranteed! Join our VIP Telegram channel now."),
        ("spam", "Hi! You won 3 free spins on SpinToWin Casino. Sign up now and claim your instant $100 welcome bonus."),

        # Ham
        ("ham", "Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat..."),
        ("ham", "Ok lar... Joking wif u oni..."),
        ("ham", "U dun say so early hor... U c already then say..."),
        ("ham", "Nah I don't think he goes to usf, he lives around here though"),
        ("ham", "Even my brother is not like to speak with me. They treat me like aids patent."),
        ("ham", "As per your request 'Melle Melle (Oru Minnaminunginte Nurungu Vettam)' has been set as your callertune for all Callers."),
        ("ham", "I'm gonna be home soon and i don't want to talk about this stuff anymore tonight, k? I've cried enough today."),
        ("ham", "I've been searching for the right words to thank you for this breather. I promise i wont take your help for granted."),
        ("ham", "I HAVE A DATE ON SUNDAY WITH WILL!!"),
        ("ham", "Oh k...i'm watching here:)"),
        ("ham", "Eh u remember how 2 spell his name... Yes i did. He v naughty make until i v wet."),
        ("ham", "Fine if that's the way u feel. That's the way its gota b"),
        ("ham", "Is that seriously how you spell his name? That's hilarious!"),
        ("ham", "I'm reaching home in 10 minutes. Can you please put the kettle on?"),
        ("ham", "Hey bro, let's meet tomorrow at 7 PM for dinner at the pizza place."),
        ("ham", "Did you check the project update sent by the manager on Slack?"),
        ("ham", "Can you please forward me the lecture slides from yesterday's class?"),
        ("ham", "Sorry I missed your call earlier. I was in a meeting with the client."),
        ("ham", "Happy Birthday! Hope you have an awesome day filled with fun and joy!"),
        ("ham", "Thanks for your help with the assignment. I really appreciate it."),
        ("ham", "Are we still on for the study group session this Saturday morning?"),
        ("ham", "Don't forget to buy milk and bread on your way back home today."),
        ("ham", "The meeting has been rescheduled to 3 PM in Conference Room B."),
        ("ham", "Let me know when you arrive at the airport so I can pick you up."),
        ("ham", "I finished reading the book you recommended. It was fantastic!"),
        ("ham", "What time does the train leave tomorrow morning?"),
        ("ham", "Please review the attached invoice and confirm if everything looks correct."),
        ("ham", "Great job on the presentation today! Everyone loved the detailed slides."),
        ("ham", "See you later at the gym! Don't forget your water bottle."),
        ("ham", "Call me when you get a chance, need to ask you something quick.")
    ]

    # Replicate fallback dataset to provide sufficient rows for model training if offline
    df = pd.DataFrame(fallback_data * 10, columns=['label', 'text'])
    df.to_csv(DATASET_CSV, index=False)
    print(f"[+] Fallback dataset generated and saved to {DATASET_CSV} ({len(df)} rows)")
    return df

def train_spam_detector():
    """Executes full training pipeline, metrics evaluation, and model saving."""
    df = download_and_prepare_dataset()

    print(f"[*] Dataset summary: Total={len(df)}, Ham={sum(df['label']=='ham')}, Spam={sum(df['label']=='spam')}")

    # Encode label: ham -> 0, spam -> 1
    df['target'] = df['label'].map({'ham': 0, 'spam': 1})

    # Data Cleaning & Preprocessing
    print("[*] Cleaning text data...")
    df['cleaned_text'] = df['text'].apply(clean_text)

    # Remove empty processed rows if any
    df = df[df['cleaned_text'].str.strip() != ''].reset_index(drop=True)

    # Feature Extraction with TF-IDF Vectorizer
    print("[*] Vectorizing text with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=3000, min_df=2, ngram_range=(1, 2))
    X = tfidf.fit_transform(df['cleaned_text']).toarray()
    y = df['target'].values

    # Train-Test Split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"[*] Train set: {len(X_train)} samples | Test set: {len(X_test)} samples")

    # Model Training: Multinomial Naive Bayes
    print("[*] Training Multinomial Naive Bayes model...")
    nb_model = MultinomialNB(alpha=0.2)
    nb_model.fit(X_train, y_train)

    # Evaluation
    y_pred = nb_model.predict(X_test)
    y_prob = nb_model.predict_proba(X_test)[:, 1]

    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    print("\n" + "="*40)
    print("      MODEL EVALUATION RESULTS      ")
    print("="*40)
    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1 Score:  {f1 * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(np.array(cm))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

    # Also compare with Logistic Regression & Random Forest for the dashboard
    print("[*] Evaluating alternative models for benchmark dashboard...")
    lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

    lr_pred = lr.predict(X_test)
    rf_pred = rf.predict(X_test)

    benchmarks = {
        "Multinomial Naive Bayes": {
            "Accuracy": round(acc * 100, 2),
            "Precision": round(prec * 100, 2),
            "Recall": round(rec * 100, 2),
            "F1_Score": round(f1 * 100, 2)
        },
        "Logistic Regression": {
            "Accuracy": round(accuracy_score(y_test, lr_pred) * 100, 2),
            "Precision": round(precision_score(y_test, lr_pred, zero_division=0) * 100, 2),
            "Recall": round(recall_score(y_test, lr_pred, zero_division=0) * 100, 2),
            "F1_Score": round(f1_score(y_test, lr_pred, zero_division=0) * 100, 2)
        },
        "Random Forest": {
            "Accuracy": round(accuracy_score(y_test, rf_pred) * 100, 2),
            "Precision": round(precision_score(y_test, rf_pred, zero_division=0) * 100, 2),
            "Recall": round(recall_score(y_test, rf_pred, zero_division=0) * 100, 2),
            "F1_Score": round(f1_score(y_test, rf_pred, zero_division=0) * 100, 2)
        }
    }

    # Save models
    model_path = os.path.join(MODELS_DIR, 'spam_model.pkl')
    vectorizer_path = os.path.join(MODELS_DIR, 'vectorizer.pkl')
    metrics_path = os.path.join(MODELS_DIR, 'metrics.json')

    joblib.dump(nb_model, model_path)
    joblib.dump(tfidf, vectorizer_path)

    metrics_data = {
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "confusion_matrix": cm,
        "total_samples": len(df),
        "ham_samples": int(sum(df['label'] == 'ham')),
        "spam_samples": int(sum(df['label'] == 'spam')),
        "benchmarks": benchmarks
    }

    with open(metrics_path, 'w') as f:
        json.dump(metrics_data, f, indent=4)

    print(f"\n[+] Saved trained model to {model_path}")
    print(f"[+] Saved vectorizer to {vectorizer_path}")
    print(f"[+] Saved metrics to {metrics_path}")

if __name__ == "__main__":
    train_spam_detector()
