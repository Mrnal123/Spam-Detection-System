# BUILD_PLAN.md - Spam Message Detection System

## 1. Project Goal & Overview
The Spam Message Detection System is a complete Machine Learning solution built to classify text messages (SMS, Emails, Notifications) into **Spam** or **Not Spam (Ham)**.

---

## 2. Machine Learning Pipeline Architecture

```
                  Raw Input Text Message
                            │
                            ▼
                   Data Preprocessing
        (Lower Casing, Punctuation Removal, 
         Stopword Filtering, Porter Stemming)
                            │
                            ▼
                   TF-IDF Vectorizer
         (Convert Text -> Numerical Matrix)
                            │
                            ▼
              Multinomial Naive Bayes Model
                            │
                            ▼
                    Prediction Engine
                            │
                            ▼
         Class Output + Confidence Score (%)
```

---

## 3. Key Components & Implementation Details

### A. Preprocessing (`preprocessing.py`)
- **Lower Casing**: Normalizes all incoming text to lowercase.
- **Punctuation Removal**: Filters out non-alphanumeric characters and symbols using regular expressions.
- **Tokenization**: Breaks text into individual word tokens.
- **Stopword Removal**: Removes common non-informative English stop words using NLTK's corpus with an offline fallback dictionary.
- **Stemming**: Converts words to root forms (e.g., `winning` -> `win`) using NLTK's `PorterStemmer`.

### B. Dataset Acquisition & Preparation (`train.py`)
- Source: UCI Machine Learning Repository (SMS Spam Collection dataset: 5,574 messages).
- Format: Tab-separated file (`ham` / `spam` labels with message body).
- Fallback: Automated zip extraction and embedded dataset fallback for offline operation.

### C. Feature Engineering & Vectorization (`train.py`)
- Vectorizer: `TfidfVectorizer` (Term Frequency-Inverse Document Frequency).
- Max Features: 3,000 top n-grams (unigrams & bigrams).
- Train/Test Split: 80% Training, 20% Testing (stratified split).

### D. Model Training & Benchmarking (`train.py`)
- Primary Algorithm: `MultinomialNB(alpha=0.2)`
- Benchmarks: Logistic Regression & Random Forest Classifier.
- Metrics Evaluated:
  - Accuracy Score
  - Precision Score
  - Recall Score
  - F1 Score
  - Confusion Matrix & Classification Report
- Serialization: Models saved to `models/spam_model.pkl` and `models/vectorizer.pkl` via `joblib`.

### E. Prediction Module (`predict.py`)
- `SpamPredictor` class loads model artifacts.
- Methods: `predict(text)` and `predict_batch(messages)`.
- Returns prediction status (`SPAM` / `NOT SPAM`), probabilities, cleaned text, and key extracted vocabulary terms.

### F. User Interface (`app.py`)
- Framework: Streamlit.
- Features:
  - Custom CSS glassmorphism theme with vibrant status banners.
  - Interactive test inputs with 4 preset 1-click sample message buttons.
  - Live probability gauge bar and token breakdown.
  - Model metrics dashboard with confusion matrix visualization & benchmark table.
  - Batch message analyzer with CSV table view.

---

## 4. Execution Roadmap

1. Install Dependencies: `pip install -r requirements.txt`
2. Train Machine Learning Model: `python train.py`
3. Test Standalone Predictor: `python predict.py`
4. Launch Streamlit Application: `streamlit run app.py`
