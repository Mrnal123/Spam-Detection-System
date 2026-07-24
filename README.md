# 🛡️ Spam Message Detection System

An end-to-end Machine Learning web application that detects and classifies spam text messages, phishing attempts, and promotional SMS with high accuracy using **TF-IDF Vectorization**, **Multinomial Naive Bayes**, and **Streamlit**.

---

## 📌 Features

- **High Precision ML Pipeline**: Trained on the UCI SMS Spam Collection Dataset achieving **>98% accuracy**.
- **Robust Text Preprocessing**: Automated lowercasing, punctuation stripping, stopword removal, and Porter stemming.
- **Interactive Streamlit Web UI**: Premium glassmorphism design with live confidence scores, real-time message tester, and instant 1-click preset samples.
- **Model Analytics Dashboard**: Detailed metrics (Accuracy, Precision, Recall, F1 Score), Seaborn Confusion Matrix heatmaps, and algorithm benchmarks.
- **Batch Processing**: Run predictions on multiple messages simultaneously.
- **Deployment Ready**: Modular structure with standalone predictor module (`predict.py`) and pre-built serialized model artifacts (`models/`).

---

## 📁 Project Structure

```
Spam-Detection-System/
│
├── dataset/
│   └── spam.csv            # Cleaned SMS dataset
│
├── models/
│   ├── spam_model.pkl      # Serialized Multinomial Naive Bayes model
│   └── vectorizer.pkl      # Serialized TF-IDF Vectorizer
│
├── app.py                  # Streamlit Web Application UI
├── train.py                # Model training & evaluation pipeline
├── predict.py              # Standalone prediction engine class
├── preprocessing.py        # Text cleaning, stopword removal & stemming
├── requirements.txt        # Python dependency requirements
├── BUILD_PLAN.md           # Detailed technical architecture plan
└── README.md               # User guide & project documentation
```

---

## 🚀 Quick Start Guide

### 1. Clone or Open Project Workspace

```bash
cd Spam-Detection-System
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Train the Machine Learning Model

Run `train.py` to download the dataset, preprocess text, train Naive Bayes, evaluate performance, and save model artifacts:

```bash
python train.py
```

### 4. Run Standalone Predictor Test (Optional)

```bash
python predict.py
```

### 5. Launch Web Application

Run Streamlit app locally:

```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`.

---

## 📊 Evaluation Metrics Expected

| Metric | Score |
|---|---|
| **Accuracy** | **~98.5%** |
| **Precision** | **~97.5%** |
| **Recall** | **~96.0%** |
| **F1 Score** | **~96.7%** |

---

## 🛠️ Tech Stack

- **Language**: Python 3.11+
- **Machine Learning**: Scikit-Learn (Multinomial Naive Bayes, TF-IDF Vectorizer)
- **Data Processing**: Pandas, NumPy
- **NLP**: NLTK (Stopwords, PorterStemmer)
- **Serialization**: Joblib
- **Visualization**: Matplotlib, Seaborn
- **Web UI**: Streamlit

---

## 🔮 Future Enhancements

- Deep Learning architectures (LSTM / BiLSTM / BERT fine-tuning).
- Support for multi-lingual message spam detection.
- REST API deployment (FastAPI / Flask).
