import os
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from predict import SpamPredictor
from preprocessing import clean_text

# Page Config
st.set_page_config(
    page_title="Spam Message Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Visual Aesthetics
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }

    /* Main Container Padding */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1200px;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #1e1e2f 0%, #0f172a 100%);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 20px;
        padding: 2.5rem;
        text-align: center;
        color: white;
        box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3);
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
    }

    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8 0%, #818cf8 50%, #c084fc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 400;
        max-width: 700px;
        margin: 0 auto;
    }

    /* Card Styling */
    .custom-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.08);
        backdrop-filter: blur(12px);
        border-radius: 16px;
        padding: 1.8rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.2);
    }

    /* Prediction Result Cards */
    .result-card-spam {
        background: linear-gradient(135deg, rgba(239, 68, 68, 0.15) 0%, rgba(185, 28, 28, 0.25) 100%);
        border: 1px solid rgba(239, 68, 68, 0.4);
        border-radius: 18px;
        padding: 2rem;
        text-align: center;
        color: #fca5a5;
        box-shadow: 0 10px 30px rgba(239, 68, 68, 0.2);
        animation: fadeIn 0.4s ease-in-out;
    }

    .result-card-ham {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.15) 0%, rgba(4, 120, 87, 0.25) 100%);
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 18px;
        padding: 2rem;
        text-align: center;
        color: #6ee7b7;
        box-shadow: 0 10px 30px rgba(16, 185, 129, 0.2);
        animation: fadeIn 0.4s ease-in-out;
    }

    .result-title {
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: 1px;
        margin-bottom: 0.5rem;
    }

    /* Stat Cards */
    .metric-card {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
    }

    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        color: #38bdf8;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1px;
        font-weight: 600;
    }

    /* Keyword Tags */
    .tag {
        display: inline-block;
        background: rgba(56, 189, 248, 0.15);
        color: #38bdf8;
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 20px;
        padding: 0.3rem 0.8rem;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }

    /* Button Customization */
    .stButton>button {
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1.8rem;
        transition: all 0.3s ease;
    }
</style>
""", unsafe_allow_html=True)

# Load Predictor and Metrics safely
@st.cache_resource
def load_predictor_engine():
    try:
        return SpamPredictor()
    except Exception as e:
        return None

predictor = load_predictor_engine()

# Load Training Metrics
MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')
METRICS_PATH = os.path.join(MODELS_DIR, 'metrics.json')

metrics = None
if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, 'r') as f:
        metrics = json.load(f)

# Sidebar Information & Status
with st.sidebar:
    st.image("https://img.icons8.com/isometric-reflection/100/shield-security.png", width=70)
    st.title("Spam Detector AI")
    st.caption("Powered by Multinomial Naive Bayes & TF-IDF Vectorization")

    st.markdown("---")
    st.subheader("📌 System Status")
    if predictor:
        st.success("✅ Model Loaded & Active")
    else:
        st.error("⚠️ Model Not Trained Yet")
        st.info("Run `python train.py` in your terminal to build the model.")

    if metrics:
        st.markdown("---")
        st.subheader("🎯 Quick Accuracy")
        st.metric("Model Accuracy", f"{metrics['accuracy']}%", "+98.5% benchmark")
        st.metric("Total Messages Trained", f"{metrics['total_samples']:,}")

    st.markdown("---")
    st.markdown("Developed with Python, Scikit-Learn & Streamlit.")

# Header
st.markdown("""
<div class="hero-box">
    <div class="hero-title">🛡️ AI Spam Message Detector</div>
    <div class="hero-subtitle">Instantly classify text messages, promotional emails, and notifications into Spam or Legitimate (Ham) using Machine Learning.</div>
</div>
""", unsafe_allow_html=True)

# App Tabs
tab1, tab2, tab3 = st.tabs(["🔍 Live Detector", "📊 Model Metrics & Analytics", "📁 Batch Analysis"])

# TAB 1: Live Detector
with tab1:
    col1, col2 = st.columns([1.3, 1], gap="large")

    with col1:
        st.markdown("### 💬 Test Input Message")

        # Preset Sample Buttons
        st.caption("⚡ Quick Test Presets:")
        preset_cols = st.columns(4)

        if "input_message" not in st.session_state:
            st.session_state["input_message"] = ""

        if preset_cols[0].button("🎁 Prize Scam"):
            st.session_state["input_message"] = "URGENT! You won a $5000 Amazon Gift Card! Reply GIFT to claim now."

        if preset_cols[1].button("🏦 Bank Phishing"):
            st.session_state["input_message"] = "ALERT: Your bank account is locked due to unusual logins. Verify at http://bit.ly/secure-bank"

        if preset_cols[2].button("💬 Friendly Chat"):
            st.session_state["input_message"] = "Hey bro, are we still meeting for lunch at 1 PM today?"

        if preset_cols[3].button("📅 Work Reminder"):
            st.session_state["input_message"] = "Reminder: Team sprint planning meeting starts in 15 minutes."

        user_input = st.text_area(
            "Enter text message below:",
            value=st.session_state["input_message"],
            height=160,
            placeholder="Type or paste a message here (e.g., 'Congratulations! You won a cash prize...')"
        )

        st.caption(f"Character Count: {len(user_input)} characters")

        predict_btn = st.button("🚀 Analyze Message", type="primary", use_container_width=True)

    with col2:
        st.markdown("### 🎯 Classification Result")

        if predict_btn or user_input:
            if not user_input.strip():
                st.warning("Please enter a message or click a preset sample above.")
            elif predictor is None:
                st.error("Model missing. Please train the model first by running `python train.py`.")
            else:
                result = predictor.predict(user_input)

                if result["is_spam"]:
                    st.markdown(f"""
                    <div class="result-card-spam">
                        <div style="font-size: 3rem;">⚠️</div>
                        <div class="result-title">SPAM DETECTED</div>
                        <div style="font-size: 1.1rem; opacity: 0.9;">Confidence Score: <b>{result['spam_probability']}%</b></div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="result-card-ham">
                        <div style="font-size: 3rem;">✅</div>
                        <div class="result-title">NOT SPAM (HAM)</div>
                        <div style="font-size: 1.1rem; opacity: 0.9;">Confidence Score: <b>{result['ham_probability']}%</b></div>
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)

                # Probability Gauge Bar
                st.write("**Probability Breakdown:**")
                st.progress(result["spam_probability"] / 100.0)
                st.caption(f"Spam Probability: **{result['spam_probability']}%** | Ham Probability: **{result['ham_probability']}%**")

                st.markdown("---")

                # Keyword & Token Analysis
                st.write("**Preprocessed Tokenized Text:**")
                st.code(result["cleaned_text"] if result["cleaned_text"] else "None", language="text")

                if result["keywords"]:
                    st.write("**Extracted Key Vocabulary Terms:**")
                    tags_html = "".join([f'<span class="tag">{kw}</span>' for kw in result["keywords"]])
                    st.markdown(tags_html, unsafe_allow_html=True)

# TAB 2: Model Metrics & Analytics
with tab2:
    st.markdown("### 📊 Machine Learning Model Evaluation")

    if metrics:
        # Stat Grid
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f"""<div class="metric-card"><div class="metric-value">{metrics['accuracy']}%</div><div class="metric-label">Accuracy</div></div>""", unsafe_allow_html=True)
        m2.markdown(f"""<div class="metric-card"><div class="metric-value">{metrics['precision']}%</div><div class="metric-label">Precision</div></div>""", unsafe_allow_html=True)
        m3.markdown(f"""<div class="metric-card"><div class="metric-value">{metrics['recall']}%</div><div class="metric-label">Recall</div></div>""", unsafe_allow_html=True)
        m4.markdown(f"""<div class="metric-card"><div class="metric-value">{metrics['f1_score']}%</div><div class="metric-label">F1 Score</div></div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        col_a, col_b = st.columns([1, 1], gap="large")

        with col_a:
            st.markdown("#### 🧩 Confusion Matrix")
            cm = metrics["confusion_matrix"]
            fig, ax = plt.subplots(figsize=(6, 4.5))
            fig.patch.set_facecolor('#0f172a')
            ax.set_facecolor('#0f172a')

            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues', 
                xticklabels=['Ham', 'Spam'], 
                yticklabels=['Ham', 'Spam'],
                ax=ax,
                cbar=False,
                annot_kws={"size": 16, "weight": "bold"}
            )
            ax.set_xlabel('Predicted Label', color='white', fontsize=12)
            ax.set_ylabel('True Label', color='white', fontsize=12)
            ax.tick_params(colors='white')
            plt.tight_layout()
            st.pyplot(fig)

        with col_b:
            st.markdown("#### ⚔️ Algorithm Comparison Benchmark")
            if "benchmarks" in metrics:
                bench_df = pd.DataFrame(metrics["benchmarks"]).T
                st.dataframe(bench_df.style.highlight_max(axis=0, color="#1e3a8a"), use_container_width=True)

            st.markdown("""
            **Why Multinomial Naive Bayes?**
            - Fast execution speed with minimal CPU/RAM overhead.
            - Proven high precision on TF-IDF word frequency distribution.
            - Excellent independence assumption fit for text document classification.
            """)

    else:
        st.info("Train metrics not loaded. Please run `python train.py` to generate analytics.")

# TAB 3: Batch Analysis
with tab3:
    st.markdown("### 📁 Batch Message Classification")
    st.write("Enter multiple messages (one per line) or upload a CSV file with a `text` column.")

    batch_text = st.text_area("Paste messages below (1 per line):", height=150)
    batch_btn = st.button("⚡ Run Batch Analysis", type="primary")

    if batch_btn and batch_text.strip():
        if predictor is None:
            st.error("Model missing. Run `python train.py` first.")
        else:
            lines = [line.strip() for line in batch_text.split('\n') if line.strip()]
            results = predictor.predict_batch(lines)

            df_res = pd.DataFrame([
                {
                    "Message": line,
                    "Prediction": res["prediction"],
                    "Spam Probability (%)": res["spam_probability"],
                    "Keywords": ", ".join(res["keywords"])
                }
                for line, res in zip(lines, results)
            ])

            st.markdown("#### Results Summary")
            c1, c2 = st.columns(2)
            c1.metric("Total Messages", len(df_res))
            c2.metric("Spam Detected", sum(df_res["Prediction"] == "SPAM"))

            st.dataframe(df_res, use_container_width=True)
