
import streamlit as st
import joblib
import re


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="EmotionAI | Emotion Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==========================================
# 2. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: white;
}

.main-title {
    font-size: 45px;
    font-weight: 800;
    text-align: center;
    color: #A78BFA;
    margin-bottom: 5px;
}

.subtitle {
    text-align: center;
    color: #B0B0B0;
    font-size: 17px;
    margin-bottom: 35px;
}

.result-box {
    background: linear-gradient(135deg, #252044, #172554);
    padding: 35px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #5145CD;
    margin-top: 25px;
}

.result-label {
    font-size: 20px;
    color: #C4B5FD;
}

.result-emotion {
    font-size: 38px;
    font-weight: bold;
    color: white;
    margin-top: 12px;
}

.info-card {
    background-color: #1C1F2B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #303442;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 48px;
    background-color: #7C3AED;
    color: white;
    font-size: 16px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #6D28D9;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. LOAD TRAINED MODEL AND FILES
# ==========================================

@st.cache_resource
def load_model():

    model = joblib.load("sentiment_model.pkl")

    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    emotions_number = joblib.load("emotions_number.pkl")

    return model, vectorizer, emotions_number


try:

    model, tfidf, emotions_number = load_model()

    model_loaded = True

except Exception as e:

    model_loaded = False

    st.error(f"Error loading model files: {e}")


# ==========================================
# 4. REVERSE EMOTION MAPPING
# ==========================================

number_emotions = {
    value: key
    for key, value in emotions_number.items()
} if model_loaded else {}


# ==========================================
# 5. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = text.lower