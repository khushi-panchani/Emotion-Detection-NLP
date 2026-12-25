from pathlib import Path

import joblib
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="EmotionAI | Emotion Detection", page_icon="🧠")

BASE_DIR = Path(__file__).parent  # works locally and on Streamlit Cloud

EMOJIS = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲",
}

EXAMPLES = [
    "I feel so angry right now.",
    "I am scared about my future.",
    "I am very happy today!",
    "I love spending time with my family.",
    "I am feeling sad and lonely.",
    "Wow! This is an amazing surprise.",
]


# ---------- Load model files ----------
@st.cache_resource
def load_models():
    model = joblib.load(BASE_DIR / "sentiment_model2.pkl")
    vectorizer = joblib.load(BASE_DIR / "tfidf_vectorizer.pkl")
    emotions_number = joblib.load(BASE_DIR / "emotions_number.pkl")
    number_to_emotion = {number: name for name, number in emotions_number.items()}
    return model, vectorizer, number_to_emotion


try:
    model, vectorizer, number_to_emotion = load_models()
except Exception as e:
    st.error(f"Could not load the model files: {e}")
    st.stop()


# ---------- Prediction ----------
def preprocess(text):
    # Must match the text cleaning done in NLP1.ipynb before training
    return text.lower().strip()


def predict_emotion(text):
    vector = vectorizer.transform([preprocess(text)])
    if vector.nnz == 0:  # none of the words are in the training vocabulary
        return None
    prediction = model.predict(vector)[0]
    return number_to_emotion.get(int(prediction), "unknown")


def use_example():
    st.session_state.user_input = st.session_state.selected_example


# ---------- Styling ----------
st.markdown(
    """
<style>
.title { text-align: center; color: #8b5cf6; }
.subtitle { text-align: center; }
.result-box {
    background: linear-gradient(120deg, #3730a3, #581c87);
    color: white;
    padding: 24px;
    border-radius: 16px;
    text-align: center;
}
.result-box .emotion { font-size: 40px; font-weight: 800; }
.footer { text-align: center; margin-top: 40px; opacity: 0.8; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------- Header ----------
st.markdown(
    """
<h1 class="title">🧠 EmotionAI</h1>
<p class="subtitle">Understand the emotion behind your words using Machine Learning and NLP.</p>
""",
    unsafe_allow_html=True,
)
st.divider()


# ---------- Input ----------
st.subheader("✨ Analyze your text")

st.selectbox("Choose an example:", EXAMPLES, key="selected_example")
st.button("Use example", on_click=use_example)

st.text_area(
    "Enter your text (English):",
    placeholder="Example: I am feeling very happy today!",
    height=150,
    key="user_input",
)


# ---------- Result ----------
if st.button("Detect emotion", type="primary", use_container_width=True):
    text = st.session_state.user_input.strip()

    if not text:
        st.warning("Please enter some text first.")
    else:
        try:
            emotion = predict_emotion(text)
            if emotion is None:
                st.info("The model doesn't know these words. Try a longer English sentence.")
            else:
                emoji = EMOJIS.get(emotion.lower(), "🧠")
                st.markdown(
                    f"""
<div class="result-box">
<div>Detected emotion</div>
<div class="emotion">{emoji} {emotion.capitalize()}</div>
</div>
""",
                    unsafe_allow_html=True,
                )
        except Exception as e:
            st.error(f"Prediction failed: {e}")


# ---------- Footer ----------
st.markdown(
    """
<div class="footer">
<b>🧠 EmotionAI</b><br>
Built with Python, Machine Learning and NLP<br>
Developed by <b>Khushi Panchani</b>
</div>
""",
    unsafe_allow_html=True,
)