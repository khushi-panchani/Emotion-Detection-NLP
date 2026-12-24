import streamlit as st
import joblib
import re

# -----------------------------------
# PAGE CONFIGURATION
# -----------------------------------

st.set_page_config(
    page_title="EmotionAI | Emotion Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# -----------------------------------
# CUSTOM CSS
# -----------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0E1117;
    color: #FFFFFF;
}

.main-title {
    font-size: 42px;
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
    padding: 30px;
    border-radius: 15px;
    text-align: center;
    border: 1px solid #5145CD;
    margin-top: 20px;
}

.result-label {
    font-size: 18px;
    color: #C4B5FD;
}

.result-emotion {
    font-size: 35px;
    font-weight: bold;
    color: #FFFFFF;
    margin-top: 10px;
}

.info-card {
    background-color: #1C1F2B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #303442;
    margin-bottom: 15px;
}

.stButton > button {
    width: 100%;
    border-radius: 10px;
    height: 48px;
    background-color: #7C3AED;
    color: white;
    font-size: 17px;
    font-weight: bold;
    border: none;
}

.stButton > button:hover {
    background-color: #6D28D9;
    color: white;
}

textarea {
    border-radius: 10px !important;
}

</style>
""", unsafe_allow_html=True)


# -----------------------------------
# LOAD TRAINED MODEL
# -----------------------------------

@st.cache_resource
def load_model():

    model = joblib.load("sentiment_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")

    return model, vectorizer


try:
    model, tfidf = load_model()
    model_loaded = True

except Exception as e:
    model_loaded = False


# -----------------------------------
# TEXT PREPROCESSING
# -----------------------------------

def clean_text(text):

    text = text.lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    text = re.sub(r'\s+', ' ', text).strip()

    return text


# -----------------------------------
# EMOTION ICONS
# -----------------------------------

emotion_icons = {
    "joy": "😊",
    "happiness": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲",
    "neutral": "😐",
    "disgust": "🤢"
}


# -----------------------------------
# HEADER
# -----------------------------------

st.markdown(
    '<div class="main-title">🧠 EmotionAI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Understand human emotions through Natural Language Processing'
    '</div>',
    unsafe_allow_html=True
)


# -----------------------------------
# SIDEBAR
# -----------------------------------

with st.sidebar:

    st.title("🧠 EmotionAI")

    st.markdown("---")

    st.subheader("About Project")

    st.write("""
    EmotionAI is an NLP-based machine learning
    application that identifies emotions from
    textual input.
    """)

    st.markdown("---")

    st.subheader("Technologies Used")

    st.write("""
    - Python
    - Natural Language Processing
    - NLTK
    - TF-IDF Vectorization
    - Support Vector Classifier
    - GridSearchCV
    - Scikit-learn
    - Streamlit
    """)

    st.markdown("---")

    st.caption("Developed as an NLP Machine Learning Project")


# -----------------------------------
# MAIN CONTENT
# -----------------------------------

if not model_loaded:

    st.error(
        "Model files could not be loaded. "
        "Please check your model and vectorizer files."
    )

else:

    st.markdown("### 💬 Analyze Your Text")

    st.write(
        "Enter a sentence below and let the AI model "
        "identify the emotion behind your words."
    )

    user_text = st.text_area(
        "Enter your text here:",
        placeholder="Example: I am feeling really happy today because I achieved my goal!",
        height=150
    )

    st.markdown("")

    # Example sentences

    st.markdown("##### Try these example sentences:")

    examples = [
        "I am so happy today!",
        "I feel very lonely and sad.",
        "I am extremely angry about this situation.",
        "I am scared about my future.",
        "I love spending time with my family."
    ]

    selected_example = st.selectbox(
        "Choose an example:",
        ["Select an example"] + examples
    )

    if selected_example != "Select an example":

        if st.button("Use Example"):

            st.session_state["example_text"] = selected_example
            st.rerun()

    if "example_text" in st.session_state:

        user_text = st.session_state.pop("example_text")

        st.info(f"Selected text: {user_text}")

    st.markdown("---")

    # -----------------------------------
    # PREDICTION
    # -----------------------------------

    if st.button("✨ Detect Emotion"):

        if user_text.strip():

            with st.spinner("Analyzing emotions..."):

                processed_text = clean_text(user_text)

                text_vector = tfidf.transform([processed_text])

                prediction = model.predict(text_vector)

                emotion = str(prediction[0])

                icon = emotion_icons.get(
                    emotion.lower(),
                    "🧠"
                )

            st.markdown(
                f"""
                <div class="result-box">
                    <div class="result-label">
                        Detected Emotion
                    </div>
                    <div class="result-emotion">
                        {icon} {emotion.upper()}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.success("Emotion detection completed successfully!")

        else:

            st.warning("Please enter some text before detecting emotion.")


# -----------------------------------
# FOOTER
# -----------------------------------

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center; color:#888888; padding:15px;">
        EmotionAI | NLP & Machine Learning Project
        <br>
        Built with Python and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)