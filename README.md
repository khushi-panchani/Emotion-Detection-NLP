# 🧠 EmotionAI – Emotion Detection Using Machine Learning & NLP

EmotionAI is a Machine Learning-based web application that detects human emotions from text. It uses Natural Language Processing (NLP) techniques and a trained ML model to identify the emotion expressed in a given sentence.

The application provides an interactive interface built using Streamlit, where users can enter text and instantly receive the predicted emotion.

## 🚀 Live Demo

[Click here to try EmotionAI] : https://emotion-detection-nlp-khushi.streamlit.app

## ✨ Features

- 📝 Text-based emotion detection.
- 🤖 Machine Learning-powered predictions.
- 🔤 Text preprocessing using NLP techniques.
- 📊 TF-IDF vectorization for text feature extraction.
- 🎯 Detects six different emotions.
- ⚡ Interactive and user-friendly Streamlit interface.
- 💡 Example sentences to test emotion predictions.

## 🎭 Emotions Detected

The model can classify text into six emotion categories:

| Emotion | Description |
|---|---|
| 😊 Joy | Happiness and excitement |
| 😢 Sadness | Feeling unhappy or disappointed |
| 😡 Anger | Frustration or irritation |
| ❤️ Love | Affection and care |
| 😨 Fear | Worry, anxiety, or fear |
| 😲 Surprise | Unexpected feelings or reactions |

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **NLP:** Text Preprocessing
- **Feature Extraction:** TF-IDF Vectorizer
- **Model Serialization:** Joblib
- **Web Framework:** Streamlit
- **Development Environment:** Jupyter Notebook, VS Code
- **Version Control:** Git & GitHub

## ⚙️ Project Workflow

The application follows this workflow:

1. **Data Collection:** Load the emotion-based text dataset.
2. **Data Preprocessing:** Clean and prepare the text data.
3. **Label Encoding:** Convert emotion categories into numerical labels.
4. **Feature Extraction:** Apply TF-IDF to convert text into numerical features.
5. **Model Training:** Train a Machine Learning classification model.
6. **Model Saving:** Save the trained model and TF-IDF vectorizer using Joblib.
7. **Prediction:** Accept user input and predict the corresponding emotion.
8. **Deployment:** Build an interactive web application using Streamlit.

## 📂 Project Structure

```text
EmotionAI/
│
├── app.py
├── NLP1.ipynb
├── sentiment_model.pkl
├── tfidf_vectorizer.pkl
├── emotions_number.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

## 💻 Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project directory

```bash
cd NLP
```

### 3. Create a virtual environment (optional)

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📦 Requirements

Create a `requirements.txt` file containing:

```text
streamlit
scikit-learn
pandas
numpy
joblib
```

## 🔮 Future Improvements

- Improve prediction accuracy through better model training.
- Experiment with advanced NLP techniques.
- Implement deep learning models such as LSTM and Transformers.
- Add emotion confidence scores.
- Support multiple languages.
- Improve text preprocessing and emotion recognition.

## 🎯 Learning Outcomes

Through this project, I explored and implemented:

- Fundamentals of Natural Language Processing.
- Text preprocessing and feature extraction.
- TF-IDF vectorization.
- Machine Learning classification.
- Model serialization using Joblib.
- Building interactive applications using Streamlit.
- Deploying ML applications.

## 👩‍💻 Developed By

**Khushi Panchani**

B.Tech – Information Technology

Interested in Artificial Intelligence, Machine Learning, and Software Development.

---

⭐ If you find this project interesting, consider giving it a star!
