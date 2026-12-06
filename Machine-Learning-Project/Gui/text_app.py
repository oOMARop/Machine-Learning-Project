
import streamlit as st
import joblib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(
    0, str(ROOT / "part_c_text" / "preprocessing")
)

from text_cleaning import clean_text

st.set_page_config(
    page_title="SMS Spam Detector",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #0B1020, #151B35);
    color: #F8FAFC;
}

.block-container {
    max-width: 760px;
    padding-top: 65px;
}

h1 {
    color: #FFFFFF !important;
    font-size: 46px !important;
    font-weight: 750 !important;
    letter-spacing: -1.5px;
}

.subtitle {
    color: #9CA3AF;
    font-size: 16px;
    margin-bottom: 35px;
}

.stTextArea textarea {
    background: #1E2742 !important;
    color: #FFFFFF !important;
    border: 1px solid #36405D !important;
    border-radius: 14px !important;
    padding: 18px !important;
    font-size: 16px !important;
}

.stTextArea textarea:focus {
    border-color: #818CF8 !important;
    box-shadow: 0 0 0 2px #818CF833 !important;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #6366F1, #8B5CF6);
    color: #FFFFFF !important;
    border: none;
    border-radius: 12px;
    padding: 14px;
    font-size: 16px;
    font-weight: 650;
    transition: 0.2s;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #4F46E5, #7C3AED);
    transform: translateY(-1px);
}

.result-card {
    margin-top: 25px;
    padding: 22px;
    border-radius: 14px;
    background: #1E2742;
    border: 1px solid #36405D;
}

.result-title {
    font-size: 13px;
    color: #9CA3AF;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.result-value {
    font-size: 28px;
    font-weight: 750;
    margin-top: 8px;
}

.footer {
    color: #64748B;
    font-size: 12px;
    text-align: center;
    margin-top: 65px;
}
</style>
""", unsafe_allow_html=True)

model_path = ROOT / "models" / "text" / "text_linear_svm.joblib"
vectorizer_path = ROOT / "models" / "text" / "text_tfidf.joblib"

@st.cache_resource
def load_files():
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

try:
    model, vectorizer = load_files()
except Exception as e:
    st.error(f"Error loading model files: {e}")
    st.stop()

st.title("SMS Spam Detector")

st.markdown(
    '<p class="subtitle">Intelligent SMS classification powered by Machine Learning.</p>',
    unsafe_allow_html=True
)

st.markdown("#### Analyze a message")

message = st.text_area(
    "Message",
    placeholder="Enter an SMS message to analyze...",
    height=180,
    label_visibility="collapsed"
)

if st.button("Analyze Message"):
    if not message.strip():
        st.warning("Please enter a message.")
    else:
        cleaned_message = clean_text(message)

        if not cleaned_message:
            st.warning("Message is empty after preprocessing.")
        else:
            message_tfidf = vectorizer.transform([cleaned_message])
            prediction = model.predict(message_tfidf)[0]

            if prediction in ["spam", 1]:
                result = "SPAM DETECTED"
                result_color = "#FB7185"
            elif prediction in ["ham", 0]:
                result = "SAFE MESSAGE"
                result_color = "#34D399"
            else:
                result = str(prediction)
                result_color = "#A5B4FC"

            st.markdown(
                f'''
                <div class="result-card">
                    <div class="result-title">Classification Result</div>
                    <div class="result-value" style="color: {result_color};">
                        {result}
                    </div>
                </div>
                ''',
                unsafe_allow_html=True
            )

            with st.expander("View Preprocessed Text"):
                st.write(cleaned_message)

st.markdown(
    '<div class="footer">SMS Spam Detection | Text Classification Project</div>',
    unsafe_allow_html=True
)
