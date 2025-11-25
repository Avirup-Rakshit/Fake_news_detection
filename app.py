# app.py
# Streamlit App for Bangla Fake News Detection (SVM Only)
# Deploy with: streamlit run app.py
# Assumes models/ folder in the same directory.

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re

# Page config
st.set_page_config(page_title="Bangla Fake News Detector (SVM)", page_icon="📰", layout="wide")

# Load SVM model (run once)
@st.cache_resource
def load_svm_model():
    tfidf = joblib.load('models/tfidf.pkl')
    svm_model = joblib.load('models/SVM.pkl')
    return tfidf, svm_model

tfidf, svm_model = load_svm_model()

# Text Cleaning Function (Fixed regex for punctuation removal)
@st.cache_data
def clean_text(s):
    if pd.isna(s):
        return ''
    s = str(s)
    # Remove URLs, emails, digits
    s = re.sub(r'http\S+|www\S+|https\S+', ' ', s)
    s = re.sub(r'\S+@\S+', ' ', s)
    s = re.sub(r'\d+', ' ', s)
    # Fixed regex: Keep only spaces and Bangla script (Unicode \u0980-\u09ff); remove everything else
    s = re.sub(r'[^ \u0980-\u09ff]', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

# SVM Prediction Function
def predict_svm(text):
    clean = clean_text(text)
    vec = tfidf.transform([clean])
    pred = svm_model.predict(vec)[0]
    prob = svm_model.predict_proba(vec)[0][1] if hasattr(svm_model, 'predict_proba') else 0.5
    return int(pred), float(prob)

# Streamlit UI
st.title("📰 Bangla Fake News Detector (SVM Model)")
st.markdown("Enter Bangla text to classify as **Real (1)** or **Fake (0)** using SVM model.")

# Input
text_input = st.text_area("Enter News Text:", height=150, placeholder="এখানে বাংলা খবরের টেক্সট লিখুন...")

if st.button("Predict with SVM", type="primary"):
    if text_input:
        with st.spinner("Predicting with SVM..."):
            pred, prob = predict_svm(text_input)
        
        st.success("Prediction Complete!")
        
        # Results
        col_a, col_b = st.columns(2)
        with col_a:
            st.metric("Prediction", f"{'Real' if pred == 1 else 'Fake'} ({pred})")
        with col_b:
            st.metric("Confidence", f"{prob:.2%}")
        
        # Cleaned Text
        cleaned = clean_text(text_input)
        with st.expander("View Cleaned Text"):
            st.text_area("Cleaned:", cleaned, height=100, disabled=True)
        
        # Interpretation
        st.markdown("### Interpretation")
        if pred == 1:
            st.success("This news appears **real** based on the SVM model.")
        else:
            st.error("This news appears **fake**! Verify sources.")
        st.info(f"Confidence Score: {prob:.2%} (higher = more confident in 'Fake' for binary)")
    else:
        st.warning("Please enter some text!")

# Sidebar: About
with st.sidebar:
    st.header("About")
    st.markdown("""
    - **Model:** SVM (Support Vector Machine) with TF-IDF for Bangla text classification.
    - **Dataset:** Merged Authentic/Fake Bangla news (48K+ samples, balanced via upsampling).
    - **Preprocess:** Removes URLs, digits, punctuation; keeps Bangla script.
    - **Deploy:** Run `streamlit run app.py`.
    - **Pro Tip:** SVM excels in high-dimensional text spaces like TF-IDF.
    """)
    st.markdown("[GitHub Repo](https://github.com/your-repo) | Built with ❤️ for Bangla NLP")

# Footer
st.markdown("---")
st.markdown("*Developed for ethical AI: Always cross-verify news sources.*")