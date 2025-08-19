import streamlit as st
from utils import predict_email

st.title("📧 Spam Email Detector")

# Option 1: Paste email
st.subheader("Check Email Text")
email_text = st.text_area("Paste your email text here")
if st.button("Check"):
    if email_text.strip():
        label, confidence = predict_email(email_text)
        st.write(f"**Prediction:** {label.upper()} (Confidence: {confidence:.2f}%)")
    else:
        st.warning("Please enter some text.")

