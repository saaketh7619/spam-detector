import streamlit as st
import joblib

# Load Model and Vectorizer
model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(page_title="AI Email Fraud Detector", page_icon="📧")

st.title("📧 AI Email Fraud Detector")
st.write("Paste an email or message below and click Analyze.")

email = st.text_area("Enter Email Text")

if st.button("Analyze"):

    if email.strip() == "":
        st.warning("Please enter some text.")
    else:

        email_vector = vectorizer.transform([email])

        prediction = model.predict(email_vector)[0]

        probability = model.predict_proba(email_vector)[0]

        confidence = max(probability) * 100

        if prediction == 1:
            st.error("🚨 Spam / Fraud Email Detected!")
        else:
            st.success("✅ Safe Email")

        st.write(f"**Confidence:** {confidence:.2f}%")