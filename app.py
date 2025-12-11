import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/predict"

st.set_page_config(
    page_title="Legal Document Classifier",
    page_icon="⚖️",
    layout="centered"
)

st.title("⚖️ Legal Document Classifier")
st.markdown("Classify legal documents using a **Legal-BERT powered AI model**.")

st.markdown("### 📄 Paste Full Legal Document Below")

user_text = st.text_area(
    "Legal Document Text",
    height=250,
    placeholder="Paste the full legal document here..."
)

if st.button("🔍 Predict Class"):
    if len(user_text.strip()) == 0:
        st.warning("⚠️ Please paste a legal document first.")
    else:
        with st.spinner("Analyzing document with Legal-BERT..."):
            try:
                response = requests.post(
                    API_URL,
                    json={"text": user_text},
                    timeout=60
                )

                if response.status_code == 200:
                    result = response.json()
                    st.success("✅ Prediction Successful")

                    st.markdown("### 🧠 Prediction Result")
                    st.write(f"**Predicted Class:** `{result['label']}`")
                    st.write(f"**Confidence Score:** `{result['confidence']}`")
                else:
                    st.error(f"❌ API Error: {response.status_code}")
            except Exception as e:
                st.error(f"❌ Could not connect to API: {e}")

st.markdown("---")
st.markdown(
    "Built using Legal-BERT, FastAPI & Streamlit"
)
