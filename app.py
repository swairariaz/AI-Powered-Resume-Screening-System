import streamlit as st
import joblib
from extract_text import extract_text_from_pdf, preprocess_text

# Load model
model = joblib.load('models/classifier_model.pkl')
vectorizer = joblib.load('models/vectorizer.pkl')

# Custom CSS for professional styling
st.markdown("""
    <style>
    .main {
        background-color: #1a1a1a;
        color: #ffffff;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border: none;
        padding: 10px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 4px;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    </style>
    """, unsafe_allow_html=True)

# Title and description
st.title("InternnCraft AI Resume Screening System")
st.markdown("**Automate resume screening with AI-powered category prediction and key field extraction.**")

# File uploader
uploaded_file = st.file_uploader("Upload Resume (PDF)", type="pdf",
                                 help="Supported format: PDF, Max size: 200MB per file")

if uploaded_file:
    # Save temp file
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getvalue())

    # Extract and process
    text = extract_text_from_pdf("temp.pdf")
    processed = preprocess_text(text)
    vec = vectorizer.transform([processed['full_text']])

    # Predict
    prediction = model.predict(vec)[0]
    confidence = model.predict_proba(vec)[0].max()

    # Display results
    st.subheader("Predicted Job Category:")
    st.success(prediction)  # Green highlight for category

    st.subheader("Confidence Score:")
    st.write(f"{confidence:.2f} (out of 1.0)")  # Add context to score

    st.subheader("Extracted Key Fields:")
    st.write("**Skills**:", ", ".join(processed['skills']) if processed['skills'] else "Not detected")
    st.write("**Education**:", processed['education'][0] if processed['education'] else "Not detected")
    st.write("**Experience**:", processed['experience'][0] if processed['experience'] else "Not detected")

    # Add a reset button
    if st.button("Reset"):
        st.experimental_rerun()