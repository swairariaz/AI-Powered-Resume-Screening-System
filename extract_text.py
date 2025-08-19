import fitz  # PyMuPDF
import spacy
import re
import pandas as pd
import os

# Load spaCy model
nlp = spacy.load("en_core_web_sm")


def extract_text_from_pdf(pdf_path):
    """Extract text from a PDF file."""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        return text.strip()
    except Exception as e:
        print(f"Error extracting {pdf_path}: {e}")
        return ""


def preprocess_text(text):
    """Preprocess text: clean and extract key fields."""
    # Basic cleaning
    text = re.sub(r'\s+', ' ', text).strip()
    doc = nlp(text)

    # Extract skills (single and multi-word phrases)
    skills = set()  # Use set to avoid duplicates
    for token in doc:
        token_text = token.text.lower()
        if token_text in ['python', 'sql', 'tensorflow', 'pandas', 'r', 'nlp', 'big data', 'figma',
                          'adobe xd', 'user research', 'prototyping', 'sketch', 'invision', 'ux testing',
                          'wireframing', 'html', 'javascript', 'react', 'css', 'node.js', 'vue.js', 'django',
                          'scikit-learn', 'keras', 'data visualization', 'pytorch', 'statistical modeling',
                          'data mining', 'hadoop', 'spark', 'predictive analytics', 'user testing',
                          'interaction design', 'axure', 'usability testing', 'balsamiq', 'ui animation',
                          'persona development', 'journey mapping', 'heuristic evaluation', 'angular',
                          'typescript', 'bootstrap', 'php', 'laravel', 'jquery', 'ruby on rails', 'sass',
                          'webpack']:
            skills.add(token.text)
        if token.i < len(doc) - 1:
            two_word = f"{token.text} {doc[token.i + 1].text}".lower()
            if two_word in ['machine learning', 'data analysis', 'predictive analytics']:
                skills.add(two_word)
    skills = list(skills)  # Convert back to list

    # Extract education and experience with keyword-based sectioning
    education_match = re.search(r'education\s*(.*?)\s*skills', text, re.DOTALL | re.IGNORECASE)
    education = [education_match.group(1).strip()] if education_match else ['Not detected']

    experience_match = re.search(r'experience\s*(.*)', text, re.DOTALL | re.IGNORECASE)
    experience = [experience_match.group(1).strip()] if experience_match else ['Not detected']

    # Cleaned text for ML classification
    cleaned_text = ' '.join([token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct])

    return {
        'full_text': cleaned_text,
        'skills': skills,
        'education': education,
        'experience': experience
    }


def update_csv_with_extracted_text(csv_path, resume_dir):
    """Update CSV with extracted text from PDFs if not already populated."""
    df = pd.read_csv(csv_path)
    if 'text' not in df.columns or df['text'].isnull().any():
        for index, row in df.iterrows():
            pdf_path = os.path.join(resume_dir, row['filename'])
            if os.path.exists(pdf_path):
                extracted_text = extract_text_from_pdf(pdf_path)
                df.at[index, 'text'] = extracted_text
        df.to_csv(csv_path, index=False)
        print(f"Updated {csv_path} with extracted text.")
    else:
        print("CSV already has text column populated.")


if __name__ == "__main__":
    csv_path = "data/resume_dataset.csv"
    resume_dir = "data/resumes"
    update_csv_with_extracted_text(csv_path, resume_dir)

    sample_pdf = os.path.join(resume_dir, "data_science_6.pdf")
    if os.path.exists(sample_pdf):
        text = extract_text_from_pdf(sample_pdf)
        processed = preprocess_text(text)
        print("Sample Output:")
        print("Full Text (Cleaned):", processed['full_text'])
        print("Skills:", processed['skills'])
        print("Education:", processed['education'])
        print("Experience:", processed['experience'])
    else:
        print(f"Sample PDF {sample_pdf} not found.")