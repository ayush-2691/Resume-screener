import pdfplumber
import pandas as pd
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

skills = ["python", "java", "c++", "sql", "machine learning", "nlp", "pandas",
          "numpy", "git", "html", "css", "javascript", "excel", "wireshark"]

# pdf se text nikalne ke liye
def get_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            text += (page.extract_text() or "") + " "
    return text.lower()

def get_skills(text):
    found = []
    for s in skills:
        # isse "java" "javascript" me match nahi hota
        if re.search(r"(?<![a-z])" + re.escape(s) + r"(?![a-z])", text):
            found.append(s)
    return found

st.title("Resume Screening System")
jd = st.text_area("Job description")
files = st.file_uploader("Resume upload karo", type="pdf", accept_multiple_files=True)

if st.button("Check") and jd and files:
    results = []
    for f in files:
        text = get_text(f)
        tfidf = TfidfVectorizer(stop_words="english")
        vectors = tfidf.fit_transform([jd, text])
        score = cosine_similarity(vectors[0], vectors[1])[0][0] * 100
        matched = [s for s in get_skills(jd.lower()) if s in get_skills(text)]
        results.append({"Name": f.name, "Score": round(float(score), 2), "Skills": ", ".join(matched)})

    df = pd.DataFrame(results).sort_values("Score", ascending=False)
    st.dataframe(df)
