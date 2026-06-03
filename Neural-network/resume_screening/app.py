from flask import Flask, render_template, request
import os
import pdfplumber
import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier

app = Flask(__name__)

UPLOAD_FOLDER = "resumes"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load dataset
df = pd.read_csv("dataset/candidates.csv")

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df["Skills"])
y = df["Selected"]

model = RandomForestClassifier()
model.fit(X, y)

# Required skills
required_skills = [
    "python",
    "machine learning",
    "sql",
    "pandas",
    "numpy"
]

def extract_text(pdf_path):
    text = ""

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()

            if page_text:
                text += page_text.lower()

    return text

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/screen", methods=["POST"])
def screen():

    file = request.files["resume"]

    path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        file.filename
    )

    file.save(path)

    text = extract_text(path)

    matched = []

    for skill in required_skills:
        if skill in text:
            matched.append(skill)

    score = int((len(matched)/len(required_skills))*100)

    prediction = model.predict(
        vectorizer.transform([" ".join(matched)])
    )[0]

    result = "Selected" if prediction == 1 else "Rejected"

    return render_template(
        "result.html",
        score=score,
        matched=matched,
        result=result
    )

if __name__ == "__main__":
    app.run(debug=True)