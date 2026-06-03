from flask import Flask, render_template, request
import pandas as pd
import pickle
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# ==========================
# TRAIN MODEL
# ==========================

df = pd.read_csv("movie_review.csv")

X = df["review"]
y = df["sentiment"]

vectorizer = TfidfVectorizer(stop_words='english')

X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.2, random_state=42
)

model = LogisticRegression()

model.fit(X_train, y_train)

pred = model.predict(X_test)

accuracy = round(accuracy_score(y_test, pred) * 100, 2)

# ==========================
# ROUTES
# ==========================

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None

    if request.method == "POST":

        review = request.form["review"]

        review_vec = vectorizer.transform([review])

        prediction = model.predict(review_vec)[0]

    return render_template(
        "index.html",
        prediction=prediction,
        accuracy=accuracy
    )

if __name__ == "__main__":
    app.run(debug=True)