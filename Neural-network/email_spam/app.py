from flask import Flask, render_template, request
import pickle
import nltk

from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

app = Flask(__name__)

model = pickle.load(open("spam_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf.pkl", "rb"))

stop_words = set(stopwords.words('english'))

def clean_text(text):
    tokens = word_tokenize(str(text).lower())

    words = [
        word for word in tokens
        if word.isalnum()
    ]

    words = [
        word for word in words
        if word not in stop_words
    ]

    return " ".join(words)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    email = request.form['email']

    cleaned = clean_text(email)

    vector = tfidf.transform([cleaned]).toarray()

    prediction = model.predict(vector)[0]

    if prediction == 1:
        result = "🚨 SPAM EMAIL"
        status = "spam"
    else:
        result = "✅ SAFE EMAIL"
        status = "safe"

    return render_template(
        'index.html',
        prediction=result,
        status=status,
        email=email
    )

if __name__ == "__main__":
    app.run(debug=True)