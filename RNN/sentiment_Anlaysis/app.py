from flask import Flask, render_template, request
import tensorflow as tf
import pickle
from tensorflow.keras.preprocessing.sequence import pad_sequences
import nltk

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

model = tf.keras.models.load_model("sentiment_model.h5")

with open("tokenizer.pkl","rb") as f:
    tokenizer = pickle.load(f)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()


def preprocess(text):
    words = text.lower().split()

    words = [w for w in words if w not in stop_words]

    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    review = request.form["review"]

    cleaned = preprocess(review)

    seq = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(seq,maxlen=100)

    pred = model.predict(padded)[0][0]

    if pred > 0.5:
        sentiment = "😊 Positive"
    else:
        sentiment = "😞 Negative"

    confidence = round(pred*100,2)

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=confidence,
        review=review
    )


if __name__=="__main__":
    app.run(debug=True)