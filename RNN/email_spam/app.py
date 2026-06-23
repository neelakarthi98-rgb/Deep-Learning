from flask import Flask, render_template, request
import tensorflow as tf
import pickle
import re

from nltk.tokenize import word_tokenize
from nltk import pos_tag
from tensorflow.keras.preprocessing.sequence import pad_sequences

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("spam_model.h5")

# Load tokenizer
with open("tokenizer.pkl", "rb") as file:
    tokenizer = pickle.load(file)


# Text preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    return text


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    text = request.form['email']

    # POS tagging
    tokens = word_tokenize(text)
    tagged = pos_tag(tokens)

    # Preprocess text
    clean_text = preprocess(text)

    # Convert to sequence
    sequence = tokenizer.texts_to_sequences([clean_text])
    padded = pad_sequences(sequence, maxlen=100)

    # Prediction
    prediction = model.predict(padded)[0][0]

    probability = round(prediction * 100, 2)

    if prediction > 0.7:
        result = "SPAM EMAIL ❌"
    else:
        result = "SAFE EMAIL ✅"

    return render_template(
        "index.html",
        result=result,
        probability=probability,
        pos_tags=tagged
    )


if __name__ == "__main__":
    app.run(debug=True)