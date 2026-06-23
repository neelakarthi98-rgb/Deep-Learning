from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np
import pickle

app = Flask(__name__)

model = load_model("model.h5")

with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

with open("max_seq_len.pkl", "rb") as f:
    max_seq_len = pickle.load(f)


def predict_next_word(text):

    token_list = tokenizer.texts_to_sequences([text.lower()])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_seq_len-1,
        padding='pre'
    )

    predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)

    for word, index in tokenizer.word_index.items():
        if index == predicted:
            return word

    return ""


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    sentence = request.form['sentence']

    next_word = predict_next_word(sentence)

    result = sentence + " " + next_word

    return render_template(
        'index.html',
        prediction=result
    )


if __name__ == "__main__":
    app.run(debug=True)