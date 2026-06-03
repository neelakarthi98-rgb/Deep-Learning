from flask import Flask, render_template, request, jsonify
import random
import json
import pickle
import numpy as np

from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
import nltk

app = Flask(__name__)

lemmatizer = WordNetLemmatizer()

intents = json.loads(open('intents.json').read())

words = pickle.load(open('words.pkl', 'rb'))
classes = pickle.load(open('classes.pkl', 'rb'))

model = load_model('chatbot_model.h5')

def clean_up_sentence(sentence):

    sentence_words = nltk.word_tokenize(sentence)

    sentence_words = [
        lemmatizer.lemmatize(word.lower())
        for word in sentence_words
    ]

    return sentence_words

def bag_of_words(sentence):

    sentence_words = clean_up_sentence(sentence)

    bag = [0] * len(words)

    for w in sentence_words:
        for i, word in enumerate(words):
            if word == w:
                bag[i] = 1

    return np.array(bag)

def predict_class(sentence):

    res = model.predict(
        np.array([bag_of_words(sentence)]),
        verbose=0
    )[0]

    return classes[np.argmax(res)]

def get_response(tag):

    for intent in intents['intents']:
        if intent['tag'] == tag:
            return random.choice(intent['responses'])

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/get', methods=['POST'])
def chatbot():

    msg = request.form['msg']

    tag = predict_class(msg)

    response = get_response(tag)

    return jsonify({"reply": response})

if __name__ == "__main__":
    app.run(debug=True)