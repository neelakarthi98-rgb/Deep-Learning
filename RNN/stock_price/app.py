from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import yfinance as yf
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

model = load_model("stock_model.keras")
scaler = pickle.load(open("scaler.pkl","rb"))


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    ticker = request.form['ticker']

    data = yf.download(ticker, period='1y')

    close_prices = data[['Close']]

    scaled_data = scaler.transform(close_prices)

    last_60 = scaled_data[-60:]

    X_test = np.array([last_60])

    prediction = model.predict(X_test)

    prediction = scaler.inverse_transform(prediction)

    predicted_price = round(float(prediction[0][0]),2)

    current_price = round(float(close_prices.iloc[-1][0]),2)

    return render_template(
        "index.html",
        ticker=ticker,
        current=current_price,
        predicted=predicted_price
    )


if __name__=="__main__":
    app.run(debug=True)