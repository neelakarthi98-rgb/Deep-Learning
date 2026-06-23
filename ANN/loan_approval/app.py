from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
import joblib

app = Flask(__name__)

model = tf.keras.models.load_model("loan_model.h5")
scaler = joblib.load("scaler.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    credit = float(request.form["credit"])
    salary = float(request.form["salary"])
    existing = float(request.form["existing"])
    age = float(request.form["age"])
    amount = float(request.form["amount"])

    data = [[credit, salary, existing, age, amount]]

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)[0][0]

    risk_score = round((1-prediction)*100,2)

    if prediction > 0.5:
        result = "✅ Loan Approved"
        color = "green"
    else:
        result = "❌ Loan Rejected"
        color = "red"

    return render_template(
        "index.html",
        prediction=result,
        score=round(prediction*100,2),
        risk=risk_score,
        color=color
    )


if __name__ == "__main__":
    app.run(debug=True)