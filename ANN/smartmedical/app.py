from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf
import joblib

app = Flask(__name__)

model = tf.keras.models.load_model("model.h5")

scaler = joblib.load("scaler.pkl")
symptom_encoder = joblib.load("symptom_encoder.pkl")
disease_encoder = joblib.load("disease_encoder.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():

    bp = float(request.form['bp'])
    sugar = float(request.form['sugar'])
    heart = float(request.form['heart'])
    oxygen = float(request.form['oxygen'])
    symptom = request.form['symptom']

    symptom = symptom_encoder.transform([symptom])[0]

    data = np.array([[bp,sugar,heart,oxygen,symptom]])
    data = scaler.transform(data)

    prediction = model.predict(data)

    disease = disease_encoder.inverse_transform(
        [np.argmax(prediction)]
    )[0]

    probability = round(np.max(prediction)*100,2)

    # Risk Analysis
    if disease == "Healthy":
        risk = "Low"

    elif disease == "Diabetes":
        if probability >= 80:
            risk = "High"
        elif probability >= 60:
            risk = "Medium"
        else:
            risk = "Low"

    elif disease == "Heart Disease":
        if probability >= 80:
            risk = "High"
        elif probability >= 60:
           risk = "Medium"
        else:
            risk = "Low"

    else:
        risk = "Medium"
    


    return render_template(
        "result.html",
        disease=disease,
        probability=probability,
        risk=risk
    )

if __name__ == "__main__":
    app.run(debug=True)