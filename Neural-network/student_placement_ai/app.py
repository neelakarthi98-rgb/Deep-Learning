from flask import Flask, render_template, request
import mysql.connector
import numpy as np
import joblib

from tensorflow.keras.models import load_model

app = Flask(__name__)

# Load model
model = load_model("placement_model.h5")
scaler = joblib.load("scaler.pkl")

# MySQL Connection
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="12345678",
    database="placement_db"
)

cursor = db.cursor()


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    name = request.form['name']
    aptitude = int(request.form['aptitude'])
    coding = int(request.form['coding'])
    communication = int(request.form['communication'])
    cgpa = float(request.form['cgpa'])

    data = np.array(
        [[aptitude, coding, communication, cgpa]]
    )

    data = scaler.transform(data)

    prediction = model.predict(data)

    result = "Placed" if prediction[0][0] > 0.5 else "Not Placed"

    sql = """
    INSERT INTO students
    (name, aptitude, coding, communication, cgpa, result)
    VALUES (%s,%s,%s,%s,%s,%s)
    """

    values = (
        name,
        aptitude,
        coding,
        communication,
        cgpa,
        result
    )

    cursor.execute(sql, values)
    db.commit()

    return render_template(
        "result.html",
        result=result,
        probability=round(prediction[0][0] * 100, 2)
    )


if __name__ == "__main__":
    app.run(debug=True)