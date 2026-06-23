from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import joblib

app = Flask(__name__)

model = load_model("student_model.h5")
scaler = joblib.load("scaler.pkl")


@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    attendance = float(request.form['attendance'])
    internal = float(request.form['internal'])
    assignment = float(request.form['assignment'])
    lab = float(request.form['lab'])

    data = np.array([[attendance, internal, assignment, lab]])
    data = scaler.transform(data)

    prediction = model.predict(data)

    probability = prediction[0][0]

    if probability > 0.5:
        result = "PASS"
        rank = "Top Performer"
    else:
        result = "FAIL"
        rank = "Needs Improvement"

    # Weak subject analysis
    marks = {
        "Attendance": attendance,
        "Internal Marks": internal,
        "Assignment": assignment,
        "Lab Performance": lab
    }

    weak_subject = min(marks, key=marks.get)

    # Recommendation
    if result == "PASS":
        recommendation = "Maintain consistency and focus on advanced topics."
    else:
        recommendation = "Spend more time on weak areas and attend extra practice sessions."

    return render_template(
        "result.html",
        result=result,
        probability=round(probability*100,2),
        rank=rank,
        weak_subject=weak_subject,
        recommendation=recommendation
    )


if __name__ == "__main__":
    app.run(debug=True)