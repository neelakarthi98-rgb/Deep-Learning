from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
import numpy as np
import joblib
import os

app = Flask(__name__)

# Load model
model = load_model("attrition_model.keras")

scaler = joblib.load("scaler.pkl")
le_overtime, le_department = joblib.load("label_encoder.pkl")

@app.route("/")
def home():
    return render_template("index.html")
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/upload")
def upload_page():
    return render_template("upload.html")


@app.route("/upload", methods=["POST"])
def upload_file():
    file = request.files["file"]

    if file:
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)

        return "Dataset Uploaded Successfully!"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        age = int(request.form["age"])
        income = int(request.form["income"])
        years = int(request.form["years"])
        satisfaction = int(request.form["satisfaction"])
        performance = int(request.form["performance"])
        overtime = request.form["overtime"]
        department = request.form["department"]

        print("Department:", department)
        print("Overtime:", overtime)

        overtime = le_overtime.transform([overtime])[0]
        department = le_department.transform([department])[0]

        data = [[
            age,
            income,
            years,
            satisfaction,
            performance,
            overtime,
            department
        ]]

        print("Before scaling:", data)

        data = scaler.transform(data)

        print("After scaling:", data)

        probability = model.predict(data)[0][0]

        result = "Likely to Leave" if probability > 0.5 else "Will Stay"

        probability = round(probability * 100, 2)

        return render_template(
            "dashboard.html",
            prediction=result,
            probability=probability
        )

    except Exception as e:
        return f"ERROR: {e}"

if __name__ == "__main__":
    app.run(debug=False)