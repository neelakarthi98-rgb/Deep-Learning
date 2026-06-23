from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import os
import cv2

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

model = load_model("digit_model.h5")

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    file = request.files["image"]

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)

    img = 255 - img
    _, img = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(img)
    x, y, w, h = cv2.boundingRect(coords)

    img = img[y:y+h, x:x+w]
    img = cv2.resize(img, (28, 28))

    img = img.astype("float32") / 255.0
    img_array = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img_array)

    digit = np.argmax(prediction)
    confidence = round(np.max(prediction) * 100, 2)

    return render_template(
        "index.html",
        digit=digit,
        confidence=confidence,
        image=filepath
    )


if __name__ == "__main__":
    app.run(debug=True)