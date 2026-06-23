from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

model = pickle.load(open("model.pkl","rb"))

@app.route('/')
def home():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():

    search_count = int(request.form['search_count'])
    purchase_count = int(request.form['purchase_count'])
    cart_items = int(request.form['cart_items'])
    click_count = int(request.form['click_count'])

    prediction = model.predict([[search_count,
                                 purchase_count,
                                 cart_items,
                                 click_count]])

    score = (search_count*0.2)+(purchase_count*0.4)+(cart_items*0.1)+(click_count*0.3)

    if score > 50:
        category = "Premium Customer"
    elif score > 30:
        category = "Regular Customer"
    else:
        category = "New Customer"

    return render_template(
        "index.html",
        recommendation=prediction[0],
        category=category,
        score=round(score,2)
    )


if __name__ == "__main__":
    app.run(debug=True)