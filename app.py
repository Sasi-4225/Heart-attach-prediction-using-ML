from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("heart_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = float(request.form["age"])
    chol = float(request.form["cholesterol"])
    hr = float(request.form["heartrate"])
    bmi = float(request.form["bmi"])
    stress = float(request.form["stress"])

    data = np.array([[age, chol, hr, bmi, stress]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "⚠️ High Heart Attack Risk"
    else:
        result = "✅ Low Heart Attack Risk"

    return render_template("index.html", prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)