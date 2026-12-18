from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("random_forest.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    income = int(request.form["income"])
    experience = int(request.form["experience"])
    cars = int(request.form["cars"])
    claims = int(request.form["claims"])

    data = pd.DataFrame({
        "Age":[age],
        "Income":[income],
        "DrivingExperience":[experience],
        "CarsOwned":[cars],
        "PreviousClaims":[claims]
    })

    risk = model.predict_proba(data)[0][1] * 100

    return render_template(
        "result.html",
        risk=round(risk,2)
    )

if __name__ == "__main__":
    app.run(debug=True)