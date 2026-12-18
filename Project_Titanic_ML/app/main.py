from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

with open("model.pkl", "rb") as file:
    model = pickle.load(file)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        pclass = int(request.form["pclass"])
        sex = int(request.form["sex"])
        age = float(request.form["age"])
        sibsp = int(request.form["sibsp"])
        parch = int(request.form["parch"])
        fare = float(request.form["fare"])
        embarked_q = int(request.form["embarked_q"])
        embarked_s = int(request.form["embarked_s"])
        family_size = int(request.form["family_size"])

        data = pd.DataFrame({
            "Pclass": [pclass],
            "Sex": [sex],
            "Age": [age],
            "SibSp": [sibsp],
            "Parch": [parch],
            "Fare": [fare],
            "Embarked_Q": [embarked_q],
            "Embarked_S": [embarked_s],
            "FamilySize": [family_size]
        })

        prediction = model.predict(data)[0]

        if prediction == 1:
            result = "✅ Passenger is likely to SURVIVE"
        else:
            result = "❌ Passenger is unlikely to SURVIVE"

        return render_template(
            "index.html",
            prediction=result
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(
        debug=True,
        host="0.0.0.0",
        port=5000
    )