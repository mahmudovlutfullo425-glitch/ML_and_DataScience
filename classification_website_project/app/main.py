import random

import joblib
import pandas as pd
from flask import Flask, render_template

app = Flask(__name__)


@app.route('/', methods=['GET'])
def show_home_page():
    return render_template('index.html')


@app.route('/predict', methods=['GET'])
def show_predict_page():
    try:
        df = pd.read_csv('../results/clean_data/df_clean.csv')
        df = df.drop('class_status', axis=1)

        num_random = random.randint(0, len(df) - 1)
        row = df.iloc[num_random]
        input_data = pd.DataFrame([row.to_dict()])

        model = joblib.load('../results/ml/result/gradient_boosting.pkl')
        predict = model.predict(input_data)[0]

        if predict == 1:
            probability = round(model.predict_proba(input_data)[0][1], 2) * 100
            pred_text = 'Сайт фишинговый'
        else:
            probability = round(model.predict_proba(input_data)[0][0], 2) * 100
            pred_text = 'Сайт безопасный'

        return render_template(
            'predict.html', predict=predict, probability=probability, pred_text=pred_text
        )
    except Exception as error:
        return render_template(
            'error.html', error=error, class_error=error.__class__
        )


if __name__ == '__main__':
    app.run(debug=True)
