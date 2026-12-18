from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

# Загрузка модели
model = joblib.load('social_media_model.pkl')
scaler = joblib.load('scaler.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    try:

        daily_screen_time_minutes = float(request.form['daily_screen_time_minutes'])
        weekly_sessions = float(request.form['weekly_sessions'])
        avg_session_duration_minutes = float(request.form['avg_session_duration_minutes'])
        posts_per_week = float(request.form['posts_per_week'])
        likes_per_day = float(request.form['likes_per_day'])
        comments_per_day = float(request.form['comments_per_day'])
        followers_count = float(request.form['followers_count'])
        following_count = float(request.form['following_count'])
        daily_notifications = float(request.form['daily_notifications'])

        data = pd.DataFrame({
            'daily_screen_time_minutes': [daily_screen_time_minutes],
            'weekly_sessions': [weekly_sessions],
            'avg_session_duration_minutes': [avg_session_duration_minutes],
            'posts_per_week': [posts_per_week],
            'likes_per_day': [likes_per_day],
            'comments_per_day': [comments_per_day],
            'followers_count': [followers_count],
            'following_count': [following_count],
            'daily_notifications': [daily_notifications]
        })

        scaled_data = scaler.transform(data)

        prediction = model.predict(scaled_data)[0]

        if prediction <= 3:
            pred_text = 'Низкая зависимость'
        elif prediction <= 7:
            pred_text = 'Средняя зависимость'
        else:
            pred_text = 'Высокая зависимость'

        return render_template(
            'predict.html',
            prediction=round(float(prediction), 2),
            pred_text=pred_text
        )

    except Exception as error:

        return render_template(
            'error.html',
            error=error
        )


if __name__ == '__main__':
    app.run(debug=True)