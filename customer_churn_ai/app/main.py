from pathlib import Path

from flask import Flask, jsonify, render_template, request

from src.config import MODEL_PATH
from src.explain import explain_prediction
from src.predict import ValidationError, load_pipeline, predict_churn, validate_input


def create_app(model_path: Path = MODEL_PATH) -> Flask:
    app = Flask(__name__)
    app.config["JSON_AS_ASCII"] = False
    pipeline = load_pipeline(model_path)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/")
    def index():
        return render_template("index.html", error=None)

    @app.post("/predict")
    def predict():
        try:
            values = validate_input(request.form)
            result = predict_churn(pipeline, values)
            reasons = explain_prediction(values, pipeline)
            return render_template(
                "result.html", result=result, reasons=reasons
            )
        except ValidationError as error:
            return (
                render_template("index.html", error=str(error)),
                400,
            )

    @app.post("/api/predict")
    def api_predict():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return (
                jsonify({"error": "JSON object is required"}),
                400,
            )

        try:
            values = validate_input(payload)
            result = predict_churn(pipeline, values)
            reasons = explain_prediction(values, pipeline)
            return jsonify({"prediction": result, "reasons": reasons})
        except ValidationError as error:
            return jsonify({"error": str(error)}), 400

    return app


def main() -> None:
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=False)


if __name__ == "__main__":
    main()
