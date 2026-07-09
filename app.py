import joblib
import pandas as pd
from flask import Flask, flash, redirect, render_template, request, url_for

from database import fetch_recent_predictions, initialize_database, risk_counts, save_prediction
from paths import resolve_writable_dir

MODEL_DIR = resolve_writable_dir("models")
MODEL_PATH = MODEL_DIR / "risk_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.joblib"

app = Flask(__name__)
app.config["SECRET_KEY"] = "development-secret-key"


def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    return joblib.load(METRICS_PATH)


def parse_prediction_form(form) -> dict:
    height = float(form["height"])
    weight = float(form["weight"])
    # Calculate BMI
    bmi = round(weight / ((height / 100) ** 2), 1)
    
    return {
        "patient_name": form.get("patient_name", "Anonymous").strip() or "Anonymous",
        "age": int(form["age"]),
        "gender": form["gender"],
        "height": height,
        "weight": weight,
        "bmi": bmi,
        "ap_hi": int(form["ap_hi"]),
        "ap_lo": int(form["ap_lo"]),
        "cholesterol": form["cholesterol"],
        "glucose": form["glucose"],
        "smoking": form["smoking"],
        "alcohol": form["alcohol"],
        "physical_activity": form["physical_activity"],
    }


@app.route("/")
def index():
    metrics = load_metrics()
    return render_template("index.html", metrics=metrics)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    model = load_model()

    if request.method == "POST":
        if model is None:
            flash(
                f"Model is missing at {MODEL_PATH}. Run `python generate_dataset.py`, then `python train_model.py`.",
                "error",
            )
            return redirect(url_for("predict"))

        try:
            form_data = parse_prediction_form(request.form)
        except (KeyError, ValueError):
            flash("Please check all input values and try again.", "error")
            return redirect(url_for("predict"))

        # Reconstruct DataFrame matching model features order
        features = pd.DataFrame(
            [
                {
                    "age": form_data["age"],
                    "gender": form_data["gender"],
                    "height": form_data["height"],
                    "weight": form_data["weight"],
                    "bmi": form_data["bmi"],
                    "ap_hi": form_data["ap_hi"],
                    "ap_lo": form_data["ap_lo"],
                    "cholesterol": form_data["cholesterol"],
                    "glucose": form_data["glucose"],
                    "smoking": form_data["smoking"],
                    "alcohol": form_data["alcohol"],
                    "physical_activity": form_data["physical_activity"],
                }
            ]
        )

        predicted_risk = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        confidence = round(float(max(probabilities)) * 100, 2)
        
        # Save to database
        save_prediction(form_data, predicted_risk, confidence)

        return render_template(
            "predict.html",
            result={"risk": predicted_risk, "confidence": confidence, "patient": form_data["patient_name"]},
        )

    return render_template("predict.html", result=None)


@app.route("/analytics")
def analytics():
    metrics = load_metrics()
    counts = {"Low": 0, "Medium": 0, "High": 0}
    counts.update(risk_counts())
    recent_predictions = fetch_recent_predictions()
    return render_template(
        "analytics.html",
        counts=counts,
        metrics=metrics,
        recent_predictions=recent_predictions,
    )


@app.route("/report")
def report():
    return render_template("report.html")


if __name__ == "__main__":
    initialize_database()
    app.run(debug=True)
