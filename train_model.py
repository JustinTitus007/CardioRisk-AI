import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from paths import resolve_writable_dir

DATA_PATH = resolve_writable_dir("data") / "healthcare_risk_data.csv"
MODEL_DIR = resolve_writable_dir("models")
MODEL_PATH = MODEL_DIR / "risk_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.joblib"

NUMERIC_FEATURES = ["age", "height", "weight", "bmi", "ap_hi", "ap_lo"]
CATEGORICAL_FEATURES = ["gender", "cholesterol", "glucose", "smoking", "alcohol", "physical_activity"]
TARGET = "risk_level"


def train() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset missing at {DATA_PATH}. Run `python generate_dataset.py` first.")

    print(f"Loading preprocessed dataset from {DATA_PATH}...")
    data = pd.read_csv(DATA_PATH)
    x = data[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = data[TARGET]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    # Let's train a Random Forest Classifier
    # Tuned parameters for optimal balance of speed and precision
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        class_weight="balanced",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )

    print("Training Random Forest classifier pipeline...")
    pipeline.fit(x_train, y_train)
    predictions = pipeline.predict(x_test)

    # Metrics evaluation
    labels = ["Low", "Medium", "High"]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, predictions)), 4),
        "classification_report": classification_report(y_test, predictions, output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "labels": labels,
        "training_rows": len(x_train),
        "testing_rows": len(x_test),
        "features": NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    }

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    joblib.dump(metrics, METRICS_PATH)
    print(f"Saved trained model pipeline to {MODEL_PATH}")
    print(f"Saved training metrics to {METRICS_PATH}")
    print(f"Model Accuracy on Test Set: {metrics['accuracy']:.2%}")


if __name__ == "__main__":
    train()
