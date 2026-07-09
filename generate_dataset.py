import pandas as pd
import numpy as np
from paths import resolve_writable_dir

DATA_DIR = resolve_writable_dir("data")
DATA_PATH = DATA_DIR / "healthcare_risk_data.csv"
DATASET_URL = "https://raw.githubusercontent.com/kinir/catboost-with-pipelines/master/cardiovascular-disease-dataset/original/cardio_train.csv"


def calculate_risk(row: pd.Series) -> str:
    score = 0
    # Presence of cardiovascular disease is a major risk factor
    if row["cardio"] == 1:
        score += 4

    # Age factors
    if row["age_years"] >= 55:
        score += 2
    elif row["age_years"] >= 40:
        score += 1

    # BMI factors
    if row["bmi"] >= 30:  # Obese
        score += 2
    elif row["bmi"] >= 25:  # Overweight
        score += 1

    # Blood pressure factors
    if row["ap_hi"] >= 140 or row["ap_lo"] >= 90:  # Hypertension Stage 1/2
        score += 2
    elif row["ap_hi"] >= 120 or row["ap_lo"] >= 80:  # Elevated/Prehypertension
        score += 1

    # Cholesterol level
    if row["cholesterol"] == 3:  # Well above normal
        score += 2
    elif row["cholesterol"] == 2:  # Above normal
        score += 1

    # Glucose level
    if row["gluc"] == 3:  # Well above normal
        score += 2
    elif row["gluc"] == 2:  # Above normal
        score += 1

    # Smoking
    if row["smoke"] == 1:
        score += 1

    # Alcohol consumption
    if row["alco"] == 1:
        score += 1

    # Physical activity (0 means inactive, which adds risk)
    if row["active"] == 0:
        score += 1

    if score >= 8:
        return "High"
    elif score >= 4:
        return "Medium"
    else:
        return "Low"


def main() -> None:
    print(f"Downloading real-world cardiovascular dataset from: {DATASET_URL}...")
    try:
        # Load dataset
        df = pd.read_csv(DATASET_URL, sep=";")
        print(f"Loaded raw dataset with {len(df)} rows.")

        # 1. Preprocess features
        df["age_years"] = (df["age"] / 365.25).round().astype(int)
        df["bmi"] = round(df["weight"] / ((df["height"] / 100) ** 2), 1)

        # 2. Clean anomalies
        # Systolic (ap_hi) and Diastolic (ap_lo) blood pressure cleaning
        df = df[(df["ap_hi"] >= 80) & (df["ap_hi"] <= 220)]
        df = df[(df["ap_lo"] >= 45) & (df["ap_lo"] <= 120)]
        df = df[df["ap_hi"] > df["ap_lo"]]

        # BMI anomaly cleaning
        df = df[(df["bmi"] >= 14) & (df["bmi"] <= 60)]
        print(f"Cleaned dataset. Remaining rows: {len(df)}")

        # 3. Map codes to human-readable strings matching the web interface
        df["gender"] = df["gender"].map({1: "Female", 2: "Male"})
        df["cholesterol"] = df["cholesterol"].map({1: "Normal", 2: "Above Normal", 3: "Well Above Normal"})
        df["glucose"] = df["gluc"].map({1: "Normal", 2: "Above Normal", 3: "Well Above Normal"})
        df["smoking"] = df["smoke"].map({0: "No", 1: "Yes"})
        df["alcohol"] = df["alco"].map({0: "No", 1: "Yes"})
        df["physical_activity"] = df["active"].map({0: "No", 1: "Yes"})

        # 4. Assign Risk Level using clinical rules
        print("Calculating risk levels based on clinical rules and outcomes...")
        df["risk_level"] = df.apply(calculate_risk, axis=1)

        # Rename columns to match desired features
        df = df.rename(columns={"age_years": "age"})

        # Save processed features
        output_features = [
            "age",
            "gender",
            "height",
            "weight",
            "bmi",
            "ap_hi",
            "ap_lo",
            "cholesterol",
            "glucose",
            "smoking",
            "alcohol",
            "physical_activity",
            "risk_level",
        ]
        processed_df = df[output_features]

        # Check distribution
        print("\nRisk Level Distribution:")
        print(processed_df["risk_level"].value_counts())

        DATA_DIR.mkdir(exist_ok=True)
        processed_df.to_csv(DATA_PATH, index=False)
        print(f"\nSuccessfully created processed dataset at: {DATA_PATH} with {len(processed_df)} records.")

    except Exception as e:
        print(f"Failed to fetch or process dataset: {e}")
        raise


if __name__ == "__main__":
    main()
