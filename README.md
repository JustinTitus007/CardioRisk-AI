# AI-Powered Smart Healthcare Risk Prediction System

A production-ready Flask project demonstrating how machine learning can assist in healthcare risk screening workflows. The system is trained on a real-world clinical dataset, persists patient prediction transactions in SQLite, and displays results and model metrics via a premium analytics dashboard.

## What This Project Demonstrates

- **Real-World Dataset Integration:** Trained on the **Kaggle Cardiovascular Disease Dataset (70,000 records)**.
- **Clinical Data Cleaning:** Outlier filtering for blood pressure and BMI indices.
- **Machine Learning Pipeline:** Preprocessing (StandardScaler + OneHotEncoder) combined with a tuned `RandomForestClassifier` to estimate patient risk levels.
- **Live Interactive UI:** Beautiful, modern theme featuring a client-side JavaScript BMI calculator, interactive form, and hover-triggered micro-animations.
- **Data Persistence:** SQLite database schema tracking transaction histories and confidence intervals.
- **Analytics Dashboard:** Confusion matrix visualization, key performance indicators (accuracy, sample sizes), and recent prediction tables.

## Project Architecture

```text
User Input (Form) --[Height/Weight/BP]--> client-side JavaScript (BMI Calc)
    |
    v
Flask Web App (app.py)
    |
    +--> Preprocessing Pipeline & Random Forest Model (risk_model.joblib)
    |
    +--> SQLite Database (predictions.db)
    |
    v
Risk Results + Analytics Dashboard (confusion matrix & historical charts)
```

## Dataset Features & Schema

The model learns from the following patient features:
- `age`: Patient's age (in years)
- `gender`: Female or Male
- `height`: Height (in cm)
- `weight`: Weight (in kg)
- `bmi`: Body Mass Index (calculated from height & weight)
- `ap_hi`: Systolic blood pressure (mmHg)
- `ap_lo`: Diastolic blood pressure (mmHg)
- `cholesterol`: Normal, Above Normal, or Well Above Normal
- `glucose`: Normal, Above Normal, or Well Above Normal
- `smoking`: Smoking status (Yes/No)
- `alcohol`: Alcohol consumption (Yes/No)
- `physical_activity`: Active or Inactive (Yes/No)

The model predicts a target `risk_level` (Low, Medium, High) mapped using clinical risk scoring indicators.

## Tech Stack

- **Backend:** Python, Flask
- **Machine Learning:** scikit-learn, pandas, NumPy, joblib
- **Database:** SQLite
- **Frontend:** Vanilla CSS (Outfit Font, Glassmorphic cards, Flexbox/Grid layouts), HTML5, JavaScript

## Setup & Running Locally

1. **Activate your Python environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

2. **Install project dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Fetch & Clean the Real Dataset:**
   Downloads the Kaggle Cardio dataset, applies clinical range filters, and saves it locally.
   ```powershell
   python generate_dataset.py
   ```

4. **Train the Pipeline:**
   Trains the Random Forest model and exports metrics.
   ```powershell
   python train_model.py
   ```

5. **Launch the Flask App:**
   ```powershell
   python app.py
   ```
   Open `http://127.0.0.1:5000` in your web browser.

---

> **Disclaimer:** This project is for educational and portfolio demonstration only. It has not been clinically validated and must not be used for medical diagnosis or treatment decisions.
