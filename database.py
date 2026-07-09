import sqlite3
from pathlib import Path
from paths import resolve_writable_dir


def resolve_database_path() -> Path:
    return resolve_writable_dir("data") / "predictions.db"


DB_PATH = resolve_database_path()


def get_connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(str(DB_PATH))
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    # Portfolio-friendly DB initialization: if the database has the old schema, 
    # we will drop and recreate it to ensure zero SQL execution errors during demo.
    with get_connection() as connection:
        # Check if table exists and has old columns (like 'blood_pressure')
        cursor = connection.execute("PRAGMA table_info(predictions)")
        columns = [row["name"] for row in cursor.fetchall()]
        
        if columns and "blood_pressure" in columns:
            print("Old database schema detected. Dropping old 'predictions' table...")
            connection.execute("DROP TABLE predictions")

        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_name TEXT NOT NULL,
                age INTEGER NOT NULL,
                gender TEXT NOT NULL,
                height REAL NOT NULL,
                weight REAL NOT NULL,
                bmi REAL NOT NULL,
                ap_hi INTEGER NOT NULL,
                ap_lo INTEGER NOT NULL,
                cholesterol TEXT NOT NULL,
                glucose TEXT NOT NULL,
                smoking TEXT NOT NULL,
                alcohol TEXT NOT NULL,
                physical_activity TEXT NOT NULL,
                predicted_risk TEXT NOT NULL,
                confidence REAL NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        print("Database initialized successfully.")


def save_prediction(form_data: dict, predicted_risk: str, confidence: float) -> None:
    with get_connection() as connection:
        connection.execute(
            """
            INSERT INTO predictions (
                patient_name, age, gender, height, weight, bmi, ap_hi, ap_lo,
                cholesterol, glucose, smoking, alcohol, physical_activity,
                predicted_risk, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                form_data["patient_name"],
                form_data["age"],
                form_data["gender"],
                form_data["height"],
                form_data["weight"],
                form_data["bmi"],
                form_data["ap_hi"],
                form_data["ap_lo"],
                form_data["cholesterol"],
                form_data["glucose"],
                form_data["smoking"],
                form_data["alcohol"],
                form_data["physical_activity"],
                predicted_risk,
                confidence,
            ),
        )


def fetch_recent_predictions(limit: int = 10) -> list[sqlite3.Row]:
    with get_connection() as connection:
        return connection.execute(
            """
            SELECT *
            FROM predictions
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()


def risk_counts() -> dict[str, int]:
    with get_connection() as connection:
        rows = connection.execute(
            """
            SELECT predicted_risk, COUNT(*) AS total
            FROM predictions
            GROUP BY predicted_risk
            """
        ).fetchall()
    return {row["predicted_risk"]: row["total"] for row in rows}
