from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_absolute_error, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "delivery_data.csv"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

FEATURES = ["distance_km", "traffic", "weather", "prep_time_min", "order_hour"]
NUMERIC = ["distance_km", "prep_time_min", "order_hour"]
CATEGORICAL = ["traffic", "weather"]

df = pd.read_csv(DATA_PATH)
required = FEATURES + ["delivery_time_min", "delayed"]
missing_columns = sorted(set(required) - set(df.columns))
if missing_columns:
    raise ValueError(f"Dataset is missing required columns: {missing_columns}")
if df[required].isna().any().any():
    raise ValueError("Dataset contains missing values in required columns.")
if not set(df["delayed"].unique()).issubset({0, 1}):
    raise ValueError("'delayed' must contain only 0 and 1.")

X = df[FEATURES]
y_time = df["delivery_time_min"]
y_delay = df["delayed"].astype(int)

def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("numeric", "passthrough", NUMERIC),
        ],
        remainder="drop",
    )

X_train, X_test, time_train, time_test, delay_train, delay_test = train_test_split(
    X, y_time, y_delay, test_size=0.20, random_state=42, stratify=y_delay
)

regression_model = Pipeline([
    ("preprocess", make_preprocessor()),
    ("model", LinearRegression()),
])
classification_model = Pipeline([
    ("preprocess", make_preprocessor()),
    ("model", RandomForestClassifier(
        n_estimators=100, max_depth=8, random_state=42
    )),
])

regression_model.fit(X_train, time_train)
classification_model.fit(X_train, delay_train)

time_predictions = regression_model.predict(X_test)
delay_predictions = classification_model.predict(X_test)

metrics = {
    "regression": {
        "r2": round(float(r2_score(time_test, time_predictions)), 4),
        "mae": round(float(mean_absolute_error(time_test, time_predictions)), 4),
    },
    "classification": {
        "accuracy": round(float(accuracy_score(delay_test, delay_predictions)), 4),
        "precision": round(float(precision_score(delay_test, delay_predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(delay_test, delay_predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(delay_test, delay_predictions, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(delay_test, delay_predictions).tolist(),
    },
    "dataset": {
        "rows": int(len(df)),
        "input_ranges": {
            "distance_km": [float(df["distance_km"].min()), float(df["distance_km"].max())],
            "prep_time_min": [int(df["prep_time_min"].min()), int(df["prep_time_min"].max())],
            "order_hour": [int(df["order_hour"].min()), int(df["order_hour"].max())],
        },
        "traffic_options": [value for value in ["Low", "Medium", "High"] if value in df["traffic"].unique()],
        "weather_options": [value for value in ["Clear", "Cloudy", "Rainy", "Stormy"] if value in df["weather"].unique()],
    },
    "delayed_rule": "delayed = 1 when delivery_time_min > (25 + distance_km * 1.7 + prep_time_min * 0.55) + 5; otherwise 0.",
}

joblib.dump(regression_model, MODEL_DIR / "delivery_time_model.pkl")
joblib.dump(classification_model, MODEL_DIR / "delay_classifier.pkl")
(MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")

print("Training complete. Models and metrics saved in the models/ folder.")
print(f"Linear Regression — R²: {metrics['regression']['r2']:.4f}, MAE: {metrics['regression']['mae']:.2f} min")
print("Random Forest — "
      f"Accuracy: {metrics['classification']['accuracy']:.4f}, "
      f"Precision: {metrics['classification']['precision']:.4f}, "
      f"Recall: {metrics['classification']['recall']:.4f}, "
      f"F1: {metrics['classification']['f1']:.4f}")
print("Confusion matrix (actual rows: On-Time, Delayed; predicted columns: On-Time, Delayed):")
print(metrics["classification"]["confusion_matrix"])
