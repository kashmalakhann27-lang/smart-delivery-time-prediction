# Smart Delivery Time Prediction

A Streamlit machine-learning demo with two models:

- **Linear Regression** estimates delivery time in minutes.
- **Random Forest Classifier** predicts On-Time/Delayed and estimates delay probability.

The app also compares predicted delivery time across weather and traffic conditions.

## Project files

- `app.py` — Streamlit interface and prediction visualizations.
- `train_models.py` — trains both models and writes evaluation metrics.
- `data/delivery_data.csv` — 1,200-row synthetic dataset.
- `models/delivery_time_model.pkl` — trained Linear Regression pipeline.
- `models/delay_classifier.pkl` — trained Random Forest pipeline.
- `models/metrics.json` — held-out test metrics and dataset input ranges.
- `.streamlit/config.toml` — dark black/green theme.
- `requirements.txt` — pinned direct dependency versions.

## Dataset columns

| Column | Meaning |
|---|---|
| `distance_km` | Delivery distance in kilometres |
| `traffic` | Low, Medium, or High |
| `weather` | Clear, Cloudy, Rainy, or Stormy |
| `prep_time_min` | Kitchen preparation time in minutes |
| `order_hour` | Order hour (9–22 in this dataset) |
| `delivery_time_min` | Actual delivery time; regression target |
| `delayed` | 0 = On-Time, 1 = Delayed; classification target |

The actual numeric input ranges in this CSV are distance **1–20 km**, preparation time **5–35 minutes**, and order hour **9–22**. The app reads these ranges from `models/metrics.json`.

**Delayed-label rule:** `delayed = 1` when `delivery_time_min > (25 + distance_km * 1.7 + prep_time_min * 0.55) + 5`; otherwise `delayed = 0`.

## Run locally

Use Python 3.11 or newer. From the project folder:

```bash
python -m pip install -r requirements.txt
python train_models.py
streamlit run app.py
```

The training script saves both `.pkl` model files and `models/metrics.json`. The app displays the saved R², MAE, accuracy, precision, recall, and F1-score.

### Current held-out test results

| Model | Metric | Result |
|---|---|---:|
| Linear Regression | R² | 0.9188 |
| Linear Regression | MAE | 3.94 minutes |
| Random Forest | Accuracy | 0.8417 |
| Random Forest | Precision | 0.8492 |
| Random Forest | Recall | 0.8492 |
| Random Forest | F1-score | 0.8492 |

These scores are reproducible by running `python train_models.py` with the pinned training-library versions.

## Deploy on Streamlit Community Cloud

1. Push the complete project folder to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and sign in with GitHub.
3. Create an app, select the repository and branch, and set the main file path to `app.py`. Under Advanced settings, choose Python 3.12 (the pinned packages need 3.11+).
4. Deploy. `app.py` must be at the repository root. Keep `requirements.txt`, `models/`, `data/`, and `.streamlit/config.toml` in the repository.

## Academic-use note

The dataset is synthetic and is not collected from a real restaurant or delivery company. Model scores demonstrate the machine-learning workflow and should not be represented as real-world delivery performance.
