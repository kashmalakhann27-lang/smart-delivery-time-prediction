import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Smart Delivery Time Prediction", layout="centered")

MODEL_DIR = Path(__file__).resolve().parent / "models"


@st.cache_resource
def load_models():
    regression = joblib.load(MODEL_DIR / "delivery_time_model.pkl")
    classifier = joblib.load(MODEL_DIR / "delay_classifier.pkl")
    return regression, classifier


@st.cache_data
def load_metrics():
    with (MODEL_DIR / "metrics.json").open(encoding="utf-8") as file:
        return json.load(file)


st.title("Smart Delivery Time Prediction")
st.write("Estimate an order's delivery time and its chance of arriving late.")
st.caption("Academic demonstration using a synthetic dataset, not live delivery-company data.")

try:
    reg_model, clf_model = load_models()
    metrics = load_metrics()
except (FileNotFoundError, OSError, json.JSONDecodeError, ModuleNotFoundError):
    st.error("Model files or metrics are missing or incompatible. Run `python train_models.py`, then refresh this app.")
    st.stop()

ranges = metrics["dataset"]["input_ranges"]
traffic_options = metrics["dataset"]["traffic_options"]
weather_options = metrics["dataset"]["weather_options"]

st.subheader("Enter order details")
col1, col2 = st.columns(2)
with col1:
    distance = st.number_input(
        "Delivery distance (km)", min_value=float(ranges["distance_km"][0]),
        max_value=float(ranges["distance_km"][1]), value=5.0, step=0.5
    )
    traffic = st.selectbox("Traffic condition", traffic_options)
    weather = st.selectbox("Weather", weather_options)
with col2:
    prep = st.number_input(
        "Kitchen preparation time (minutes)", min_value=int(ranges["prep_time_min"][0]),
        max_value=int(ranges["prep_time_min"][1]), value=15, step=1
    )
    hour = st.slider(
        "Order hour (24-hour format)", min_value=int(ranges["order_hour"][0]),
        max_value=int(ranges["order_hour"][1]), value=18
    )

if st.button("Predict delivery", type="primary", use_container_width=True):
    sample = pd.DataFrame([{
        "distance_km": distance, "traffic": traffic, "weather": weather,
        "prep_time_min": prep, "order_hour": hour
    }])
    predicted_minutes = max(1.0, float(reg_model.predict(sample)[0]))
    delay_probability = float(clf_model.predict_proba(sample)[0][1])

    st.subheader("Prediction")
    result1, result2 = st.columns(2)
    result1.metric("Estimated delivery time", f"{predicted_minutes:.1f} min")
    result2.metric("Delay probability", f"{delay_probability * 100:.1f}%")
    if delay_probability >= 0.5:
        st.warning("Prediction: Delayed")
    else:
        st.success("Prediction: On-Time")
    st.caption(
        "Ground-truth delayed label: delivery_time_min > "
        "(25 + distance_km × 1.7 + prep_time_min × 0.55) + 5. "
        "The displayed class uses a 50% probability threshold."
    )

    st.subheader("Weather and traffic impact")
    weather_frame = pd.DataFrame([
        {"distance_km": distance, "traffic": traffic, "weather": w,
         "prep_time_min": prep, "order_hour": hour}
        for w in weather_options
    ])
    st.caption(f"Weather impact (traffic: {traffic})")
    st.bar_chart(
        pd.DataFrame({"Estimated minutes": reg_model.predict(weather_frame)}, index=weather_options),
        color="#22C55E",
    )

    traffic_frame = pd.DataFrame([
        {"distance_km": distance, "traffic": t, "weather": weather,
         "prep_time_min": prep, "order_hour": hour}
        for t in traffic_options
    ])
    # Numbered labels keep the bars in Low -> Medium -> High order (charts sort labels A-Z).
    traffic_labels = [f"{i + 1}. {t}" for i, t in enumerate(traffic_options)]
    st.caption(f"Traffic impact (weather: {weather})")
    st.bar_chart(
        pd.DataFrame({"Estimated minutes": reg_model.predict(traffic_frame)}, index=traffic_labels),
        color="#22C55E",
    )

    scenarios = pd.DataFrame([
        {"distance_km": distance, "traffic": t, "weather": w,
         "prep_time_min": prep, "order_hour": hour}
        for t in traffic_options for w in weather_options
    ])
    values = reg_model.predict(scenarios)
    worst, best = scenarios.iloc[values.argmax()], scenarios.iloc[values.argmin()]
    st.write(
        f"For this order, {worst['traffic']} traffic with {worst['weather']} weather takes about "
        f"**{values.max() - values.min():.1f} minutes longer** than {best['traffic']} traffic "
        f"with {best['weather']} weather."
    )

with st.expander("Model performance"):
    left, right = st.columns(2)
    with left:
        st.markdown("**Linear Regression**")
        st.metric("R²", f"{metrics['regression']['r2']:.3f}")
        st.metric("MAE", f"{metrics['regression']['mae']:.2f} min")
    with right:
        st.markdown("**Random Forest Classifier**")
        st.metric("Accuracy", f"{metrics['classification']['accuracy']:.3f}")
        st.metric("Precision", f"{metrics['classification']['precision']:.3f}")
        st.metric("Recall", f"{metrics['classification']['recall']:.3f}")
        st.metric("F1-score", f"{metrics['classification']['f1']:.3f}")
    st.caption("Metrics are calculated on the held-out 20% test split.")
