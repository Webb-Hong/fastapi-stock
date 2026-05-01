import os
import streamlit as st
import requests
import pandas as pd
import numpy as np
import base64
from io import BytesIO

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def b64_to_image(b64_str: str) -> BytesIO:
    return BytesIO(base64.b64decode(b64_str))


# ===== Page config =====
st.set_page_config(page_title="Stock Prediction Dashboard", page_icon="📈", layout="wide")

# ===== Session state =====
for key in ("analysis", "prediction", "fourier"):
    if key not in st.session_state:
        st.session_state[key] = None

# ===== UI =====
st.title("📈 Stock Prediction Dashboard")
st.markdown("### Time Series Analysis & Forecasting")

# ===== Sidebar =====
st.sidebar.header("⚙️ Settings")
ticker       = st.sidebar.text_input("📌 Stock Ticker", "2330.TW")
run_analysis = st.sidebar.button("📊 Run Analysis")
cutoff       = st.sidebar.slider("🎚️ Frequency Cutoff", 0.0, 0.5, 0.3, 0.01)
run_fourier  = st.sidebar.button("🔬 Run Fourier Transform")
forecast_days = st.sidebar.slider("📅 Forecast Days", 1, 30, 5)
run_prediction = st.sidebar.button("🤖 Run Prediction")

# =========================
# Run Analysis
# =========================
if run_analysis:
    with st.spinner("Analyzing..."):
        try:
            res = requests.get(f"{API_URL}/analyze/{ticker}")
            data = res.json()
            if "error" in data:
                st.error(data["error"])
            else:
                st.session_state.analysis = data
        except Exception as e:
            st.error(f"Request failed: {e}")

# =========================
# Run Fourier
# =========================
if run_fourier:
    with st.spinner("Running Fourier Transform..."):
        try:
            res = requests.get(f"{API_URL}/fourier/{ticker}", params={"cutoff": cutoff})
            data = res.json()
            if "error" in data:
                st.error(data["error"])
            else:
                st.session_state.fourier = data
        except Exception as e:
            st.error(f"Request failed: {e}")

# =========================
# Run Prediction
# =========================
if run_prediction:
    with st.spinner("Predicting..."):
        try:
            res = requests.get(
                f"{API_URL}/predict/{ticker}",
                params={"forecast_days": forecast_days, "cutoff": cutoff},
            )
            data = res.json()
            if "error" in data:
                st.error(data["error"])
                st.session_state.prediction = None
            else:
                st.session_state.prediction = data
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.session_state.prediction = None

# =========================
# Analysis Section
# =========================
if st.session_state.analysis:
    st.success("Analysis Completed!")
    st.subheader("📈 Price Analysis")
    st.image(b64_to_image(st.session_state.analysis["price_plot"]))
    st.subheader("📉 Log Return Analysis")
    st.image(b64_to_image(st.session_state.analysis["log_plot"]))

# =========================
# Fourier Section
# =========================
if st.session_state.fourier:
    st.success("Fourier Transform Completed!")
    fourier_data = st.session_state.fourier
    st.subheader("📉 Denoised Log Return")
    if "denoise_plot" in fourier_data:
        st.image(b64_to_image(fourier_data["denoise_plot"]))
    else:
        st.warning("⚠️ Denoised plot not available")

# =========================
# Prediction Section
# =========================
if st.session_state.prediction:
    res = st.session_state.prediction

    st.success("Prediction Completed!")

    if "error" in res:
        st.error(res["error"])
        st.stop()

    if "arima_order" in res and res["arima_order"] is not None:
        st.info(f"ARIMA order (p,d,q): {res['arima_order']}")

    st.subheader("📊 Forecast Comparison")
    if "plot_price" in res:
        st.image(b64_to_image(res["plot_price"]))
    if "plot_log" in res:
        st.image(b64_to_image(res["plot_log"]))

    df_price = pd.DataFrame(res.get("table_price", []))
    df_log   = pd.DataFrame(res.get("table_log", []))

    if not df_price.empty:
        st.subheader("📋 Price Table")
        st.dataframe(df_price, use_container_width=True)

    if not df_log.empty:
        st.subheader("📋 Log Return Table")
        st.dataframe(df_log, use_container_width=True)

    # ===== Model Evaluation =====
    st.subheader("📌 Model Evaluation")

    def compute_metrics(actual, pred):
        actual = np.array(actual, dtype=float)
        pred   = np.array(pred, dtype=float)
        mask   = ~np.isnan(pred)
        actual, pred = actual[mask], pred[mask]

        if len(actual) < 2:
            return None

        mae  = np.mean(np.abs(actual - pred))
        rmse = np.sqrt(np.mean((actual - pred) ** 2))
        mape = np.mean(np.abs((actual - pred) / (actual + 1e-8))) * 100

        ss_res = np.sum((actual - pred) ** 2)
        ss_tot = np.sum((actual - np.mean(actual)) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        direction_acc = np.mean(np.sign(np.diff(actual)) == np.sign(np.diff(pred)))

        return mae, rmse, mape, r2, direction_acc

    models = ["arima", "xgboost", "lstm", "seq2seq", "attention"]

    # Price metrics
    price_metrics = {}
    for model in models:
        col = f"{model}_price"
        if col in df_price.columns:
            m = compute_metrics(df_price["actual_price"], df_price[col])
            if m:
                price_metrics[model.upper()] = dict(zip(["MAE", "RMSE", "MAPE", "R2", "Direction Acc"], m))

    if price_metrics:
        st.markdown("### 💰 Price Metrics")
        df_pm = pd.DataFrame(price_metrics).T
        st.dataframe(df_pm, use_container_width=True)
        st.success(f"🏆 Best Model (Price RMSE): {df_pm['RMSE'].idxmin()}")

    # Log return metrics
    log_metrics = {}
    for model in models:
        col = f"{model}_log_return"
        if col in df_log.columns:
            m = compute_metrics(df_log["actual_log_return"], df_log[col])
            if m:
                log_metrics[model.upper()] = dict(zip(["MAE", "RMSE", "MAPE", "R2", "Direction Acc"], m))

    if log_metrics:
        st.markdown("### 📉 Log Return Metrics")
        df_lm = pd.DataFrame(log_metrics).T
        st.dataframe(df_lm, use_container_width=True)
        st.success(f"🏆 Best Model (Log Return RMSE): {df_lm['RMSE'].idxmin()}")
