import os
import time
import base64
import datetime
from io import BytesIO

import streamlit as st
import requests
import pandas as pd
import numpy as np

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def b64_to_image(b64_str: str) -> BytesIO:
    return BytesIO(base64.b64decode(b64_str))


# ===== Page config =====
st.set_page_config(page_title="Stock Prediction Dashboard", page_icon="📈", layout="wide")

# ===== Session state =====
for key in ("analysis", "prediction", "fourier", "search_result", "custom_result", "custom_search_result"):
    if key not in st.session_state:
        st.session_state[key] = None

# ===== UI =====
st.title("📈 Stock Prediction Dashboard")
st.markdown("### Time Series Analysis & Forecasting")

# ===== Sidebar =====
st.sidebar.header("⚙️ Settings")
ticker = st.sidebar.text_input("📌 Stock Ticker", "2330.TW")
start_date_input = st.sidebar.date_input(
    "📅 Data Start Date",
    value=datetime.date(2015, 1, 1),
    min_value=datetime.date(2000, 1, 1),
    max_value=datetime.date.today() - datetime.timedelta(days=365),
    help="Earliest date for downloading historical data. Needs at least ~100 trading days.",
)
start_date = start_date_input.strftime("%Y-%m-%d")

mode = st.sidebar.radio(
    "🎯 Prediction Mode",
    options=[
        "Mode 1: Manual Cutoff",
        "Mode 2: Auto Search Cutoff",
        "Mode 3: Custom Model",
    ],
)

# ===== Mode 1: Manual Cutoff =====
if mode == "Mode 1: Manual Cutoff":
    st.sidebar.markdown("---")
    run_analysis = st.sidebar.button("📊 Run Analysis")
    cutoff = st.sidebar.slider("🎚️ Frequency Cutoff", 0.0, 0.5, 0.3, 0.01)
    run_fourier = st.sidebar.button("🔬 Run Fourier Transform")
    forecast_days = st.sidebar.slider("📅 Forecast Days", 1, 30, 5)
    run_prediction = st.sidebar.button("🤖 Run Prediction")

    if run_analysis:
        with st.spinner("Analyzing..."):
            try:
                res = requests.get(f"{API_URL}/analyze/{ticker}", params={"start_date": start_date})
                data = res.json()
                if "error" in data:
                    st.error(data["error"])
                else:
                    st.session_state.analysis = data
            except Exception as e:
                st.error(f"Request failed: {e}")

    if run_fourier:
        with st.spinner("Running Fourier Transform..."):
            try:
                res = requests.get(f"{API_URL}/fourier/{ticker}", params={"cutoff": cutoff, "start_date": start_date})
                data = res.json()
                if "error" in data:
                    st.error(data["error"])
                else:
                    st.session_state.fourier = data
            except Exception as e:
                st.error(f"Request failed: {e}")

    if run_prediction:
        with st.spinner("Predicting..."):
            try:
                res = requests.get(
                    f"{API_URL}/predict/{ticker}",
                    params={"forecast_days": forecast_days, "cutoff": cutoff, "start_date": start_date},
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

# ===== Mode 2: Auto Search Cutoff =====
elif mode == "Mode 2: Auto Search Cutoff":
    st.sidebar.markdown("---")
    st.sidebar.info(
        "Search the optimal Fourier cutoff via 4-fold time series CV.\n\n"
        "ARIMA / XGBoost: ~2–3 min.  LSTM / Seq2Seq / Attention: ~5–10 min."
    )

    forecast_days_mode2 = st.sidebar.slider("📅 Forecast Days", 1, 30, 5)
    selected_model = st.sidebar.selectbox(
        "🤖 Model",
        options=["arima", "xgboost", "lstm", "seq2seq", "attention"],
        index=0,
        help="ARIMA is fastest; Seq2Seq/Attention are more accurate but slower.",
    )

    run_search = st.sidebar.button("🔍 Search Optimal Cutoff", key="mode2_search")

    if run_search:
        # Reset any prior result so we don't render stale data alongside progress.
        st.session_state.search_result = None
        st.session_state.prediction = None

        try:
            # Kick off the background job.
            start_resp = requests.post(
                f"{API_URL}/search/start/{ticker}",
                params={"forecast_days": forecast_days_mode2, "model_name": selected_model, "start_date": start_date},
                timeout=30,
            )
            start_data = start_resp.json()
            if "error" in start_data:
                st.error(f"❌ Failed to start search: {start_data['error']}")
            else:
                job_id = start_data["job_id"]
                progress_bar = st.progress(0.0)
                status_box = st.empty()

                final_data = None
                error_msg = None
                t_start = time.time()

                # Poll loop — Streamlit re-renders placeholders in-place.
                while True:
                    time.sleep(0.5)
                    try:
                        status_resp = requests.get(
                            f"{API_URL}/search/status/{job_id}", timeout=10
                        )
                        status = status_resp.json()
                    except Exception as e:
                        error_msg = f"Polling failed: {e}"
                        break

                    current = status.get("current", 0)
                    total = max(status.get("total", 1), 1)
                    msg = status.get("message", "Processing...")
                    fraction = min(current / total, 1.0)
                    progress_bar.progress(fraction)

                    elapsed = time.time() - t_start
                    if fraction > 0:
                        eta = elapsed / fraction * (1 - fraction)
                        time_str = f"Elapsed {elapsed:.0f}s  ·  ETA {eta:.0f}s"
                    else:
                        time_str = f"Elapsed {elapsed:.0f}s  ·  ETA --"

                    status_box.info(f"⏳ [{current}/{total}] {msg}    {time_str}")

                    if status.get("status") == "done":
                        final_data = status.get("result")
                        break
                    if status.get("status") == "error":
                        error_msg = status.get("error", "Unknown error")
                        break

                progress_bar.empty()
                status_box.empty()

                # Cleanup the job entry on the server (best-effort).
                try:
                    requests.delete(f"{API_URL}/search/job/{job_id}", timeout=5)
                except Exception:
                    pass

                if error_msg:
                    st.error(f"❌ Search failed: {error_msg}")
                elif final_data is not None:
                    st.session_state.search_result = final_data
                    st.success(
                        f"✅ Search complete! Optimal cutoff: "
                        f"{final_data['optimal_cutoff']:.4f}"
                    )

        except requests.exceptions.Timeout:
            st.error("❌ Request timeout while starting the search job.")
        except Exception as e:
            st.error(f"❌ Request failed: {str(e)[:200]}")

# ===== Mode 3: Custom Model =====
else:
    st.sidebar.markdown("---")
    st.sidebar.info(
        "📤 Upload a `.py` file containing a class that inherits "
        "`BaseStockPredictionModel`.\n\n"
        "**Required methods:**\n"
        "- `fit(X, y)` — train on lag features\n"
        "- `predict(X_last, steps)` → `np.ndarray` shape `(steps,)`\n\n"
        "See the specification guide in the main panel."
    )
    uploaded_file = st.sidebar.file_uploader("Choose a Python file (.py)", type=["py"])

    if uploaded_file is not None:
        st.sidebar.success(f"✅ {uploaded_file.name}")
        forecast_days_mode3 = st.sidebar.slider("📅 Forecast Days", 1, 30, 5, key="mode3_days")

        run_search_custom = st.sidebar.button("🔍 Search Optimal Cutoff", key="mode3_search")

        st.sidebar.markdown("---")
        cutoff_mode3 = st.sidebar.slider("🎚️ Manual Cutoff (quick test)", 0.0, 0.5, 0.3, 0.01, key="mode3_cutoff")
        run_custom = st.sidebar.button("🚀 Run with Manual Cutoff", key="mode3_run")

        # ── Search Optimal Cutoff ──
        if run_search_custom:
            st.session_state.custom_search_result = None
            st.session_state.custom_result = None
            try:
                start_resp = requests.post(
                    f"{API_URL}/search/custom/start/{ticker}",
                    params={"forecast_days": forecast_days_mode3, "start_date": start_date},
                    files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/x-python")},
                    timeout=30,
                )
                start_data = start_resp.json()
                if "error" in start_data:
                    st.error(f"❌ Failed to start search: {start_data['error']}")
                else:
                    job_id = start_data["job_id"]
                    progress_bar = st.progress(0.0)
                    status_box = st.empty()
                    final_data = None
                    error_msg = None
                    t_start = time.time()

                    while True:
                        time.sleep(0.5)
                        try:
                            status_resp = requests.get(f"{API_URL}/search/status/{job_id}", timeout=10)
                            status = status_resp.json()
                        except Exception as e:
                            error_msg = f"Polling failed: {e}"
                            break

                        current = status.get("current", 0)
                        total = max(status.get("total", 1), 1)
                        fraction = min(current / total, 1.0)
                        progress_bar.progress(fraction)
                        elapsed = time.time() - t_start
                        eta = elapsed / fraction * (1 - fraction) if fraction > 0 else 0
                        status_box.info(
                            f"⏳ [{current}/{total}] {status.get('message', '...')}    "
                            f"Elapsed {elapsed:.0f}s  ·  ETA {eta:.0f}s"
                        )

                        if status.get("status") == "done":
                            final_data = status.get("result")
                            break
                        if status.get("status") == "error":
                            error_msg = status.get("error", "Unknown error")
                            break

                    progress_bar.empty()
                    status_box.empty()
                    try:
                        requests.delete(f"{API_URL}/search/job/{job_id}", timeout=5)
                    except Exception:
                        pass

                    if error_msg:
                        st.error(f"❌ Search failed: {error_msg}")
                    elif final_data is not None:
                        st.session_state.custom_search_result = final_data
                        st.success(
                            f"✅ Search complete! Optimal cutoff: "
                            f"{final_data['optimal_cutoff']:.4f}  ·  Model: {final_data['model_used']}"
                        )
            except requests.exceptions.Timeout:
                st.error("❌ Request timeout while starting the search job.")
            except Exception as e:
                st.error(f"❌ Request failed: {str(e)[:200]}")

        # ── Manual Cutoff Prediction ──
        if run_custom:
            st.session_state.custom_result = None
            with st.spinner(f"Running {uploaded_file.name}..."):
                try:
                    res = requests.post(
                        f"{API_URL}/predict/custom/{ticker}",
                        params={
                            "forecast_days": forecast_days_mode3,
                            "cutoff": cutoff_mode3,
                            "start_date": start_date,
                        },
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), "text/x-python")},
                        timeout=120,
                    )
                    data = res.json()
                    if "error" in data:
                        st.error(f"❌ {data['error']}")
                    else:
                        st.session_state.custom_result = data
                        st.success(f"✅ '{data['model_name']}' prediction complete!")
                except Exception as e:
                    st.error(f"Request failed: {e}")
    else:
        st.sidebar.warning("No file uploaded yet")

st.markdown("---")

# =========================
# Mode 3 Spec Guide + Results
# =========================
if mode == "Mode 3: Custom Model":
    with st.expander("📖 Custom Model Specification Guide", expanded=st.session_state.custom_result is None):
        st.markdown("""
### How to Create a Custom Model

Your `.py` file must contain **exactly one class** that inherits `BaseStockPredictionModel`
and implements two methods: `fit()` and `predict()`.

---

#### Data Flow

```
stock data → log return → Fourier low-pass (cutoff f) → denoised series
                                                              ↓
                                         create_lag_features(denoised, lag=5)
                                                              ↓
                                              X: (n_samples, 5),  y: (n_samples,)
                                                              ↓
                                                     model.fit(X, y)
                                                              ↓
                                         model.predict(last_5_values, forecast_days)
                                                              ↓
                                                  predicted log returns
```

---

#### Required Class Structure

```python
from app.custom_model import BaseStockPredictionModel
import numpy as np

class YourModel(BaseStockPredictionModel):
    def __init__(self):
        super().__init__("your_model_name")   # name shown in plots

    def fit(self, X: np.ndarray, y: np.ndarray):
        \"\"\"
        X : shape (n_samples, 5)  — 5-lag sliding window of denoised log returns
        y : shape (n_samples,)    — next denoised log return (regression target)
        \"\"\"
        # ... your training logic ...
        return self

    def predict(self, X_last: np.ndarray, steps: int) -> np.ndarray:
        \"\"\"
        X_last : shape (5,)   — last 5 denoised values (input window)
        steps  : int          — number of forecast steps
        returns: shape (steps,) — predicted log returns
        \"\"\"
        # ... your prediction logic ...
        return np.array([...])   # must be shape (steps,)
```

---

#### Rules & Tips

| Rule | Detail |
|------|--------|
| Exactly **one** subclass per file | The backend picks the first `BaseStockPredictionModel` subclass it finds |
| `lag` is fixed at **5** | `X` always has 5 columns; `X_last` always has 5 elements |
| Return type | `predict()` must return a 1-D `np.ndarray` of length `steps` |
| Dependencies | Only `numpy`, `scipy`, standard library, and already-installed packages are available |
| Import path | `from app.custom_model import BaseStockPredictionModel` works when the backend runs from the project root |
""")

    if st.session_state.custom_search_result:
        res = st.session_state.custom_search_result
        st.subheader("🔍 Custom Model Cutoff Search Results")
        st.info(
            f"🎯 **Optimal frequency cutoff: {res.get('optimal_cutoff'):.4f}**  ·  "
            f"Model: **{res.get('model_used', '')}**"
        )
        if "search_plot" in res:
            st.image(b64_to_image(res["search_plot"]))
        st.subheader("📊 Forecast vs Actual")
        if res.get("forecast_plot_log"):
            st.image(b64_to_image(res["forecast_plot_log"]))
        if res.get("forecast_plot_price"):
            st.image(b64_to_image(res["forecast_plot_price"]))
        if res.get("forecast_table"):
            st.subheader("📋 Forecast Table")
            st.dataframe(pd.DataFrame(res["forecast_table"]), use_container_width=True)
        if st.checkbox("📊 Show detailed search results", key="custom_detail"):
            sr = res.get("search_results", {})
            with st.expander("Detailed Search Data"):
                st.write("Cutoff values:", sr.get("cutoff_values", []))
                st.write("Denoised MSE (avg):", sr.get("denoised_errors_avg", []))
                st.write("Original MSE (avg):", sr.get("original_mse_avg", []))

    if st.session_state.custom_result:
        res = st.session_state.custom_result
        st.success(f"✅ Custom model: **{res['model_name']}**")
        st.subheader("📉 Log Return Forecast")
        st.image(b64_to_image(res["plot_log"]))
        st.subheader("💰 Price Forecast")
        st.image(b64_to_image(res["plot_price"]))
        if res.get("table"):
            st.subheader("📋 Forecast Table")
            st.dataframe(pd.DataFrame(res["table"]), use_container_width=True)

# =========================
# Analysis Section
# =========================
if st.session_state.analysis:
    st.success("✅ Analysis completed!")
    st.subheader("📈 Price Analysis")
    st.image(b64_to_image(st.session_state.analysis["price_plot"]))
    st.subheader("📉 Log Return Analysis")
    st.image(b64_to_image(st.session_state.analysis["log_plot"]))

# =========================
# Fourier Section
# =========================
if st.session_state.fourier:
    st.success("✅ Fourier transform completed!")
    fourier_data = st.session_state.fourier
    st.subheader("📉 Denoised Log Return")
    if "denoise_plot" in fourier_data:
        st.image(b64_to_image(fourier_data["denoise_plot"]))
    else:
        st.warning("⚠️ Denoised plot not available")

# =========================
# Search Result Section (Mode 2)
# =========================
if st.session_state.search_result:
    res = st.session_state.search_result

    if "error" in res:
        st.error(res["error"])
    else:
        st.subheader("🔍 Frequency Cutoff Search Results")
        st.markdown(
            "Two curves over candidate cutoffs $f$:\n"
            "- **Denoised MSE** — model predictions vs denoised test values\n"
            "- **Original MSE** $= (r_t - \\hat{r}^{(f)}_t)^2$ "
            "(batch prediction on raw test values; star marks the minimum used for selection)"
        )
        if "search_plot" in res:
            st.image(b64_to_image(res["search_plot"]))

        st.info(f"🎯 **Optimal frequency cutoff: {res.get('optimal_cutoff'):.4f}**  ·  "
                f"Model: **{res.get('model_used', '').upper()}**")

        # Forecast plots
        st.subheader("📊 Forecast vs Actual")
        if res.get("forecast_plot_log"):
            st.image(b64_to_image(res["forecast_plot_log"]))
        if res.get("forecast_plot_price"):
            st.image(b64_to_image(res["forecast_plot_price"]))

        # Forecast table
        forecast_rows = res.get("forecast_table", [])
        if forecast_rows:
            st.subheader("📋 Forecast Table")
            st.dataframe(pd.DataFrame(forecast_rows), use_container_width=True)

        if st.checkbox("📊 Show detailed search results"):
            search_results = res.get("search_results", {})
            with st.expander("Detailed Search Data"):
                st.write("Cutoff values:", search_results.get("cutoff_values", []))
                st.write("Denoised MSE (avg):", search_results.get("denoised_errors_avg", []))
                st.write("Original MSE (avg):", search_results.get("original_mse_avg", []))

# =========================
# Prediction Section (Mode 1)
# =========================
if st.session_state.prediction:
    res = st.session_state.prediction

    if "error" in res:
        st.error(res["error"])
    elif "plot_price" in res or "plot_log" in res:
        st.success("✅ Prediction completed!")

        if "arima_order" in res and res["arima_order"] is not None:
            st.info(f"ℹ️ ARIMA order (p,d,q): {res['arima_order']}")

        st.subheader("📊 Forecast Comparison")
        if "plot_price" in res:
            st.image(b64_to_image(res["plot_price"]))
        if "plot_log" in res:
            st.image(b64_to_image(res["plot_log"]))

        df_price = pd.DataFrame(res.get("table_price", []))
        df_log = pd.DataFrame(res.get("table_log", []))

        if not df_price.empty:
            st.subheader("📋 Price Table")
            st.dataframe(df_price, use_container_width=True)

        if not df_log.empty:
            st.subheader("📋 Log Return Table")
            st.dataframe(df_log, use_container_width=True)

        # ===== Model Evaluation (Mode 1 only — needs all 5 model columns) =====
        st.subheader("📌 Model Evaluation")

        def compute_metrics(actual, pred):
            actual = np.array(actual, dtype=float)
            pred = np.array(pred, dtype=float)
            mask = ~np.isnan(pred)
            actual, pred = actual[mask], pred[mask]

            if len(actual) < 2:
                return None

            mae = np.mean(np.abs(actual - pred))
            rmse = np.sqrt(np.mean((actual - pred) ** 2))
            mape = np.mean(np.abs((actual - pred) / (actual + 1e-8))) * 100

            ss_res = np.sum((actual - pred) ** 2)
            ss_tot = np.sum((actual - np.mean(actual)) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)

            direction_acc = np.mean(np.sign(np.diff(actual)) == np.sign(np.diff(pred)))
            return mae, rmse, mape, r2, direction_acc

        models = ["arima", "xgboost", "lstm", "seq2seq", "attention"]

        price_metrics = {}
        for model in models:
            col = f"{model}_price"
            if not df_price.empty and col in df_price.columns:
                m = compute_metrics(df_price["actual_price"], df_price[col])
                if m:
                    price_metrics[model.upper()] = dict(
                        zip(["MAE", "RMSE", "MAPE", "R2", "Direction Acc"], m)
                    )

        if price_metrics:
            st.markdown("### 💰 Price Metrics")
            df_pm = pd.DataFrame(price_metrics).T
            st.dataframe(df_pm, use_container_width=True)
            st.success(f"🏆 Best model (price RMSE): **{df_pm['RMSE'].idxmin()}**")

        log_metrics = {}
        for model in models:
            col = f"{model}_log_return"
            if not df_log.empty and col in df_log.columns:
                m = compute_metrics(df_log["actual_log_return"], df_log[col])
                if m:
                    log_metrics[model.upper()] = dict(
                        zip(["MAE", "RMSE", "MAPE", "R2", "Direction Acc"], m)
                    )

        if log_metrics:
            st.markdown("### 📉 Log Return Metrics")
            df_lm = pd.DataFrame(log_metrics).T
            st.dataframe(df_lm, use_container_width=True)
            st.success(f"🏆 Best model (log return RMSE): **{df_lm['RMSE'].idxmin()}**")
