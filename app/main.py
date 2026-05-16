import inspect
import importlib.util
import tempfile
import os
import threading
import uuid

from fastapi import FastAPI, File, UploadFile
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from app.data import get_stock_data
from app.preprocess import compute_features, fourier_denoise  # fourier_denoise used in /fourier endpoint
from app.visualize import plot_price_logreturn, _fig_to_base64, plot_cutoff_search_results
from app.search_cutoff import (
    search_optimal_cutoff as search_cutoff_cv,
    _apply_cutoff,
    _train_model,
    _predict_one_step,
)
from app.models.arima import train_arima, predict_arima
from app.models.xgboost import train_xgb, predict_xgb, create_lag_features
from app.models.lstm import train_lstm, predict_lstm
from app.models.seq2seq import train_seq2seq, predict_seq2seq
from app.models.attention import train_attention, predict_attention
from app.custom_model import BaseStockPredictionModel

app = FastAPI()

# In-memory job store for async search progress.
# Single-process / single-user assumption; no lock needed for this dev workflow.
_jobs: dict = {}


@app.get("/")
def root():
    return {"message": "Stock Prediction API"}


# =========================
# Analyze
# =========================
@app.get("/analyze/{ticker}")
def analyze_stock(ticker: str, start_date: str = "2015-01-01"):
    try:
        df = get_stock_data(ticker, start_date=start_date)
        df = compute_features(df, start_date=start_date)
        price_b64, log_b64 = plot_price_logreturn(df, ticker)
        return {"price_plot": price_b64, "log_plot": log_b64}
    except Exception as e:
        print("ANALYZE ERROR:", e)
        return {"error": str(e)}


# =========================
# Fourier Transform
# =========================
@app.get("/fourier/{ticker}")
def fourier_transform(ticker: str, cutoff: float = 0.3, start_date: str = "2015-01-01"):
    try:
        df = get_stock_data(ticker, start_date=start_date)
        df = compute_features(df, start_date=start_date)
        series = df["log_return"].values
        denoised, _, _ = fourier_denoise(series, cutoff=cutoff)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(df.index, series, label="Original")
        ax.plot(df.index, denoised, label=f"Denoised (cutoff={cutoff})", linewidth=2)
        ax.legend()
        ax.set_title(f"{ticker} Denoised Log Return")

        return {"denoise_plot": _fig_to_base64(fig)}
    except Exception as e:
        print("FOURIER ERROR:", e)
        return {"error": str(e)}


# =========================
# Forecast plot builder (shared by sync + async search endpoints)
# =========================
def _build_forecast_artifacts(ticker: str, model_name: str, forecast_days: int, optimal_cutoff: float, start_date: str = "2015-01-01") -> dict:
    """
    Rolling one-step-ahead backtest over the last `forecast_days` points.

    Training: denoise only series_raw[:-forecast_days] (no look-ahead).
    Prediction: at each test step t, re-FFT(r[0:t]) → denoised window → predict r[t].
    For ARIMA the Kalman-filter state is updated with each new denoised observation.
    """
    df = get_stock_data(ticker, start_date=start_date)
    df = compute_features(df, start_date=start_date)
    series_raw = df["log_return"].values
    price = df["price"].values
    dates = df.index

    N = len(series_raw)
    train_end = N - forecast_days
    lag = 5

    # Denoise training portion only (consistent with CV)
    denoised_train = _apply_cutoff(
        np.fft.fft(series_raw[:train_end]),
        np.fft.fftfreq(train_end),
        optimal_cutoff,
    )
    # Denoise full series for display only
    denoised_full = _apply_cutoff(
        np.fft.fft(series_raw),
        np.fft.fftfreq(N),
        optimal_cutoff,
    )

    model, _ = _train_model(model_name, denoised_train)

    # Rolling one-step-ahead prediction (actual observations used as inputs)
    predictions: list = []
    if model is None:
        predictions = [float("nan")] * forecast_days
    elif model_name == "arima":
        arima_state = model
        for t in range(train_end, N):
            try:
                pred = float(arima_state.forecast(1)[0])
            except Exception:
                pred = float("nan")
            predictions.append(pred)
            if t < N - 1:
                r_tilde = _apply_cutoff(
                    np.fft.fft(series_raw[:t + 1]),
                    np.fft.fftfreq(t + 1),
                    optimal_cutoff,
                )
                try:
                    arima_state = arima_state.append([float(r_tilde[-1])], refit=False)
                except Exception:
                    pass
    else:
        for t in range(train_end, N):
            denoised_so_far = _apply_cutoff(
                np.fft.fft(series_raw[:t]),
                np.fft.fftfreq(t),
                optimal_cutoff,
            )
            predictions.append(_predict_one_step(model_name, model, denoised_so_far[-lag:]))

    test_raw = series_raw[train_end:]
    test_dates = dates[train_end:]
    actual_price = price[train_end:]

    all_finite = all(np.isfinite(p) for p in predictions)
    if all_finite and len(predictions) == forecast_days:
        preds_list = [float(p) for p in predictions]
        anchor_price = float(price[train_end - 1]) if train_end > 0 else float(price[0])
        predicted_price = (anchor_price * np.exp(np.cumsum(preds_list))).tolist()
    else:
        preds_list = [None] * forecast_days
        predicted_price = [None] * forecast_days

    start_idx = max(0, N - 60)

    # Log return forecast plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates[start_idx:], series_raw[start_idx:], label="Actual log return", color="black", alpha=0.5)
    ax.plot(dates[start_idx:], denoised_full[start_idx:],
            label=f"Denoised (cutoff={optimal_cutoff:.3f})", color="gray", linewidth=2)
    if preds_list[0] is not None:
        ax.plot(test_dates, preds_list, label=f"{model_name.upper()} forecast",
                color="red", linewidth=2.5, marker="o", markersize=7)
    ax.legend(loc="best", fontsize=10)
    ax.set_xlabel("Date")
    ax.set_ylabel("Log Return")
    ax.set_title(f"{ticker} Log Return Forecast ({forecast_days} days, cutoff={optimal_cutoff:.3f})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    log_b64 = _fig_to_base64(fig)

    # Price forecast plot
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates[start_idx:], price[start_idx:], label="Actual price", color="black")
    if predicted_price[0] is not None:
        ax.plot(test_dates, predicted_price, label=f"{model_name.upper()} forecast",
                color="red", linewidth=2.5, marker="o", markersize=7)
    ax.legend(loc="best", fontsize=10)
    ax.set_xlabel("Date")
    ax.set_ylabel("Price")
    ax.set_title(f"{ticker} Price Forecast ({forecast_days} days)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    price_b64 = _fig_to_base64(fig)

    # Per-day table
    rows = []
    for i in range(forecast_days):
        date_val = test_dates[i]
        date_str = str(date_val.date()) if hasattr(date_val, "date") else str(date_val)
        rows.append({
            "date": date_str,
            "actual_log_return": float(test_raw[i]),
            "denoised_log_return": float(denoised_full[train_end + i]),
            f"{model_name}_log_return": preds_list[i],
            "actual_price": float(actual_price[i]),
            f"{model_name}_price": predicted_price[i],
        })

    return {
        "forecast_plot_log": log_b64,
        "forecast_plot_price": price_b64,
        "forecast_table": rows,
        "predictions": preds_list,
    }


def _build_search_response(ticker: str, forecast_days: int, model_name: str,
                           search_result: dict, start_date: str = "2015-01-01") -> dict:
    """Assemble the full search response (search plot + forecast artifacts)."""
    optimal_cutoff = search_result["optimal_cutoff"]
    results = search_result["results"]

    search_plot_b64 = plot_cutoff_search_results(
        cutoff_values=results["cutoff_values"],
        denoised_errors_avg=results["denoised_errors_avg"],
        denoised_errors_folds=results["denoised_errors_folds"],
        original_mse_avg=results["original_mse_avg"],
        original_mse_folds=results["original_mse_folds"],
        optimal_cutoff=optimal_cutoff,
        ticker=ticker,
        show_folds=False,
    )

    forecast = _build_forecast_artifacts(ticker, model_name, forecast_days, optimal_cutoff, start_date)

    return {
        "search_plot": search_plot_b64,
        "optimal_cutoff": float(optimal_cutoff),
        "model_used": model_name,
        "final_predictions": {model_name: forecast["predictions"]},
        "forecast_plot_log": forecast["forecast_plot_log"],
        "forecast_plot_price": forecast["forecast_plot_price"],
        "forecast_table": forecast["forecast_table"],
        "search_results": results,
    }


# =========================
# Search Optimal Cutoff (sync — blocks until done)
# =========================
@app.get("/search_optimal_cutoff/{ticker}")
def search_optimal_cutoff_endpoint(ticker: str, forecast_days: int = 5, model_name: str = "arima", start_date: str = "2015-01-01"):
    try:
        search_result = search_cutoff_cv(ticker, forecast_days=forecast_days, model_name=model_name, start_date=start_date)
        return _build_search_response(ticker, forecast_days, model_name, search_result, start_date)
    except Exception as e:
        print("SEARCH ERROR:", e)
        return {"error": str(e)}


# =========================
# Search Optimal Cutoff (async — frontend polls progress)
# =========================
@app.post("/search/start/{ticker}")
def search_start(ticker: str, forecast_days: int = 5, model_name: str = "arima", start_date: str = "2015-01-01"):
    """Kick off a background search job and return a job_id for polling."""
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": "running",
        "current": 0,
        "total": 10,
        "message": "Starting search...",
    }

    def progress_cb(current: int, total: int, message: str):
        job = _jobs.get(job_id)
        if job is not None:
            job["current"] = current
            job["total"] = total
            job["message"] = message

    def run():
        try:
            search_result = search_cutoff_cv(
                ticker,
                forecast_days=forecast_days,
                model_name=model_name,
                progress_callback=progress_cb,
                start_date=start_date,
            )
            _jobs[job_id]["message"] = "Generating forecast plots..."
            response = _build_search_response(ticker, forecast_days, model_name, search_result, start_date)
            _jobs[job_id].update({
                "status": "done",
                "current": _jobs[job_id]["total"],
                "message": "Complete",
                "result": response,
            })
        except Exception as e:
            print("SEARCH JOB ERROR:", e)
            _jobs[job_id].update({"status": "error", "error": str(e)})

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.get("/search/status/{job_id}")
def search_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        return {"status": "error", "error": "Job not found"}
    return job


@app.delete("/search/job/{job_id}")
def search_job_cleanup(job_id: str):
    _jobs.pop(job_id, None)
    return {"ok": True}


# =========================
# Predict (Mode 1 — all 5 models with manual cutoff)
# =========================
@app.get("/predict/{ticker}")
def predict_stock(ticker: str, forecast_days: int = 5, cutoff: float = 0.3, start_date: str = "2015-01-01"):
    def safe_flatten(x, length):
        try:
            arr = np.array(x).reshape(-1)
            return arr.tolist() if len(arr) == length else [None] * length
        except Exception:
            return [None] * length

    try:
        df = get_stock_data(ticker, start_date=start_date)
        df = compute_features(df, start_date=start_date)

        series_raw = df["log_return"].values
        denoised, _, _ = fourier_denoise(series_raw, cutoff=cutoff)
        series = denoised

        price = df["price"].values
        dates = df.index

        if forecast_days >= len(series):
            return {"error": "forecast_days too large"}

        train = series[:-forecast_days]
        test  = series[-forecast_days:]
        test_dates = dates[-forecast_days:]

        lag = 5
        results: dict = {}
        price_preds: dict = {}
        arima_order = None

        # --- ARIMA ---
        try:
            model = train_arima(train)
            preds, order = predict_arima(model, forecast_days)
            results[f"arima{order}"] = safe_flatten(preds, forecast_days)
            arima_order = order
        except Exception as e:
            print("ARIMA error:", e)
            results["arima"] = [None] * forecast_days

        # --- XGBoost ---
        try:
            model = train_xgb(train, lag=lag)
            results["xgboost"] = safe_flatten(predict_xgb(model, train[-lag:], forecast_days), forecast_days)
        except Exception as e:
            print("XGB error:", e)
            results["xgboost"] = [None] * forecast_days

        # --- LSTM ---
        try:
            model = train_lstm(train, lag=lag)
            results["lstm"] = safe_flatten(predict_lstm(model, train[-lag:], forecast_days), forecast_days)
        except Exception as e:
            print("LSTM error:", e)
            results["lstm"] = [None] * forecast_days

        # --- Seq2Seq ---
        try:
            if len(train) > lag + forecast_days:
                model = train_seq2seq(train, lag, forecast_days)
                results["seq2seq"] = safe_flatten(predict_seq2seq(model, train[-lag:], forecast_days), forecast_days)
            else:
                results["seq2seq"] = [None] * forecast_days
        except Exception as e:
            print("Seq2Seq error:", e)
            results["seq2seq"] = [None] * forecast_days

        # --- Attention ---
        try:
            model = train_attention(train, lag)
            results["attention"] = safe_flatten(predict_attention(model, train[-lag:], forecast_days), forecast_days)
        except Exception as e:
            print("Attention error:", e)
            results["attention"] = [None] * forecast_days

        last_price = price[-forecast_days]
        for k, v in results.items():
            try:
                price_preds[k] = [None] * forecast_days if None in v else (last_price * np.exp(np.cumsum(v))).tolist()
            except Exception:
                price_preds[k] = [None] * forecast_days

        actual_price = price[-forecast_days:]
        start_idx = max(0, len(dates) - 60)

        color_map = {
            "actual": "black",
            "denoised": "gray",
            f"arima{arima_order}": "blue",
            "xgboost": "green",
            "lstm": "red",
            "seq2seq": "purple",
            "attention": "orange",
        }

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates[start_idx:], price[start_idx:], label="Actual Price", color=color_map["actual"])
        for k, v in price_preds.items():
            if None not in v:
                ax.plot(test_dates, v, label=k.upper(), color=color_map.get(k, "black"))
        ax.legend()
        ax.set_title(f"{ticker} Price Forecast ({forecast_days} days)")
        price_b64 = _fig_to_base64(fig)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates[start_idx:], series_raw[start_idx:], label="Actual Log Return", color=color_map["actual"])
        ax.plot(dates[start_idx:], denoised[start_idx:], label=f"Denoised (cutoff={cutoff})", color=color_map["denoised"])
        for k, v in results.items():
            if None not in v:
                ax.plot(test_dates, v, label=k.upper(), color=color_map.get(k, "black"))
        ax.legend()
        ax.set_title(f"{ticker} Log Return Forecast ({forecast_days} days)")
        log_b64 = _fig_to_base64(fig)

        rows_price, rows_log = [], []
        for i in range(forecast_days):
            row_price = {
                "date": test_dates[i],
                "actual_price": float(actual_price[i]) if i < len(actual_price) else None,
            }
            row_log = {
                "date": test_dates[i],
                "actual_log_return": float(series_raw[-forecast_days:][i]),
                "denoised_log_return": float(test[i]),
            }
            for k in results:
                row_log[f"{k}_log_return"] = float(results[k][i]) if results[k][i] is not None else None
                row_price[f"{k}_price"] = float(price_preds[k][i]) if price_preds[k][i] is not None else None
            rows_price.append(row_price)
            rows_log.append(row_log)

        return {
            "plot_price": price_b64,
            "plot_log": log_b64,
            "table_price": pd.DataFrame(rows_price).to_dict(orient="records"),
            "table_log": pd.DataFrame(rows_log).to_dict(orient="records"),
            "arima_order": arima_order,
        }

    except Exception as e:
        print("GLOBAL ERROR:", e)
        return {"error": str(e)}


# =========================
# Custom Model (Mode 3)
# =========================
def _build_custom_forecast_artifacts(
    ticker: str, model_class, forecast_days: int, optimal_cutoff: float, start_date: str = "2015-01-01"
) -> dict:
    """Build forecast plots + table for a custom model at the given optimal cutoff."""
    df = get_stock_data(ticker, start_date=start_date)
    df = compute_features(df, start_date=start_date)
    series_raw = df["log_return"].values
    price_vals = df["price"].values
    dates = df.index

    if forecast_days >= len(series_raw):
        return {"error": "forecast_days too large"}

    denoised, _, _ = fourier_denoise(series_raw, cutoff=optimal_cutoff)
    lag = 5
    train = denoised[:-forecast_days]

    X_train, y_train = create_lag_features(train, lag)
    model_instance = model_class()
    model_instance.fit(X_train, y_train)

    preds = np.array(model_instance.predict(train[-lag:], forecast_days), dtype=float).flatten().tolist()
    test_raw = series_raw[-forecast_days:]
    test_dates = dates[-forecast_days:]
    actual_price = price_vals[-forecast_days:]

    anchor = float(price_vals[-forecast_days - 1])
    pred_price = (anchor * np.exp(np.cumsum(preds))).tolist()

    N = len(series_raw)
    start_idx = max(0, N - 60)
    model_name = model_instance.get_name()

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates[start_idx:], series_raw[start_idx:], label="Actual log return", color="black", alpha=0.5)
    ax.plot(dates[start_idx:], denoised[start_idx:],
            label=f"Denoised (cutoff={optimal_cutoff:.3f})", color="gray", linewidth=2)
    ax.plot(test_dates, preds, label=f"{model_name} forecast",
            color="red", linewidth=2.5, marker="o", markersize=7)
    ax.legend()
    ax.set_title(f"{ticker} — {model_name} Log Return Forecast ({forecast_days} days, cutoff={optimal_cutoff:.3f})")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    log_b64 = _fig_to_base64(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(dates[start_idx:], price_vals[start_idx:], label="Actual price", color="black")
    ax.plot(test_dates, pred_price, label=f"{model_name} forecast",
            color="red", linewidth=2.5, marker="o", markersize=7)
    ax.legend()
    ax.set_title(f"{ticker} — {model_name} Price Forecast ({forecast_days} days)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    price_b64 = _fig_to_base64(fig)

    rows = []
    for i in range(forecast_days):
        date_str = str(test_dates[i].date()) if hasattr(test_dates[i], "date") else str(test_dates[i])
        rows.append({
            "date": date_str,
            "actual_log_return": float(test_raw[i]),
            "custom_log_return": preds[i],
            "actual_price": float(actual_price[i]),
            "custom_price": pred_price[i],
        })

    return {
        "model_name": model_name,
        "forecast_plot_log": log_b64,
        "forecast_plot_price": price_b64,
        "forecast_table": rows,
        "predictions": preds,
    }


def _build_custom_search_response(
    ticker: str, model_class, forecast_days: int, search_result: dict, start_date: str = "2015-01-01"
) -> dict:
    """Assemble the full custom-model search response (search plot + forecast)."""
    optimal_cutoff = search_result["optimal_cutoff"]
    results = search_result["results"]

    search_plot_b64 = plot_cutoff_search_results(
        cutoff_values=results["cutoff_values"],
        denoised_errors_avg=results["denoised_errors_avg"],
        denoised_errors_folds=results["denoised_errors_folds"],
        original_mse_avg=results["original_mse_avg"],
        original_mse_folds=results["original_mse_folds"],
        optimal_cutoff=optimal_cutoff,
        ticker=ticker,
        show_folds=False,
    )

    forecast = _build_custom_forecast_artifacts(ticker, model_class, forecast_days, optimal_cutoff, start_date)

    return {
        "search_plot": search_plot_b64,
        "optimal_cutoff": float(optimal_cutoff),
        "model_used": search_result["model_used"],
        "forecast_plot_log": forecast.get("forecast_plot_log"),
        "forecast_plot_price": forecast.get("forecast_plot_price"),
        "forecast_table": forecast.get("forecast_table", []),
        "search_results": results,
    }


def _load_custom_model_class(code_bytes: bytes) -> type:
    """
    Dynamically load a BaseStockPredictionModel subclass from uploaded Python source.
    Writes to a temp file, imports the module, and returns the first matching subclass.
    NOTE: executes arbitrary code — local/dev use only.
    """
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".py", delete=False) as f:
        f.write(code_bytes)
        tmp_path = f.name

    try:
        spec = importlib.util.spec_from_file_location("user_custom_model", tmp_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if issubclass(obj, BaseStockPredictionModel) and obj is not BaseStockPredictionModel:
                return obj

        raise ValueError("No BaseStockPredictionModel subclass found in the uploaded file.")
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass


@app.post("/search/custom/start/{ticker}")
async def custom_search_start(
    ticker: str,
    forecast_days: int = 5,
    start_date: str = "2015-01-01",
    file: UploadFile = File(...),
):
    """Mode 3: kick off a background cutoff search job using the uploaded custom model."""
    code_bytes = await file.read()

    try:
        model_class = _load_custom_model_class(code_bytes)
    except Exception as e:
        return {"error": f"Failed to load model class: {e}"}

    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": "running",
        "current": 0,
        "total": 10,
        "message": "Starting custom model search...",
    }

    def progress_cb(current: int, total: int, message: str):
        job = _jobs.get(job_id)
        if job is not None:
            job["current"] = current
            job["total"] = total
            job["message"] = message

    def run():
        try:
            search_result = search_cutoff_cv(
                ticker,
                forecast_days=forecast_days,
                progress_callback=progress_cb,
                start_date=start_date,
                custom_model_class=model_class,
            )
            _jobs[job_id]["message"] = "Generating forecast plots..."
            response = _build_custom_search_response(ticker, model_class, forecast_days, search_result, start_date)
            _jobs[job_id].update({
                "status": "done",
                "current": _jobs[job_id]["total"],
                "message": "Complete",
                "result": response,
            })
        except Exception as e:
            print("CUSTOM SEARCH JOB ERROR:", e)
            _jobs[job_id].update({"status": "error", "error": str(e)})

    threading.Thread(target=run, daemon=True).start()
    return {"job_id": job_id}


@app.post("/predict/custom/{ticker}")
async def predict_custom(
    ticker: str,
    forecast_days: int = 5,
    cutoff: float = 0.3,
    start_date: str = "2015-01-01",
    file: UploadFile = File(...),
):
    """Mode 3：使用者上傳自訂模型進行手動 cutoff 預測。"""
    try:
        code_bytes = await file.read()
        ModelClass = _load_custom_model_class(code_bytes)
        artifacts = _build_custom_forecast_artifacts(ticker, ModelClass, forecast_days, cutoff, start_date)
        if "error" in artifacts:
            return artifacts
        return {
            "model_name": artifacts["model_name"],
            "plot_log":   artifacts["forecast_plot_log"],
            "plot_price": artifacts["forecast_plot_price"],
            "table":      artifacts["forecast_table"],
        }
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
