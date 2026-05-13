from fastapi import FastAPI
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from app.data import get_stock_data
from app.preprocess import compute_features, fourier_denoise
from app.visualize import plot_price_logreturn, _fig_to_base64, plot_cutoff_search_results
from app.search_cutoff import search_optimal_cutoff as search_cutoff_cv
from app.models.arima import train_arima, predict_arima
from app.models.xgboost import train_xgb, predict_xgb
from app.models.lstm import train_lstm, predict_lstm
from app.models.seq2seq import train_seq2seq, predict_seq2seq
from app.models.attention import train_attention, predict_attention

app = FastAPI()


@app.get("/")
def root():
    return {"message": "Stock Prediction API"}


# =========================
# Analyze
# =========================
@app.get("/analyze/{ticker}")
def analyze_stock(ticker: str):
    try:
        df = get_stock_data(ticker)
        df = compute_features(df)
        price_b64, log_b64 = plot_price_logreturn(df, ticker)
        return {"price_plot": price_b64, "log_plot": log_b64}
    except Exception as e:
        return {"error": str(e)}


# =========================
# Fourier Transform
# =========================
@app.get("/fourier/{ticker}")
def fourier_transform(ticker: str, cutoff: float = 0.3):
    try:
        df = get_stock_data(ticker)
        df = compute_features(df)
        series = df["log_return"].values
        denoised, _, _ = fourier_denoise(series, cutoff=cutoff)

        # Use OOP-style matplotlib to avoid global state conflicts under concurrent requests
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
# Search Optimal Cutoff
# =========================
@app.get("/search_optimal_cutoff/{ticker}")
def search_optimal_cutoff_endpoint(ticker: str, forecast_days: int = 5):
    try:
        search_result = search_cutoff_cv(ticker, forecast_days=forecast_days)
        optimal_cutoff = search_result["optimal_cutoff"]
        results = search_result["results"]

        # Generate search plot
        search_plot_b64 = plot_cutoff_search_results(
            cutoff_values=results["cutoff_values"],
            denoised_mse_avg=results["denoised_mse_avg"],
            denoised_mse_folds=results["denoised_mse_folds"],
            original_mse_avg=results["original_mse_avg"],
            original_mse_folds=results["original_mse_folds"],
            optimal_cutoff=optimal_cutoff,
            ticker=ticker,
            show_folds=False
        )

        # Generate final predictions using optimal cutoff
        final_predictions = predict_stock(ticker, forecast_days=forecast_days, cutoff=optimal_cutoff)

        return {
            "search_plot": search_plot_b64,
            "optimal_cutoff": optimal_cutoff,
            "final_predictions": final_predictions,
            "search_results": results
        }
    except Exception as e:
        print("SEARCH ERROR:", e)
        return {"error": str(e)}


# =========================
# Predict
# =========================
@app.get("/predict/{ticker}")
def predict_stock(ticker: str, forecast_days: int = 5, cutoff: float = 0.3):
    def safe_flatten(x, length):
        # Returns a plain Python list of fixed length; falls back to [None]*length
        try:
            arr = np.array(x).reshape(-1)
            return arr.tolist() if len(arr) == length else [None] * length
        except Exception:
            return [None] * length

    try:
        df = get_stock_data(ticker)
        df = compute_features(df)

        series_raw = df["log_return"].values
        denoised, _, _ = fourier_denoise(series_raw, cutoff=cutoff)
        series = denoised  # train on denoised signal to reduce noise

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

        # Reconstruct price from cumulative log returns; last_price is the anchor point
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

        # --- Price forecast plot (OOP style for thread safety) ---
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates[start_idx:], price[start_idx:], label="Actual Price", color=color_map["actual"])
        for k, v in price_preds.items():
            if None not in v:
                ax.plot(test_dates, v, label=k.upper(), color=color_map.get(k, "black"))
        ax.legend()
        ax.set_title(f"{ticker} Price Forecast ({forecast_days} days)")
        price_b64 = _fig_to_base64(fig)

        # --- Log return forecast plot ---
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(dates[start_idx:], series_raw[start_idx:], label="Actual Log Return", color=color_map["actual"])
        ax.plot(dates[start_idx:], denoised[start_idx:], label=f"Denoised (cutoff={cutoff})", color=color_map["denoised"])
        for k, v in results.items():
            if None not in v:
                ax.plot(test_dates, v, label=k.upper(), color=color_map.get(k, "black"))
        ax.legend()
        ax.set_title(f"{ticker} Log Return Forecast ({forecast_days} days)")
        log_b64 = _fig_to_base64(fig)

        # --- Build output tables ---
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
