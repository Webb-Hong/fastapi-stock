import numpy as np
from typing import List, Dict, Optional
from app.data import get_stock_data
from app.preprocess import compute_features, fourier_denoise
from app.models.arima import train_arima, predict_arima
from app.models.xgboost import train_xgb, predict_xgb
from app.models.lstm import train_lstm, predict_lstm
from app.models.seq2seq import train_seq2seq, predict_seq2seq
from app.models.attention import train_attention, predict_attention


def _train_and_predict(model_name: str, train_data: np.ndarray, test_length: int) -> Optional[np.ndarray]:
    """Train a model and return predictions for test_length steps."""
    try:
        if model_name == "arima":
            model = train_arima(train_data)
            preds, _ = predict_arima(model, test_length)
            return np.array(preds)

        elif model_name == "xgboost":
            model = train_xgb(train_data, lag=5)
            X_last = train_data[-5:] if len(train_data) >= 5 else train_data
            preds = predict_xgb(model, X_last, test_length)
            return np.array(preds)

        elif model_name == "lstm":
            model = train_lstm(train_data, lag=5)
            X_last = train_data[-5:] if len(train_data) >= 5 else train_data
            preds = predict_lstm(model, X_last, test_length)
            return np.array(preds)

        elif model_name == "seq2seq":
            if len(train_data) <= 5 + test_length:
                return None
            model = train_seq2seq(train_data, lag=5, forecast_days=test_length)
            X_last = train_data[-5:] if len(train_data) >= 5 else train_data
            preds = predict_seq2seq(model, X_last, test_length)
            return np.array(preds)

        elif model_name == "attention":
            model = train_attention(train_data, 5)
            X_last = train_data[-5:] if len(train_data) >= 5 else train_data
            preds = predict_attention(model, X_last, test_length)
            return np.array(preds)

        else:
            return None
    except Exception as e:
        print(f"Error training {model_name}: {e}")
        return None


def search_optimal_cutoff(
    ticker: str,
    forecast_days: int = 5,
    cutoff_values: Optional[List[float]] = None,
    models_to_use: List[str] = None
) -> Dict:
    """
    Search for optimal Fourier cutoff frequency using 5-Fold time series CV.

    Data is split into 5 equal segments [g1, g2, g3, g4, g5]:
    - Fold 1: train on g1,      test on g2  (FFT on g1+g2)
    - Fold 2: train on g1+g2,   test on g3  (FFT on g1+g2+g3)
    - Fold 3: train on g1+g2+g3, test on g4 (FFT on g1+g2+g3+g4)
    - Fold 4: train on g1..g4,  test on g5  (FFT on all)

    For each cutoff and fold:
    - Train models on denoised training data
    - Predict on test data
    - Calculate two MSEs: denoised MSE (using denoised test) and original MSE (using raw test)

    Returns:
        Dict with optimal_cutoff, MSE curves, and fold-wise results
    """
    if cutoff_values is None:
        cutoff_values = [round(i * 0.01, 2) for i in range(1, 51)]  # 0.01 to 0.50

    if models_to_use is None:
        models_to_use = ["arima", "xgboost", "lstm", "seq2seq", "attention"]

    # Download and preprocess data
    df = get_stock_data(ticker)
    df = compute_features(df)
    series_raw = df["log_return"].values

    if len(series_raw) < 100:
        raise ValueError(f"Not enough data for {ticker}: {len(series_raw)} points")

    # Prepare 5-Fold time series CV
    fold_size = len(series_raw) // 5

    # Results storage: for each cutoff, store 4 fold values
    denoised_mse_results = []  # List[List[float]] - len = num_cutoffs, inner len = 4 folds
    original_mse_results = []

    # Grid search over cutoff values
    for cutoff in cutoff_values:
        denoised_mse_folds = []  # 4 values (one per fold)
        original_mse_folds = []

        # 5-Fold time series CV (4 effective folds)
        for fold_idx in range(4):
            test_start = (fold_idx + 1) * fold_size
            test_end = (fold_idx + 2) * fold_size if fold_idx < 3 else len(series_raw)

            train_raw = series_raw[:test_start]
            test_raw = series_raw[test_start:test_end]

            # Apply Fourier denoise to FULL segment [0:test_end]
            full_segment = series_raw[:test_end]
            denoised_full, _, _ = fourier_denoise(full_segment, cutoff=cutoff)

            denoised_train = denoised_full[:test_start]
            denoised_test = denoised_full[test_start:test_end]

            # Train all models and collect predictions
            all_denoised_preds = []
            all_original_preds = []

            for model_name in models_to_use:
                preds = _train_and_predict(model_name, denoised_train, len(test_raw))

                if preds is not None and len(preds) == len(test_raw):
                    all_denoised_preds.append(preds)
                    all_original_preds.append(preds)

            # Ensemble prediction (average across models)
            if all_denoised_preds:
                ensemble_preds = np.mean(all_denoised_preds, axis=0)

                # Calculate MSEs
                mse_denoised = np.mean((denoised_test - ensemble_preds) ** 2)
                mse_original = np.mean((test_raw - ensemble_preds) ** 2)
            else:
                mse_denoised = np.nan
                mse_original = np.nan

            denoised_mse_folds.append(mse_denoised)
            original_mse_folds.append(mse_original)

        denoised_mse_results.append(denoised_mse_folds)
        original_mse_results.append(original_mse_folds)

    # Calculate average MSE across 4 folds for each cutoff
    denoised_mse_avg = [np.nanmean(mses) for mses in denoised_mse_results]
    original_mse_avg = [np.nanmean(mses) for mses in original_mse_results]

    # Find optimal cutoff (minimize original MSE)
    valid_indices = [i for i, mse in enumerate(original_mse_avg) if not np.isnan(mse)]
    if not valid_indices:
        raise ValueError("No valid MSE values computed")

    optimal_idx = valid_indices[np.argmin([original_mse_avg[i] for i in valid_indices])]
    optimal_cutoff = cutoff_values[optimal_idx]

    return {
        "optimal_cutoff": float(optimal_cutoff),
        "results": {
            "cutoff_values": [float(c) for c in cutoff_values],
            "denoised_mse_avg": [float(m) if not np.isnan(m) else None for m in denoised_mse_avg],
            "denoised_mse_folds": [[float(m) if not np.isnan(m) else None for m in fold_mses]
                                   for fold_mses in denoised_mse_results],
            "original_mse_avg": [float(m) if not np.isnan(m) else None for m in original_mse_avg],
            "original_mse_folds": [[float(m) if not np.isnan(m) else None for m in fold_mses]
                                   for fold_mses in original_mse_results],
        }
    }
