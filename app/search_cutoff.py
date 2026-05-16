import numpy as np
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Optional
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from app.data import get_stock_data
from app.preprocess import compute_features
from app.models.arima import train_arima, train_arima_fixed_order
from app.models.xgboost import train_xgb, predict_xgb, create_lag_features
from app.models.lstm import train_lstm, predict_lstm
from app.models.seq2seq import train_seq2seq, predict_seq2seq
from app.models.attention import train_attention, predict_attention

# TF 模型（LSTM / Seq2Seq / Attention）在多執行緒下需序列化建圖，共用此鎖
_tf_lock = threading.Lock()
_LAG = 5


def _apply_cutoff(fft_vals: np.ndarray, freqs: np.ndarray, cutoff: float) -> np.ndarray:
    """對 FFT 係數施加低通遮罩，回傳 IFFT 後的實數序列。"""
    return np.fft.ifft(np.where(np.abs(freqs) > cutoff, 0, fft_vals)).real


def _make_xy(arr: np.ndarray, lag: int):
    """從 1D 序列建立滑動視窗特徵矩陣 X 與目標向量 y。"""
    n = len(arr) - lag
    idx = np.arange(lag) + np.arange(n)[:, None]  # 向量化索引，避免 Python 迴圈
    return arr[idx], arr[lag:]


def _batch_predict(model_name: str, model, x: np.ndarray, lag: int) -> np.ndarray:
    """對 2D lag 特徵矩陣 x（shape: n_samples × lag）做批次預測。"""
    try:
        if model_name == "xgboost":
            return model.predict(x)
        x3d = x.reshape(-1, lag, 1)
        if model_name == "lstm":
            return model.predict(x3d, verbose=0).flatten()
        elif model_name == "seq2seq":
            return model.predict(x3d, verbose=0)[:, 0, 0]
        elif model_name == "attention":
            return model.predict(x3d, verbose=0).flatten()
    except Exception as e:
        print(f"  [{model_name}] batch predict error: {e}")
    return np.full(len(x), float("nan"))


def _batch_predict_custom(model_instance, x: np.ndarray) -> np.ndarray:
    """對自訂模型逐列呼叫 predict(row, 1)，回傳預測陣列。"""
    try:
        preds = [float(np.array(model_instance.predict(row, 1)).flatten()[0]) for row in x]
        return np.array(preds, dtype=float)
    except Exception as e:
        print(f"  [custom] batch predict error: {e}")
        return np.full(len(x), float("nan"))


def _train_model(
    model_name: str,
    train_data: np.ndarray,
    arima_order: Optional[tuple] = None,
) -> tuple:
    """
    訓練指定模型，回傳 (model, training_loss)；失敗時回傳 (None, None)。

    ARIMA：回傳 statsmodels ARIMAResults，支援 .append() 做滾動預測。
    Keras 模型：已內建 EarlyStopping(patience=10)，epochs 上限 100。
    """
    lag = _LAG
    try:
        if model_name == "arima":
            if arima_order is None:
                arima_order = train_arima(train_data).order
            model = train_arima_fixed_order(train_data, arima_order)
            return model, float(np.mean(model.resid ** 2))

        elif model_name == "xgboost":
            model = train_xgb(train_data, lag=lag)
            X_tr, y_tr = create_lag_features(train_data, lag)
            return model, float(np.mean((y_tr - model.predict(X_tr)) ** 2))

        elif model_name == "lstm":
            with _tf_lock:
                model = train_lstm(train_data, lag=lag)
            return model, float(model.history.history['loss'][-1])

        elif model_name == "seq2seq":
            if len(train_data) <= lag + 1:
                return None, None
            with _tf_lock:
                model = train_seq2seq(train_data, lag=lag, steps=1)
            return model, float(model.history.history['loss'][-1])

        elif model_name == "attention":
            with _tf_lock:
                model = train_attention(train_data, lag)
            return model, float(model.history.history['loss'][-1])

    except Exception as e:
        print(f"  [{model_name}] training error: {e}")
    return None, None


def _predict_one_step(model_name: str, model, window: np.ndarray) -> float:
    """從長度為 lag 的 1D 視窗預測下一步（ARIMA 不經此路徑）。"""
    try:
        if model_name == "xgboost":
            return float(predict_xgb(model, window, 1)[0])
        elif model_name == "lstm":
            return float(predict_lstm(model, window, 1)[0])
        elif model_name == "seq2seq":
            return float(predict_seq2seq(model, window, steps=1)[0])
        elif model_name == "attention":
            return float(predict_attention(model, window, 1)[0])
    except Exception as e:
        print(f"  [{model_name}] prediction error: {e}")
    return float("nan")


def search_optimal_cutoff(
    ticker: str,
    forecast_days: int = 5,
    cutoff_values: Optional[List[float]] = None,
    model_name: str = "arima",
    progress_callback=None,
    start_date: str = "2015-01-01",
    custom_model_class=None,
) -> Dict:
    """
    以 4-fold 擴張視窗時序 CV 搜尋最佳 Fourier cutoff。

    每個 (cutoff, fold) 的流程：
      1. 對整個 fold 視窗（train+test）做一次 FFT（預先計算，只有遮罩因 cutoff 不同）。
      2. 在去噪訓練段訓練模型。
      3. 批次預測去噪測試段的滑動視窗。
      4. original_mse  = mean((r_raw - r̂)²)  ← 用於選擇最佳 cutoff
         denoised_mse  = mean((r̃ - r̂)²)     ← 用於繪圖曲線

    支援自訂模型：傳入 custom_model_class（BaseStockPredictionModel 子類），
    此時 model_name 參數無效。

    最佳化：
      - 每個 fold 只做一次 FFT；O(N) 的遮罩運算隨 cutoff 變化。
      - ARIMA：auto_arima 只跑一次以確定 (p,d,q)；各 fold 使用快速 statsmodels fit。
      - Fold 以 ThreadPoolExecutor 平行執行；TF 模型透過 _tf_lock 序列化。
    """
    if cutoff_values is None:
        cutoff_values = [round(i * 0.05, 2) for i in range(1, 11)]

    df = get_stock_data(ticker, start_date=start_date)
    if df is None or len(df) == 0:
        raise ValueError(f"Failed to download data for {ticker}")
    df = compute_features(df, start_date=start_date)
    series_raw = df["log_return"].values

    if len(series_raw) < 100:
        raise ValueError(f"Not enough data for {ticker}: {len(series_raw)} points")

    fold_size = len(series_raw) // 5
    n_folds = 4
    lag = _LAG

    # ── 預先計算各 fold 的 FFT（含 train+test 整段），遮罩操作 O(N) 可快速重用 ──
    fold_meta = []
    for fold_idx in range(n_folds):
        train_end = (fold_idx + 1) * fold_size
        test_end  = (fold_idx + 2) * fold_size if fold_idx < n_folds - 1 else len(series_raw)
        fold_meta.append({
            "train_end":  train_end,
            "test_end":   test_end,
            "test_raw":   series_raw[train_end:test_end],
            "fold_fft":   np.fft.fft(series_raw[:test_end]),
            "fold_freqs": np.fft.fftfreq(test_end),
        })

    # ── ARIMA：只跑一次 auto_arima 確定 order，CV fold 用固定 order ──
    arima_order = None
    if custom_model_class is None and model_name == "arima":
        print("  [ARIMA] Running auto_arima once to fix (p,d,q) order...")
        arima_order = train_arima(series_raw).order
        print(f"  [ARIMA] Fixed order: {arima_order}")

    # ── 單一 fold 評估（由執行緒池呼叫）──
    def evaluate_fold(fm: dict, cutoff: float) -> tuple:
        train_end = fm["train_end"]
        test_end  = fm["test_end"]
        test_raw  = fm["test_raw"]

        # 對整段 fold（train+test）去噪，只需對 FFT 係數施加遮罩
        denoised_full  = _apply_cutoff(fm["fold_fft"], fm["fold_freqs"], cutoff)
        denoised_train = denoised_full[:train_end]
        denoised_test  = denoised_full[train_end:test_end]

        if len(denoised_test) <= lag:
            return float("nan"), float("nan")

        # ── 自訂模型路徑（必須在 _train_model 之前處理，避免走到 ARIMA 分支）──
        if custom_model_class is not None:
            X_train, y_train = create_lag_features(denoised_train, lag)
            try:
                model_instance = custom_model_class()
                model_instance.fit(X_train, y_train)
            except Exception as e:
                print(f"  [custom] training error: {e}")
                return float("nan"), float("nan")

            x_test, y_denoised = _make_xy(denoised_test, lag)
            _,      y_raw      = _make_xy(test_raw, lag)
            preds = _batch_predict_custom(model_instance, x_test)
        else:
            # ── 內建模型路徑 ──
            model, _ = _train_model(model_name, denoised_train, arima_order)
            if model is None:
                return float("nan"), float("nan")

            if model_name == "arima":
                # ARIMA 批次預測：跳過前 lag 個測試點，與非 ARIMA 樣本數對齊
                n_preds = len(test_raw) - lag
                try:
                    preds = np.array(model.forecast(n_preds), dtype=float)
                except Exception:
                    return float("nan"), float("nan")
                y_raw      = test_raw[lag:]
                y_denoised = denoised_test[lag:]
            else:
                x_test, y_denoised = _make_xy(denoised_test, lag)
                _,      y_raw      = _make_xy(test_raw, lag)
                preds = _batch_predict(model_name, model, x_test, lag)

        preds      = np.array(preds,      dtype=float)
        y_raw      = np.array(y_raw,      dtype=float)
        y_denoised = np.array(y_denoised, dtype=float)

        valid = np.isfinite(preds) & np.isfinite(y_raw) & np.isfinite(y_denoised)
        if valid.sum() == 0:
            return float("nan"), float("nan")

        original_mse    = float(np.mean((y_raw[valid]      - preds[valid]) ** 2))
        denoised_errors = float(np.mean((y_denoised[valid] - preds[valid]) ** 2))
        return original_mse, denoised_errors

    # ── Grid search：每個 cutoff 的各 fold 平行執行 ──
    original_mse_results:    list = []
    denoised_errors_results: list = []
    total_steps = len(cutoff_values)

    for cutoff_idx, cutoff in enumerate(
        tqdm(cutoff_values, desc=f"Searching [{model_name}]", unit="cutoff")
    ):
        if progress_callback:
            progress_callback(
                cutoff_idx + 1, total_steps,
                f"Cutoff {cutoff_idx+1}/{total_steps}: f={cutoff:.2f}",
            )

        o_folds = [float("nan")] * n_folds
        d_folds = [float("nan")] * n_folds

        with ThreadPoolExecutor(max_workers=n_folds) as pool:
            future_map = {pool.submit(evaluate_fold, fold_meta[i], cutoff): i
                          for i in range(n_folds)}
            for fut in as_completed(future_map):
                i = future_map[fut]
                try:
                    o_folds[i], d_folds[i] = fut.result()
                except Exception as e:
                    print(f"  Fold {i} error at cutoff={cutoff}: {e}")

        original_mse_results.append(o_folds)
        denoised_errors_results.append(d_folds)

    # ── 聚合各 fold 結果，選出最佳 cutoff ──
    original_mse_avg    = [np.nanmean(m) for m in original_mse_results]
    denoised_errors_avg = [np.nanmean(d) for d in denoised_errors_results]

    valid_idx = [i for i, m in enumerate(original_mse_avg) if not np.isnan(m)]
    if not valid_idx:
        raise ValueError("No valid MSE values computed")

    optimal_idx    = valid_idx[int(np.argmin([original_mse_avg[i] for i in valid_idx]))]
    optimal_cutoff = cutoff_values[optimal_idx]

    def _safe(v):
        return float(v) if (v is not None and not np.isnan(v)) else None

    display_name = custom_model_class.__name__ if custom_model_class is not None else model_name

    return {
        "optimal_cutoff": float(optimal_cutoff),
        "model_used":     display_name,
        "results": {
            "cutoff_values":          [float(c) for c in cutoff_values],
            "denoised_errors_avg":    [_safe(m) for m in denoised_errors_avg],
            "denoised_errors_folds":  [[_safe(m) for m in row] for row in denoised_errors_results],
            "original_mse_avg":       [_safe(m) for m in original_mse_avg],
            "original_mse_folds":     [[_safe(m) for m in row] for row in original_mse_results],
        },
    }
