import numpy as np
import warnings
import xgboost as xgb

warnings.filterwarnings('ignore')


def create_lag_features(series, lag=5):
    """將 1D 序列轉為滑動視窗特徵矩陣，回傳 (X, y)。"""
    series = np.asarray(series, dtype=float)
    n = len(series) - lag
    idx = np.arange(lag) + np.arange(n)[:, None]  # 向量化滑窗，比 list comprehension 快
    return series[idx], series[lag:]


def train_xgb(series, lag=5):
    X, y = create_lag_features(series, lag)
    model = xgb.XGBRegressor(n_estimators=100, verbosity=0)
    model.fit(X, y, verbose=False)
    return model


def predict_xgb(model, last_window, steps=5):
    window = np.asarray(last_window, dtype=float).flatten()
    preds = []
    for _ in range(steps):
        pred = float(model.predict(window.reshape(1, -1))[0])
        preds.append(pred)
        window = np.append(window[1:], pred)
    return preds
