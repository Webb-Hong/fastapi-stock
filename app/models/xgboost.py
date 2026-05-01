import xgboost as xgb
import numpy as np

def create_lag_features(series, lag=5):
    X, y = [], []
    for i in range(lag, len(series)):
        X.append(series[i-lag:i])
        y.append(series[i])
    return np.array(X), np.array(y)

def train_xgb(series, lag=5):
    X, y = create_lag_features(series, lag)
    model = xgb.XGBRegressor(n_estimators=100)
    model.fit(X, y)
    return model

def predict_xgb(model, last_window, steps=5):
    preds = []
    window = np.array(last_window).reshape(-1)  # 確保是一維 array

    for _ in range(steps):
        pred = model.predict(window.reshape(1, -1))[0]
        preds.append(float(pred))  # 確保可 JSON 序列化
        window = np.append(window[1:], pred)
    return preds