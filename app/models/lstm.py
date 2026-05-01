import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def train_lstm(series, lag=5):
    # 建立 X, y
    X, y = [], []
    for i in range(lag, len(series)):
        X.append(series[i-lag:i])
        y.append(series[i])
    X = np.array(X).reshape(-1, lag, 1)  # (samples, timesteps, features)
    y = np.array(y)

    # 建立模型
    model = Sequential([
        LSTM(50, input_shape=(lag, 1)),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X, y, epochs=20, verbose=0)

    return model

def predict_lstm(model, last_window, steps=5):
    """
    model: 已訓練 LSTM
    last_window: 最近 lag 個值
    steps: 預測步數
    """
    preds = []
    lag = len(last_window)
    window = np.array(last_window).reshape(-1)  # 一維

    for _ in range(steps):
        x_input = window[-lag:].reshape(1, lag, 1)  # shape=(1, lag, 1)
        pred = model.predict(x_input, verbose=0)[0][0]
        preds.append(float(pred))  # 轉成 float, 可 JSON 序列化
        window = np.append(window, pred)  # 更新 window

    return preds