import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Attention, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping


def train_attention(series, lag=5, epochs=100):
    series = np.asarray(series, dtype=float)
    n = len(series) - lag
    idx = np.arange(lag) + np.arange(n)[:, None]
    X = series[idx].reshape(n, lag, 1)
    y = series[lag:]

    inputs = Input(shape=(lag, 1))
    lstm_out = LSTM(50, return_sequences=True)(inputs)
    attended = Attention()([lstm_out, lstm_out])
    output = Dense(1)(Flatten()(attended))

    model = Model(inputs, output)
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, callbacks=[es], verbose=0)
    return model


def predict_attention(model, last_window, steps=5):
    lag = model.input_shape[1]
    window = np.asarray(last_window, dtype=float).flatten()[-lag:]
    preds = []
    for _ in range(steps):
        pred = float(model.predict(window.reshape(1, lag, 1), verbose=0)[0, 0])
        preds.append(pred)
        window = np.append(window[1:], pred)
    return preds
