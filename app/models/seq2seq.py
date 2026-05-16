import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed
from tensorflow.keras.callbacks import EarlyStopping


def train_seq2seq(series, lag=5, steps=5, epochs=100):
    series = np.asarray(series, dtype=float)
    n = len(series) - lag - steps
    idx = np.arange(lag) + np.arange(n)[:, None]
    X = series[idx].reshape(n, lag, 1)
    y = np.array([series[i + lag: i + lag + steps] for i in range(n)])

    model = Sequential([
        LSTM(50, input_shape=(lag, 1)),
        RepeatVector(steps),
        LSTM(50, return_sequences=True),
        TimeDistributed(Dense(1)),
    ])
    model.compile(optimizer='adam', loss='mse')
    es = EarlyStopping(monitor='loss', patience=10, restore_best_weights=True)
    model.fit(X, y, epochs=epochs, callbacks=[es], verbose=0)
    return model


def predict_seq2seq(model, last_window, steps=5):
    lag = model.input_shape[1]
    x = np.asarray(last_window, dtype=float).flatten()[-lag:].reshape(1, lag, 1)
    return model.predict(x, verbose=0)[0, :, 0].tolist()
