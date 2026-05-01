import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, RepeatVector, TimeDistributed

def train_seq2seq(series, lag=5, steps=5):
    X, y = [], []

    for i in range(lag, len(series)-steps):
        X.append(series[i-lag:i])
        y.append(series[i:i+steps])

    X = np.array(X).reshape(-1, lag, 1)
    y = np.array(y)

    model = Sequential([
        LSTM(50, input_shape=(lag,1)),
        RepeatVector(steps),
        LSTM(50, return_sequences=True),
        TimeDistributed(Dense(1))
    ])

    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=20, verbose=0)

    return model

def predict_seq2seq(model, last_window, steps=5):
    x_input = np.array(last_window).reshape(1, len(last_window), 1)
    preds = model.predict(x_input, verbose=0)[0,:,0]
    return preds.tolist()