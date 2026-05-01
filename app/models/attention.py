import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Attention
from tensorflow.keras.models import Model

def train_attention(series, lag=5):

    X, y = [], []
    for i in range(lag, len(series)):
        X.append(series[i-lag:i])
        y.append(series[i])

    X = np.array(X).reshape(-1, lag, 1)
    y = np.array(y)

    inputs = Input(shape=(lag,1))
    lstm_out = LSTM(50, return_sequences=True)(inputs)

    attention = Attention()([lstm_out, lstm_out])
    flatten = tf.keras.layers.Flatten()(attention)

    output = Dense(1)(flatten)

    model = Model(inputs, output)
    model.compile(optimizer="adam", loss="mse")
    model.fit(X, y, epochs=20, verbose=0)

    return model

def predict_attention(model, last_window, steps=5):
    preds = []
    window = np.array(last_window)

    for _ in range(steps):
        x_input = window[-len(last_window):].reshape(1, len(last_window),1)
        pred = model.predict(x_input, verbose=0)[0][0]
        preds.append(float(pred))
        window = np.append(window, pred)

    return preds