from pmdarima import auto_arima

def train_arima(series):
    model = auto_arima(series, seasonal=False, suppress_warnings=True)
    return model

def predict_arima(model, steps=5):
    preds = model.predict(n_periods=steps)
    order = model.order  # ⭐ (p,d,q)
    return preds.tolist(), order