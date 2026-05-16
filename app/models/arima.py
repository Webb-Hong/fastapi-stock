import warnings
import numpy as np
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA as _StatsARIMA

warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)
np.seterr(all='ignore')


def train_arima(series):
    """Auto-search (p,d,q) order. Used once for final prediction and CV order detection."""
    return auto_arima(series, seasonal=False, suppress_warnings=True, error_action='ignore')


def predict_arima(model, steps=5):
    preds = model.predict(n_periods=steps)
    return preds.tolist(), model.order


def train_arima_fixed_order(series: np.ndarray, order: tuple):
    """Fixed-order statsmodels fit — ~10-20x faster than auto_arima, used in CV folds."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _StatsARIMA(series, order=order).fit(disp=False)
