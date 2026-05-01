import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import numpy as np
from io import BytesIO
import base64


def _fig_to_base64(fig) -> str:
    """Serialize a matplotlib Figure to a base64 PNG string, then close it."""
    buf = BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    data = base64.b64encode(buf.read()).decode("utf-8")
    plt.close(fig)
    return data


def plot_price_logreturn(df, ticker):
    price = df["price"]
    log_return = df["log_return"]
    N = len(price)
    n = len(log_return)

    # --- Price: series, ACF, PACF, FFT ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(price)
    axes[0, 0].set_title(f"{ticker} Price Series")
    plot_acf(price, ax=axes[0, 1])
    plot_pacf(price, ax=axes[1, 0])
    fft_vals = np.abs(np.fft.fft(price))
    freqs = np.fft.fftfreq(N)
    axes[1, 1].plot(freqs[:N // 2], fft_vals[:N // 2])
    axes[1, 1].set_title(f"{ticker} Price FFT")
    fig.tight_layout()
    price_b64 = _fig_to_base64(fig)

    # --- Log Return: series, ACF, PACF, FFT ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(log_return)
    axes[0, 0].set_title(f"{ticker} Log Return Series")
    plot_acf(log_return, ax=axes[0, 1])
    plot_pacf(log_return, ax=axes[1, 0])
    fft_vals = np.abs(np.fft.fft(log_return))
    freqs = np.fft.fftfreq(n)
    axes[1, 1].plot(freqs[:n // 2], fft_vals[:n // 2])
    axes[1, 1].set_title(f"{ticker} Log Return FFT")
    fig.tight_layout()
    log_b64 = _fig_to_base64(fig)

    return price_b64, log_b64
