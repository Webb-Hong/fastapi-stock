import numpy as np
import yfinance as yf


def compute_features(df):
    df["log_return"] = np.log(df["price"] / df["price"].shift(1))
    df["ma5"] = df["price"].rolling(5).mean()
    df["std5"] = df["log_return"].rolling(5).std()

    sp500 = yf.download("^GSPC", start="2015-01-01")[["Close"]].rename(columns={"Close": "sp500"})
    taiex = yf.download("^TWII", start="2015-01-01")[["Close"]].rename(columns={"Close": "taiex"})

    df = df.join(sp500).join(taiex).dropna()
    return df


def fourier_denoise(series, cutoff=0.1):
    """
    Low-pass filter via FFT. Keeps frequencies below `cutoff` and zeroes the rest.
    Returns (denoised, freqs, amplitudes).
    """
    series = series.flatten()
    n = len(series)
    fft_vals = np.fft.fft(series)
    freqs = np.fft.fftfreq(n)
    filtered = np.where(np.abs(freqs) > cutoff, 0, fft_vals)
    denoised = np.fft.ifft(filtered).real
    return denoised, freqs, np.abs(fft_vals)
