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


def plot_cutoff_search_results(
    cutoff_values: list,
    denoised_mse_avg: list,
    denoised_mse_folds: list,
    original_mse_avg: list,
    original_mse_folds: list,
    optimal_cutoff: float,
    ticker: str,
    show_folds: bool = False
) -> str:
    """
    Plot cutoff search results with MSE curves.

    Args:
        cutoff_values: List of cutoff frequencies tested
        denoised_mse_avg: Average MSE on denoised log returns
        denoised_mse_folds: MSE values for 4 folds on denoised data
        original_mse_avg: Average MSE on original log returns
        original_mse_folds: MSE values for 4 folds on original data
        optimal_cutoff: Optimal cutoff value (marked on plot)
        ticker: Stock ticker
        show_folds: Whether to display individual fold curves

    Returns:
        Base64 encoded PNG image string
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    # Convert None to NaN for plotting
    denoised_mse_avg_plot = [m if m is not None else np.nan for m in denoised_mse_avg]
    original_mse_avg_plot = [m if m is not None else np.nan for m in original_mse_avg]

    # Plot average lines (thicker, more prominent)
    ax.plot(cutoff_values, denoised_mse_avg_plot,
            color='steelblue', linewidth=3.5, label='Denoised MSE (avg)', zorder=10)
    ax.plot(cutoff_values, original_mse_avg_plot,
            color='darkred', linewidth=4, label='Original MSE (avg)', zorder=11, marker='o', markersize=4)

    # Plot fold lines if requested (thinner, semi-transparent)
    if show_folds:
        for fold_idx, (denoised_fold, original_fold) in enumerate(zip(denoised_mse_folds, original_mse_folds)):
            denoised_fold_plot = [m if m is not None else np.nan for m in denoised_fold]
            original_fold_plot = [m if m is not None else np.nan for m in original_fold]

            ax.plot(cutoff_values, denoised_fold_plot,
                    color='lightblue', linewidth=0.8, alpha=0.4, zorder=1)
            ax.plot(cutoff_values, original_fold_plot,
                    color='lightcoral', linewidth=0.8, alpha=0.4, zorder=2)

    # Find and mark optimal cutoff
    try:
        optimal_idx = cutoff_values.index(optimal_cutoff)
        optimal_mse = original_mse_avg_plot[optimal_idx]

        if not np.isnan(optimal_mse):
            ax.scatter([optimal_cutoff], [optimal_mse],
                      color='red', s=300, marker='*', zorder=15, edgecolors='darkred', linewidths=2)
            ax.annotate(f'Optimal\nf={optimal_cutoff:.3f}\nMSE={optimal_mse:.6f}',
                       xy=(optimal_cutoff, optimal_mse),
                       xytext=(20, 20), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.8', fc='yellow', alpha=0.8, edgecolor='orange', linewidth=2),
                       arrowprops=dict(arrowstyle='->', color='red', lw=2),
                       fontsize=10, fontweight='bold')
    except (ValueError, IndexError):
        pass

    ax.set_xlabel('Frequency Cutoff (f)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=12, fontweight='bold')
    ax.set_title(f'{ticker} - Optimal Frequency Cutoff Search (5-Fold CV)', fontsize=14, fontweight='bold')
    ax.legend(loc='best', fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3, linestyle='--')

    fig.tight_layout()
    return _fig_to_base64(fig)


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
