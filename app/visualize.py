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
    denoised_errors_avg: list,
    denoised_errors_folds: list,
    original_mse_avg: list,
    original_mse_folds: list,
    optimal_cutoff: float,
    ticker: str,
    show_folds: bool = True
) -> str:
    """
    Plot cutoff search results with two curves and fold error ranges.

    Args:
        cutoff_values: List of cutoff frequencies tested
        denoised_errors_avg: Average MSE of predictions vs denoised test values per cutoff
        denoised_errors_folds: Per-fold denoised MSE values
        original_mse_avg: Average MSE on raw log returns (selection criterion)
        original_mse_folds: Per-fold original MSE values
        optimal_cutoff: Optimal cutoff value (marked on plot)
        ticker: Stock ticker
        show_folds: Whether to display individual fold curves (default True)

    Returns:
        Base64 encoded PNG image string
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    # Convert None to NaN for plotting
    denoised_errors_avg_plot = [m if m is not None else np.nan for m in denoised_errors_avg]
    original_mse_avg_plot    = [m if m is not None else np.nan for m in original_mse_avg]

    # Calculate fold error ranges (min/max for each cutoff)
    loss_min = []
    loss_max = []
    original_min = []
    original_max = []

    for loss_fold, original_fold in zip(denoised_errors_folds, original_mse_folds):
        loss_fold_clean    = [m for m in loss_fold    if m is not None and not np.isnan(m)]
        original_fold_clean = [m for m in original_fold if m is not None and not np.isnan(m)]

        loss_min.append(min(loss_fold_clean) if loss_fold_clean else np.nan)
        loss_max.append(max(loss_fold_clean) if loss_fold_clean else np.nan)
        original_min.append(min(original_fold_clean) if original_fold_clean else np.nan)
        original_max.append(max(original_fold_clean) if original_fold_clean else np.nan)

    # Plot fold error ranges as shaded areas
    ax.fill_between(cutoff_values, loss_min, loss_max,
                    alpha=0.2, color='steelblue', label='Denoised MSE (fold range)')
    ax.fill_between(cutoff_values, original_min, original_max,
                    alpha=0.2, color='darkred', label='Original MSE (fold range)')

    # Plot average lines (thicker, more prominent)
    ax.plot(cutoff_values, denoised_errors_avg_plot,
            color='steelblue', linewidth=3.5, label='Denoised MSE (average)', zorder=10)
    ax.plot(cutoff_values, original_mse_avg_plot,
            color='darkred', linewidth=4, label='Original MSE (average)', zorder=11, marker='o', markersize=6)

    # Plot individual fold points if requested
    if show_folds:
        for fold_idx in range(len(denoised_errors_folds[0]) if denoised_errors_folds else 0):
            loss_fold_data    = [fold[fold_idx] if fold_idx < len(fold) else np.nan for fold in denoised_errors_folds]
            original_fold_data = [fold[fold_idx] if fold_idx < len(fold) else np.nan for fold in original_mse_folds]

            ax.plot(cutoff_values, loss_fold_data,
                    color='lightblue', linewidth=1, alpha=0.3, zorder=1, linestyle=':')
            ax.plot(cutoff_values, original_fold_data,
                    color='lightcoral', linewidth=1, alpha=0.3, zorder=2, linestyle=':')

    # Find and mark optimal cutoff (VERIFY it's the actual minimum)
    try:
        # Find the true minimum from the MSE data
        valid_mses = [(i, m) for i, m in enumerate(original_mse_avg_plot) if not np.isnan(m)]
        if valid_mses:
            actual_optimal_idx, actual_optimal_mse = min(valid_mses, key=lambda x: x[1])
            actual_optimal_cutoff = cutoff_values[actual_optimal_idx]

            # Trust the actual minimum from the data — guards against mismatch.
            if abs(float(actual_optimal_cutoff) - float(optimal_cutoff)) > 1e-6:
                optimal_cutoff = actual_optimal_cutoff
                optimal_mse = actual_optimal_mse
            else:
                optimal_idx = cutoff_values.index(optimal_cutoff)
                optimal_mse = original_mse_avg_plot[optimal_idx]

            if not np.isnan(optimal_mse):
                ax.scatter([optimal_cutoff], [optimal_mse],
                          color='red', s=400, marker='*', zorder=15, edgecolors='darkred', linewidths=2)
                ax.annotate(f'Optimal\nf={optimal_cutoff:.3f}\nMSE={optimal_mse:.6f}',
                           xy=(optimal_cutoff, optimal_mse),
                           xytext=(20, 20), textcoords='offset points',
                           bbox=dict(boxstyle='round,pad=0.8', fc='yellow', alpha=0.85, edgecolor='orange', linewidth=2),
                           arrowprops=dict(arrowstyle='->', color='red', lw=2.5),
                           fontsize=11, fontweight='bold')
    except (ValueError, IndexError, TypeError) as e:
        print(f"Error marking optimal cutoff: {e}")
        pass

    ax.set_xlabel('Frequency Cutoff (f)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Mean Squared Error (MSE)', fontsize=12, fontweight='bold')
    ax.set_title(f'{ticker} - Optimal Frequency Cutoff Search (4-Fold CV)', fontsize=14, fontweight='bold')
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
