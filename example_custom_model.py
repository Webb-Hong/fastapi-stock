"""
Example custom model for Mode 3 testing.

Upload this file in the Mode 3 sidebar to test the custom model feature.
The file contains ONE class that inherits BaseStockPredictionModel.

Model: Ridge Regression AR(5)
  - Fits a ridge-regularized linear model on 5-lag features of denoised log returns
  - Predicts iteratively (each prediction is fed back as input for the next step)
"""

from app.custom_model import BaseStockPredictionModel
import numpy as np


class RidgeARModel(BaseStockPredictionModel):
    """
    Ridge Regression AutoRegressive model.

    Uses L2-regularized least squares on lag-5 features.
    Equivalent to: r̂_{t+1} = w0 + w1*r_t + w2*r_{t-1} + ... + w5*r_{t-4}
    """

    def __init__(self, alpha: float = 1e-3):
        super().__init__("ridge_ar5")
        self.alpha = alpha      # L2 regularisation strength
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeARModel":
        """
        X : shape (n_samples, 5)  — 5-lag features of denoised log return
        y : shape (n_samples,)    — next denoised log return
        """
        X = np.array(X, dtype=float)
        y = np.array(y, dtype=float).flatten()

        # Add bias column
        ones = np.ones((len(X), 1))
        X_b = np.hstack([ones, X])                          # (n, 6)

        # Ridge: (X^T X + alpha*I) theta = X^T y
        A = X_b.T @ X_b + self.alpha * np.eye(X_b.shape[1])
        b = X_b.T @ y
        theta = np.linalg.solve(A, b)

        self.intercept_ = float(theta[0])
        self.coef_ = theta[1:]
        return self

    def predict(self, X_last: np.ndarray, steps: int) -> np.ndarray:
        """
        X_last : shape (5,)   — last 5 denoised values
        steps  : int          — number of forecast steps
        returns: shape (steps,)
        """
        if self.coef_ is None:
            raise ValueError("Model not trained. Call fit() first.")

        window = np.array(X_last, dtype=float).flatten()[-5:]
        predictions = []

        for _ in range(steps):
            pred = float(np.dot(window, self.coef_) + self.intercept_)
            predictions.append(pred)
            window = np.append(window[1:], pred)    # slide window forward

        return np.array(predictions)
