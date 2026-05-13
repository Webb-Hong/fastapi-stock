"""
Base class and interface for custom stock prediction models.

Users can create their own models by subclassing BaseStockPredictionModel
and implementing the fit() and predict() methods.
"""

from abc import ABC, abstractmethod
import numpy as np


class BaseStockPredictionModel(ABC):
    """
    Abstract base class for stock prediction models.

    All custom models must inherit this class and implement fit() and predict() methods.

    Example:
    --------
    class MyCustomModel(BaseStockPredictionModel):
        def __init__(self):
            super().__init__("my_model")
            self.model = None

        def fit(self, X, y):
            # Your training logic here
            self.model = train_your_model(X, y)
            return self

        def predict(self, X_last, steps):
            # Your prediction logic here
            predictions = []
            current = X_last.flatten()
            for _ in range(steps):
                next_pred = self.model.predict_one_step(current)
                predictions.append(next_pred)
                current = np.append(current[1:], next_pred)
            return np.array(predictions)
    """

    def __init__(self, name: str):
        """
        Initialize the model.

        Args:
            name (str): Model name (e.g., 'my_lstm', 'custom_xgb')
        """
        self.name = name
        self.model = None

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseStockPredictionModel":
        """
        Train the model on the provided data.

        Args:
            X: Feature matrix, shape (n_samples, n_features) or (n_samples, lag_size)
            y: Target vector (log return values), shape (n_samples,)

        Returns:
            self: Return self to support method chaining
        """
        pass

    @abstractmethod
    def predict(self, X_last: np.ndarray, steps: int) -> np.ndarray:
        """
        Make multi-step ahead predictions.

        Args:
            X_last: Last feature window, shape (lag_size,) or (1, lag_size)
            steps: Number of steps to predict

        Returns:
            predictions: Predicted log return values, shape (steps,)
        """
        pass

    def get_name(self) -> str:
        """Get the model name."""
        return self.name


# ============================================================================
# Example Custom Model Implementation
# ============================================================================

class SimpleARModel(BaseStockPredictionModel):
    """
    Simple AutoRegressive model example for reference.

    This is a basic AR model that predicts the next value as a weighted sum of past values.
    """

    def __init__(self, order: int = 5):
        super().__init__("simple_ar")
        self.order = order
        self.coefficients = None
        self.mean = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SimpleARModel":
        """Fit AR model using simple least squares."""
        y = np.array(y).flatten()
        self.mean = np.mean(y)
        y_centered = y - self.mean

        # Build lag features
        n = len(y_centered)
        lag_data = np.array([y_centered[i - self.order:i] for i in range(self.order, n)])
        targets = y_centered[self.order:]

        # Fit coefficients using least squares
        try:
            self.coefficients = np.linalg.lstsq(lag_data, targets, rcond=None)[0]
        except Exception:
            self.coefficients = np.zeros(self.order)

        return self

    def predict(self, X_last: np.ndarray, steps: int) -> np.ndarray:
        """Make predictions."""
        if self.coefficients is None:
            raise ValueError("Model not trained. Call fit() first.")

        X_last = np.array(X_last).flatten()
        if len(X_last) < self.order:
            X_last = np.pad(X_last, (self.order - len(X_last), 0), 'constant')
        else:
            X_last = X_last[-self.order:]

        predictions = []
        current = X_last.copy()

        for _ in range(steps):
            next_pred = np.dot(current[-self.order:], self.coefficients) + self.mean
            predictions.append(next_pred)
            current = np.append(current[1:], next_pred)

        return np.array(predictions)
