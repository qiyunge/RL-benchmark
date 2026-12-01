import numpy as np

def rmse(
    predicted: np.ndarray,
    target: np.ndarray
) -> float:
    if predicted.shape != target.shape:
        raise ValueError("Predicted and target arrays must have the same shape.")
    if predicted.size == 0:
        raise ValueError("Predicted and target arrays must not be empty.")
    return np.sqrt(np.mean((predicted - target) ** 2))

