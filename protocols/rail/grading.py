"""Score locked forecasts against caller-supplied native trajectories."""

import numpy as np

from .prototype.config import SCALES


def trajectory_errors(predicted, actual):
    predicted, actual = (
        np.asarray(predicted, dtype=float),
        np.asarray(actual, dtype=float),
    )
    if predicted.shape != actual.shape:
        raise ValueError("Mismatched trajectory dimensions")
    delta = predicted - actual
    if delta.ndim != 2 or delta.shape[1] != 3 or not np.isfinite(delta).all():
        raise ValueError(
            "Prediction and native measurement must align on the full sampled grid"
        )
    mae = np.abs(delta).mean(axis=0)
    rmse = np.sqrt(np.square(delta).mean(axis=0))
    return {
        "position_mae_m": float(mae[0]),
        "position_rmse_m": float(rmse[0]),
        "velocity_mae_m_s": float(mae[1]),
        "velocity_rmse_m_s": float(rmse[1]),
        "acceleration_rmse_m_s2": float(rmse[2]),
        "nrmse": float(np.mean(rmse[:2] / SCALES)),
    }
