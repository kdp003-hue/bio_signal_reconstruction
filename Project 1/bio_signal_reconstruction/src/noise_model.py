"""Noise and corruption models for synthetic bioelectric signals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_gaussian_noise(
    signal: np.ndarray,
    noise_std: float,
    random_state: int | None = None,
) -> np.ndarray:
    """Add zero-mean Gaussian noise to a signal."""
    rng = np.random.default_rng(random_state)
    noise = rng.normal(loc=0.0, scale=noise_std, size=signal.shape)
    return signal + noise


def add_random_dropouts(
    signal: np.ndarray,
    dropout_rate: float,
    random_state: int | None = None,
) -> np.ndarray:
    """Replace random samples with NaN values to simulate missing observations."""
    rng = np.random.default_rng(random_state)
    corrupted_signal = signal.astype(float).copy()
    dropout_mask = rng.random(signal.shape) < dropout_rate
    corrupted_signal[dropout_mask] = np.nan
    return corrupted_signal


def add_distortion(
    signal: np.ndarray,
    scale: float = 1.0,
    nonlinear_strength: float = 0.0,
) -> np.ndarray:
    """Apply simple scaling and mild nonlinear distortion.

    A tanh-based term is used to introduce a smooth nonlinear effect while keeping
    the implementation easy to understand.
    """
    distorted = scale * signal
    if nonlinear_strength != 0:
        distorted = distorted + nonlinear_strength * np.tanh(distorted)
    return distorted


def fill_missing_values(signal: np.ndarray) -> np.ndarray:
    """Fill NaN values using linear interpolation.

    Reconstruction methods generally need complete numeric arrays, so this helper
    provides a clean preprocessing step for signals with dropouts.
    """
    series = pd.Series(signal)
    filled = series.interpolate(method="linear", limit_direction="both")
    return filled.to_numpy()
