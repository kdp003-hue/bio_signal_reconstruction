"""Signal reconstruction methods."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt


def moving_average_smoothing(signal: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Smooth a signal with a moving average filter."""
    if window_size <= 1:
        return signal.copy()

    kernel = np.ones(window_size, dtype=float) / window_size
    return np.convolve(signal, kernel, mode="same")


def low_pass_filter(
    signal: np.ndarray,
    sampling_rate: float,
    cutoff_frequency: float,
    filter_order: int = 4,
) -> np.ndarray:
    """Apply a Butterworth low-pass filter to a signal."""
    nyquist_frequency = 0.5 * sampling_rate
    normalized_cutoff = cutoff_frequency / nyquist_frequency

    if not 0 < normalized_cutoff < 1:
        raise ValueError("cutoff_frequency must be between 0 and Nyquist frequency.")

    b_coefficients, a_coefficients = butter(
        N=filter_order,
        Wn=normalized_cutoff,
        btype="low",
    )
    return filtfilt(b_coefficients, a_coefficients, signal)
