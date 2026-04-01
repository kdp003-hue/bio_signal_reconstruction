"""Evaluation metrics for reconstruction quality."""

from __future__ import annotations

import numpy as np


def mean_squared_error(reference_signal: np.ndarray, test_signal: np.ndarray) -> float:
    """Compute mean squared error between two signals."""
    return float(np.mean((reference_signal - test_signal) ** 2))


def signal_to_noise_ratio(
    reference_signal: np.ndarray,
    test_signal: np.ndarray,
) -> float:
    """Compute SNR in decibels based on reconstruction error."""
    noise = reference_signal - test_signal
    signal_power = np.mean(reference_signal**2)
    noise_power = np.mean(noise**2)

    if noise_power == 0:
        return float("inf")

    return float(10 * np.log10(signal_power / noise_power))
