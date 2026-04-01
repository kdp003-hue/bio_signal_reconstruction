"""Utilities for generating simple synthetic bioelectric-like signals."""

from __future__ import annotations

import numpy as np


def create_time_axis(duration: float, sampling_rate: float) -> np.ndarray:
    """Create a uniformly sampled time axis.

    Parameters
    ----------
    duration:
        Signal duration in seconds.
    sampling_rate:
        Number of samples per second.

    Returns
    -------
    numpy.ndarray
        Time vector from 0 to duration, excluding the endpoint.
    """
    total_samples = int(duration * sampling_rate)
    return np.arange(total_samples) / sampling_rate


def generate_sine_wave(
    frequency: float,
    amplitude: float,
    duration: float,
    sampling_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean sine wave."""
    time = create_time_axis(duration, sampling_rate)
    signal = amplitude * np.sin(2 * np.pi * frequency * time)
    return time, signal


def generate_spike_train(
    frequency: float,
    amplitude: float,
    duration: float,
    sampling_rate: float,
    spike_width: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a simple neuron-like spike train using Gaussian-shaped spikes.

    The `frequency` parameter controls how many spikes occur per second.
    """
    time = create_time_axis(duration, sampling_rate)
    signal = np.zeros_like(time)

    if frequency <= 0:
        return time, signal

    spike_interval = 1.0 / frequency
    spike_centers = np.arange(0, duration, spike_interval)

    for center in spike_centers:
        spike = amplitude * np.exp(-0.5 * ((time - center) / spike_width) ** 2)
        signal += spike

    return time, signal


def generate_mixed_signal(
    frequency: float,
    amplitude: float,
    duration: float,
    sampling_rate: float,
    spike_frequency_ratio: float = 2.0,
    spike_amplitude_ratio: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a mixed signal made of a sine wave and a spike train."""
    time, sine_signal = generate_sine_wave(
        frequency=frequency,
        amplitude=amplitude,
        duration=duration,
        sampling_rate=sampling_rate,
    )

    _, spike_signal = generate_spike_train(
        frequency=max(frequency * spike_frequency_ratio, 0.1),
        amplitude=amplitude * spike_amplitude_ratio,
        duration=duration,
        sampling_rate=sampling_rate,
    )

    mixed_signal = sine_signal + spike_signal
    return time, mixed_signal
