# Simulation and Reconstruction of Noisy Bioelectric Signals

This project demonstrates a simple workflow for bioelectric signal processing:
generate a clean synthetic signal, corrupt it with realistic noise, reconstruct it
with basic signal processing methods, and evaluate the reconstruction quality.

## Problem Overview

Bioelectric signals such as ECG, EMG, EEG, and neural recordings are often degraded
by measurement noise, sensor dropouts, and acquisition distortions. Before these
signals can be analyzed reliably, they usually need some form of reconstruction or
denoising.

This project keeps that process simple and beginner-friendly by using:

- Synthetic signal generation
- Gaussian noise, dropouts, and distortion models
- Moving-average smoothing
- Low-pass filtering with SciPy
- Quantitative evaluation with MSE and SNR

## What Is Implemented

The project is organized into small, readable modules:

- `src/signal_generation.py`
  - Generate a sine wave
  - Generate a spike train that mimics neuron-like firing
  - Generate a mixed signal composed of a sine wave plus spikes
- `src/noise_model.py`
  - Add Gaussian noise
  - Add random dropouts (missing values)
  - Add simple nonlinear distortion
  - Fill missing values by interpolation before reconstruction
- `src/reconstruction.py`
  - Moving average smoothing
  - Low-pass Butterworth filtering
- `src/evaluation.py`
  - Mean squared error (MSE)
  - Signal-to-noise ratio (SNR)
- `notebooks/analysis.ipynb`
  - End-to-end demonstration with plots and method comparison

## Example Outputs

The notebook produces plots that show:

- The clean synthetic bioelectric signal over time
- The corrupted noisy signal after Gaussian noise, dropouts, and distortion
- Reconstructed signals using:
  - moving average smoothing
  - low-pass filtering
- An overlay plot for direct visual comparison

It also prints reconstruction metrics so the two methods can be compared numerically.

## Project Structure

```text
bio_signal_reconstruction/
├── README.md
├── requirements.txt
├── notebooks/
│   └── analysis.ipynb
├── src/
│   ├── signal_generation.py
│   ├── noise_model.py
│   ├── reconstruction.py
│   └── evaluation.py
└── figures/
```

## How to Run

1. Open a terminal in the project folder:

   ```bash
   cd bio_signal_reconstruction
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Launch Jupyter and open the notebook:

   ```bash
   jupyter notebook notebooks/analysis.ipynb
   ```

## Notes

- The code is intentionally simple and readable.
- The reconstruction methods are basic signal processing baselines rather than
  advanced machine learning models.
- The workflow is designed to run immediately with only common scientific Python
  libraries.
