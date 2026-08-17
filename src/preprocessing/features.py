from __future__ import annotations

from typing import Any

import numpy as np


EPSILON = 1e-12


# ---------------------------------------------------------------------
# Basic statistical helpers
# ---------------------------------------------------------------------


def calculate_rms(values: np.ndarray) -> float:
    """Calculate root mean square."""

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan")

    return float(
        np.sqrt(np.mean(np.square(values)))
    )


def calculate_peak_absolute(
    values: np.ndarray,
) -> float:
    """Calculate maximum absolute amplitude."""

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan")

    return float(
        np.max(np.abs(values))
    )


def calculate_peak_to_peak(
    values: np.ndarray,
) -> float:
    """Calculate peak-to-peak amplitude."""

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan")

    return float(
        np.max(values) - np.min(values)
    )


def calculate_standard_deviation(
    values: np.ndarray,
) -> float:
    """Calculate population standard deviation."""

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan")

    return float(
        np.std(values)
    )


def calculate_skewness(
    values: np.ndarray,
) -> float:
    """
    Calculate standardized third central moment.

    This implementation avoids introducing another dependency
    for a simple statistical feature.
    """

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan")

    mean = np.mean(values)
    centered = values - mean

    std = np.std(values)

    if std <= EPSILON:
        return 0.0

    return float(
        np.mean(centered ** 3)
        / (std ** 3)
    )


def calculate_kurtosis(
    values: np.ndarray,
) -> float:
    """
    Calculate standardized fourth central moment.

    This returns Pearson kurtosis, where a Gaussian distribution
    has kurtosis approximately equal to 3.
    """

    values = np.asarray(values, dtype=float)

    if values.size == 0:
        return float("nan")

    mean = np.mean(values)
    centered = values - mean

    std = np.std(values)

    if std <= EPSILON:
        return 0.0

    return float(
        np.mean(centered ** 4)
        / (std ** 4)
    )


def calculate_crest_factor(
    values: np.ndarray,
) -> float:
    """
    Calculate crest factor:

        peak absolute amplitude / RMS
    """

    rms = calculate_rms(values)
    peak = calculate_peak_absolute(values)

    if not np.isfinite(rms):
        return float("nan")

    if rms <= EPSILON:
        return 0.0

    return float(
        peak / rms
    )


# ---------------------------------------------------------------------
# Frequency-domain features
# ---------------------------------------------------------------------


def calculate_fft_features(
    values: np.ndarray,
    sampling_rate_hz: float | None,
) -> dict[str, float]:
    """
    Calculate basic one-sided FFT spectral features.

    Features:

    - dominant_frequency_hz
    - spectral_centroid_hz
    - spectral_bandwidth_hz
    - spectral_entropy
    - spectral_energy

    A real-valued FFT is used because the input signal is real.
    """

    values = np.asarray(
        values,
        dtype=float,
    )

    if values.size < 2:
        return {
            "dominant_frequency_hz": float("nan"),
            "spectral_centroid_hz": float("nan"),
            "spectral_bandwidth_hz": float("nan"),
            "spectral_entropy": float("nan"),
            "spectral_energy": float("nan"),
        }

    if (
        sampling_rate_hz is None
        or sampling_rate_hz <= 0
    ):
        raise ValueError(
            "sampling_rate_hz must be positive "
            "for FFT feature extraction."
        )

    # Remove the DC component from the analysis signal.
    centered = values - np.mean(values)

    spectrum = np.fft.rfft(centered)

    frequencies = np.fft.rfftfreq(
        len(centered),
        d=1.0 / sampling_rate_hz,
    )

    magnitudes = np.abs(spectrum)

    # Exclude DC from behavioural spectral features.
    if magnitudes.size > 1:
        frequencies = frequencies[1:]
        magnitudes = magnitudes[1:]

    if magnitudes.size == 0:
        return {
            "dominant_frequency_hz": float("nan"),
            "spectral_centroid_hz": float("nan"),
            "spectral_bandwidth_hz": float("nan"),
            "spectral_entropy": float("nan"),
            "spectral_energy": float("nan"),
        }

    total_magnitude = np.sum(magnitudes)

    if total_magnitude <= EPSILON:

        return {
            "dominant_frequency_hz": 0.0,
            "spectral_centroid_hz": 0.0,
            "spectral_bandwidth_hz": 0.0,
            "spectral_entropy": 0.0,
            "spectral_energy": 0.0,
        }

    dominant_index = int(
        np.argmax(magnitudes)
    )

    dominant_frequency = float(
        frequencies[dominant_index]
    )

    probabilities = (
        magnitudes / total_magnitude
    )

    spectral_centroid = float(
        np.sum(
            frequencies
            * probabilities
        )
    )

    spectral_bandwidth = float(
        np.sqrt(
            np.sum(
                (
                    frequencies
                    - spectral_centroid
                ) ** 2
                * probabilities
            )
        )
    )

    nonzero_probabilities = (
        probabilities[
            probabilities > EPSILON
        ]
    )

    spectral_entropy = float(
        -np.sum(
            nonzero_probabilities
            * np.log2(
                nonzero_probabilities
            )
        )
    )

    # Mean squared spectral magnitude provides a deterministic
    # energy-like measure for comparing windows.
    spectral_energy = float(
        np.mean(
            magnitudes ** 2
        )
    )

    return {
        "dominant_frequency_hz": dominant_frequency,
        "spectral_centroid_hz": spectral_centroid,
        "spectral_bandwidth_hz": spectral_bandwidth,
        "spectral_entropy": spectral_entropy,
        "spectral_energy": spectral_energy,
    }


# ---------------------------------------------------------------------
# Signal-specific feature extraction
# ---------------------------------------------------------------------


def extract_vibration_features(
    signal_window: Any,
) -> dict[str, float]:
    """
    Extract the initial UniCortex vibration feature set.
    """

    values = np.asarray(
        signal_window.values,
        dtype=float,
    )

    features = {
        "rms": calculate_rms(values),
        "std": calculate_standard_deviation(
            values
        ),
        "peak_absolute": calculate_peak_absolute(
            values
        ),
        "peak_to_peak": calculate_peak_to_peak(
            values
        ),
        "crest_factor": calculate_crest_factor(
            values
        ),
        "kurtosis": calculate_kurtosis(
            values
        ),
        "skewness": calculate_skewness(
            values
        ),
    }

    features.update(
        calculate_fft_features(
            values=values,
            sampling_rate_hz=(
                signal_window.sampling_rate_hz
            ),
        )
    )

    return features


def extract_electrical_features(
    signal_window: Any,
) -> dict[str, float]:
    """
    Extract basic statistical features from an electrical
    current window.
    """

    values = np.asarray(
        signal_window.values,
        dtype=float,
    )

    return {
        "mean": float(np.mean(values)),
        "rms": calculate_rms(values),
        "std": calculate_standard_deviation(
            values
        ),
        "peak_to_peak": calculate_peak_to_peak(
            values
        ),
    }


def extract_mechanical_features(
    signal_window: Any,
) -> dict[str, float]:
    """
    Extract robust contextual statistics from a mechanical
    signal such as speed, torque, or force.
    """

    values = np.asarray(
        signal_window.values,
        dtype=float,
    )

    return {
        "mean": float(np.mean(values)),
        "std": calculate_standard_deviation(
            values
        ),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


# ---------------------------------------------------------------------
# Unified feature extraction
# ---------------------------------------------------------------------


def extract_window_features(
    signal_name: str,
    signal_window: Any,
) -> dict[str, float]:
    """
    Extract features according to the semantic role of the signal.
    """

    if signal_name == "vibration_1":

        return extract_vibration_features(
            signal_window
        )

    if signal_name in {
        "phase_current_1",
        "phase_current_2",
    }:

        return extract_electrical_features(
            signal_window
        )

    if signal_name in {
        "speed",
        "torque",
        "force",
    }:

        return extract_mechanical_features(
            signal_window
        )

    raise ValueError(
        f"No feature extractor defined for "
        f"signal '{signal_name}'."
    )


def build_behavioural_feature_vector(
    windowed_signals: dict[
        str,
        list[Any],
    ],
    window_index: int,
) -> dict[str, float]:
    """
    Build one unified behavioural feature vector by combining
    features from all signals belonging to the same temporal
    window index.

    The function assumes that the behavioural signals have been
    windowed using the same temporal configuration.
    """

    feature_vector: dict[str, float] = {}

    for signal_name, windows in (
        windowed_signals.items()
    ):

        if window_index >= len(windows):
            raise ValueError(
                f"Signal '{signal_name}' does not contain "
                f"window index {window_index}."
            )

        signal_window = windows[
            window_index
        ]

        signal_features = (
            extract_window_features(
                signal_name=signal_name,
                signal_window=signal_window,
            )
        )

        for feature_name, value in (
            signal_features.items()
        ):

            feature_vector[
                f"{signal_name}_{feature_name}"
            ] = value

    return feature_vector