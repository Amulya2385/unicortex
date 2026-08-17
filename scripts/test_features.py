from pathlib import Path

import numpy as np

from src.data.paderborn_loader import (
    load_paderborn_measurement,
)

from src.preprocessing.features import (
    build_behavioural_feature_vector,
    calculate_fft_features,
    calculate_crest_factor,
    calculate_kurtosis,
    calculate_peak_absolute,
    calculate_peak_to_peak,
    calculate_rms,
    calculate_skewness,
    calculate_standard_deviation,
)

from src.preprocessing.windowing import (
    WindowConfig,
    create_measurement_windows,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MAT_FILE = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "K001"
    / "K001"
    / "N15_M07_F10_K001_1.mat"
)


def main():

    print("=" * 75)
    print("UNICORTEX BEHAVIOURAL FEATURE EXTRACTION TEST")
    print("=" * 75)

    # ---------------------------------------------------------
    # Basic deterministic feature tests
    # ---------------------------------------------------------

    simple_signal = np.array(
        [-2.0, -1.0, 0.0, 1.0, 2.0]
    )

    assert np.isclose(
        calculate_rms(simple_signal),
        np.sqrt(2.0),
    )

    assert (
        calculate_peak_absolute(
            simple_signal
        )
        == 2.0
    )

    assert (
        calculate_peak_to_peak(
            simple_signal
        )
        == 4.0
    )

    assert np.isclose(
        calculate_standard_deviation(
            simple_signal
        ),
        np.sqrt(2.0),
    )

    # Symmetric signal should have approximately zero skewness.
    assert np.isclose(
        calculate_skewness(
            simple_signal
        ),
        0.0,
    )

    # ---------------------------------------------------------
    # Load real Paderborn measurement
    # ---------------------------------------------------------

    measurement = (
        load_paderborn_measurement(
            MAT_FILE
        )
    )

    metadata = measurement[
        "metadata"
    ]

    print("\nMeasurement:")
    print(
        f"  Machine: "
        f"{metadata['machine_id']}"
    )
    print(
        f"  Measurement ID: "
        f"{metadata['measurement_id']}"
    )
    print(
        f"  Operating condition: "
        f"{metadata['operating_condition']}"
    )

    # ---------------------------------------------------------
    # Create windows
    # ---------------------------------------------------------

    config = WindowConfig(
        window_seconds=1.0,
        step_seconds=0.5,
    )

    windowed = (
        create_measurement_windows(
            measurement,
            config,
        )
    )

    print("\nBehavioural windows:")

    for signal_name, windows in (
        windowed.items()
    ):

        print(
            f"  {signal_name:25s}"
            f"{len(windows):3d} windows"
        )

    # ---------------------------------------------------------
    # Build first unified behavioural vector
    # ---------------------------------------------------------

    feature_vector = (
        build_behavioural_feature_vector(
            windowed_signals=windowed,
            window_index=0,
        )
    )

    print("\nFeature vector:")
    print(
        f"  Number of features: "
        f"{len(feature_vector)}"
    )

    for feature_name, value in (
        feature_vector.items()
    ):

        print(
            f"  {feature_name:45s}"
            f"{value:.6f}"
        )

    # ---------------------------------------------------------
    # Expected feature groups
    # ---------------------------------------------------------

    expected_features = {
        # Vibration
        "vibration_1_rms",
        "vibration_1_std",
        "vibration_1_peak_absolute",
        "vibration_1_peak_to_peak",
        "vibration_1_crest_factor",
        "vibration_1_kurtosis",
        "vibration_1_skewness",
        "vibration_1_dominant_frequency_hz",
        "vibration_1_spectral_centroid_hz",
        "vibration_1_spectral_bandwidth_hz",
        "vibration_1_spectral_entropy",
        "vibration_1_spectral_energy",

        # Current
        "phase_current_1_mean",
        "phase_current_1_rms",
        "phase_current_1_std",
        "phase_current_1_peak_to_peak",

        "phase_current_2_mean",
        "phase_current_2_rms",
        "phase_current_2_std",
        "phase_current_2_peak_to_peak",

        # Mechanical
        "speed_mean",
        "speed_std",
        "speed_min",
        "speed_max",

        "torque_mean",
        "torque_std",
        "torque_min",
        "torque_max",

        "force_mean",
        "force_std",
        "force_min",
        "force_max",
    }

    assert set(
        feature_vector.keys()
    ) == expected_features

    # ---------------------------------------------------------
    # Numerical validity
    # ---------------------------------------------------------

    for feature_name, value in (
        feature_vector.items()
    ):

        assert np.isfinite(value), (
            f"Non-finite feature: "
            f"{feature_name} = {value}"
        )

    # ---------------------------------------------------------
    # FFT sanity check
    # ---------------------------------------------------------

    fft_test_signal = np.sin(
        2.0
        * np.pi
        * 100.0
        * np.arange(0, 1, 1 / 4000)
    )

    fft_features = calculate_fft_features(
        fft_test_signal,
        4000.0,
    )

    assert np.isclose(
        fft_features[
            "dominant_frequency_hz"
        ],
        100.0,
        atol=5.0,
    )

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    print("\n" + "=" * 75)
    print(
        "FEATURE EXTRACTION TEST PASSED"
    )
    print("=" * 75)


if __name__ == "__main__":
    main()