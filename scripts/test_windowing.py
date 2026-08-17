from pathlib import Path

from src.data.paderborn_loader import (
    load_paderborn_measurement,
)

from src.preprocessing.windowing import (
    WindowConfig,
    create_measurement_windows,
    extract_slow_context,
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

    print("=" * 70)
    print("UNICORTEX WINDOWING ENGINE TEST")
    print("=" * 70)

    # ---------------------------------------------------------
    # Configuration
    # ---------------------------------------------------------

    config = WindowConfig(
        window_seconds=1.0,
        step_seconds=0.5,
    )

    print("\nConfiguration:")
    print(
        f"  Window duration: "
        f"{config.window_seconds:.2f} s"
    )
    print(
        f"  Step duration: "
        f"{config.step_seconds:.2f} s"
    )

    # ---------------------------------------------------------
    # Load measurement
    # ---------------------------------------------------------

    measurement = load_paderborn_measurement(
        MAT_FILE
    )

    metadata = measurement["metadata"]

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
    # Create behavioural windows
    # ---------------------------------------------------------

    windowed = create_measurement_windows(
        measurement,
        config,
    )

    # ---------------------------------------------------------
    # Display behavioural window counts
    # ---------------------------------------------------------

    print("\nBehavioural window counts:")

    for signal_name, windows in windowed.items():

        print(
            f"  {signal_name:25s} "
            f"{len(windows):3d} windows"
        )

    # ---------------------------------------------------------
    # Temperature context
    # ---------------------------------------------------------

    slow_context = extract_slow_context(
        measurement
    )

    print("\nSlow contextual signals:")

    for signal_name, context in slow_context.items():

        print(
            f"  {signal_name:25s} "
            f"samples={len(context['values'])} | "
            f"sampling_rate="
            f"{context['sampling_rate_hz']:.6f} Hz"
        )

    # ---------------------------------------------------------
    # Inspect vibration windows
    # ---------------------------------------------------------

    vibration_windows = windowed[
        "vibration_1"
    ]

    print("\nVibration windows:")

    for window in vibration_windows:

        print(
            f"  Window {window.window_index}: "
            f"{window.start_time:.3f}s → "
            f"{window.end_time:.3f}s | "
            f"samples="
            f"{len(window.values)} | "
            f"sample range="
            f"{window.start_sample}:"
            f"{window.end_sample}"
        )

    # ---------------------------------------------------------
    # Assertions
    # ---------------------------------------------------------

    # Vibration must produce complete windows.
    assert len(vibration_windows) > 0

    # Temperature must NOT be treated as ordinary
    # behavioural windows.
    assert (
        "temp_2_bearing_module"
        not in windowed
    )

    # Temperature must instead appear in slow context.
    assert (
        "temp_2_bearing_module"
        in slow_context
    )

    # ---------------------------------------------------------
    # Validate first vibration window
    # ---------------------------------------------------------

    first_window = vibration_windows[0]

    assert (
        abs(
            first_window.start_time
            - 0.0
        )
        < 1e-9
    )

    assert (
        abs(
            first_window.end_time
            - 1.0
        )
        < 1e-9
    )

    # ---------------------------------------------------------
    # Validate overlap
    # ---------------------------------------------------------

    if len(vibration_windows) >= 2:

        second_window = vibration_windows[1]

        assert (
            abs(
                second_window.start_time
                - 0.5
            )
            < 1e-9
        )

        assert (
            second_window.start_sample
            < first_window.end_sample
        )

    # ---------------------------------------------------------
    # Validate native metadata
    # ---------------------------------------------------------

    assert (
        first_window.sampling_rate_hz
        is not None
    )

    assert (
        first_window.raster
        == "HostService"
    )

    # ---------------------------------------------------------
    # Final result
    # ---------------------------------------------------------

    print("\n" + "=" * 70)
    print(
        "WINDOWING ENGINE TEST PASSED"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()